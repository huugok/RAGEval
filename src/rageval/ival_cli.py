"""Machine-first CLI for the Ival evaluation platform.

All output is JSON. Exit codes: 0 ok, 2 validation, 3 runtime, 4 not found.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from rageval.config import Settings, get_settings
from rageval.evaluation.datasets import GoldenDataset
from rageval.logging import configure_logging
from rageval.platform.errors import NotFoundError, PlatformException
from rageval.platform.models import ExperimentConfig, ModelsConfig, ModelSpec, SystemSpec
from rageval.platform.service import IvalPlatform


def emit(payload: Any, code: int = 0) -> int:
    stream = sys.stderr if code else sys.stdout
    print(json.dumps(payload, ensure_ascii=False, default=str), file=stream)
    return code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ival", description="Agent-native RAG evaluation platform"
    )
    sub = parser.add_subparsers(dest="group", required=True)

    sub.add_parser("manifest", help="print the machine-readable capability manifest")

    projects = sub.add_parser("projects", help="create isolated benchmarking projects")
    project_sub = projects.add_subparsers(dest="action", required=True)
    project_init = project_sub.add_parser("init")
    project_init.add_argument("id")
    project_init.add_argument("--corpus", required=True)
    project_init.add_argument("--name", default="")
    project_init.add_argument("--language", default="es")
    project_init.add_argument("--domain", default="")
    project_init.add_argument("--seed", type=int, default=7)
    project_init.add_argument("--budget-usd", type=float, default=0.0)
    project_sub.add_parser("list")

    systems = sub.add_parser("systems", help="register and inspect RAG systems")
    sys_sub = systems.add_subparsers(dest="action", required=True)
    register = sys_sub.add_parser("register")
    register.add_argument("--id", required=True)
    register.add_argument("--name", required=True)
    register.add_argument("--kind", choices=["local", "http"], required=True)
    register.add_argument("--config-json", default="{}")
    register.add_argument("--description", default="")
    register.add_argument(
        "--capability",
        action="append",
        choices=["model_override"],
        default=[],
        help="optional adapter capability to enable",
    )
    sys_sub.add_parser("list")
    health = sys_sub.add_parser("health")
    health.add_argument("system_id")

    datasets = sub.add_parser("datasets", help="register and inspect datasets")
    data_sub = datasets.add_subparsers(dest="action", required=True)
    data_register = data_sub.add_parser("register")
    data_register.add_argument("path")
    data_register.add_argument("--id", required=True)
    data_register.add_argument("--name", default="")
    data_register.add_argument("--version", default="1.0")
    data_register.add_argument("--description", default="")
    data_register.add_argument(
        "--corpus", default="", help="corpus root used to resolve gold span offsets"
    )
    data_sub.add_parser("list")
    migrate = data_sub.add_parser("migrate", help="convert a v1 dataset to case format v2")
    migrate.add_argument("--input", required=True)
    migrate.add_argument("--output", required=True)

    synthesize = data_sub.add_parser("synthesize", help="create candidate cases from a corpus")
    synthesize.add_argument("project")
    synthesize.add_argument("--n", type=int, default=250)
    synthesize.add_argument("--seed", type=int, default=-1)
    synthesize.add_argument("--dry-run", action="store_true")
    synthesize.add_argument("--max-cost-usd", type=float, default=0.0)
    synthesize.add_argument(
        "--generator-json",
        default="",
        help="Optional ModelSpec JSON to synthesize cases with an LLM",
    )
    validate = data_sub.add_parser("validate", help="validate candidates against the corpus")
    validate.add_argument("project")
    review = data_sub.add_parser("review", help="list pending cases or record review decisions")
    review.add_argument("project")
    review.add_argument("--decisions-json", default="", help="JSON array of review decisions")
    freeze = data_sub.add_parser("freeze", help="freeze reviewed cases into dev/test")
    freeze.add_argument("project")
    freeze.add_argument("--split", default="60/40")
    freeze.add_argument("--seed", type=int, default=-1)
    coverage = data_sub.add_parser("coverage", help="report dataset coverage")
    coverage.add_argument("project")
    import_logs = data_sub.add_parser("import-logs", help="import anonymized real questions")
    import_logs.add_argument("project")
    import_logs.add_argument("path")

    corpus = sub.add_parser("corpus", help="corpus operations")
    corpus_sub = corpus.add_subparsers(dest="action", required=True)
    corpus_ingest = corpus_sub.add_parser("ingest")
    corpus_ingest.add_argument("project")

    experiments = sub.add_parser("experiments", help="run and inspect experiments")
    exp_sub = experiments.add_subparsers(dest="action", required=True)
    run = exp_sub.add_parser("run")
    run.add_argument("--system", required=True)
    run.add_argument("--dataset", required=True)
    run.add_argument("--top-k", type=int, default=10)
    run.add_argument("--gold-overlap", type=float, default=0.6)
    run.add_argument(
        "--comparison-mode",
        choices=["end_to_end", "fixed_retrieval", "gold_context"],
        default="end_to_end",
    )
    run.add_argument("--retrieval-system", default="")
    run.add_argument("--mode", choices=["lexical", "semantic", "hybrid"], default="hybrid")
    run.add_argument(
        "--reranker",
        choices=["none", "lexical", "cohere", "cross_encoder", "http"],
        default="lexical",
    )
    run.add_argument("--alpha", type=float, default=0.5)
    run.add_argument("--repetitions", type=int, default=1)
    run.add_argument(
        "--models-json", default="", help="JSON with llm/embedding/reranker model specs"
    )
    exp_sub.add_parser("list")
    get = exp_sub.add_parser("get")
    get.add_argument("experiment_id")

    feedback = sub.add_parser("feedback", help="get actionable findings")
    feedback.add_argument("experiment_id")

    diagnose = sub.add_parser("diagnose", help="recompute findings for an experiment")
    diagnose.add_argument("experiment_id")

    compare = sub.add_parser("compare", help="compare two experiments")
    compare.add_argument("baseline_id")
    compare.add_argument("candidate_id")

    scorecard = sub.add_parser("scorecard", help="score one experiment with the rubric")
    scorecard.add_argument("experiment_id")
    scorecard.add_argument("--rubric", default="")
    scorecard.add_argument("--project", default="")

    leaderboard = sub.add_parser("leaderboard", help="rank experiments")
    leaderboard.add_argument("--experiments", default="", help="comma-separated ids")
    leaderboard.add_argument("--rubric", default="")
    leaderboard.add_argument("--project", default="")

    decide = sub.add_parser("decide", help="choose a winner or declare a tie")
    decide.add_argument("--experiments", required=True, help="comma-separated ids")
    decide.add_argument("--rubric", default="")
    decide.add_argument("--project", default="")

    judge = sub.add_parser("judge", help="evaluate and calibrate the LLM judge")
    judge_sub = judge.add_subparsers(dest="action", required=True)
    judge_get = judge_sub.add_parser("get", help="read cached judge verdicts")
    judge_get.add_argument("experiment_id")
    judge_run = judge_sub.add_parser("run", help="judge one experiment pointwise")
    judge_run.add_argument("experiment_id")
    judge_run.add_argument("--project", default="")
    judge_calibrate = judge_sub.add_parser("calibrate", help="compare against human labels")
    judge_calibrate.add_argument("experiment_id")
    judge_calibrate.add_argument("--project", required=True)
    judge_calibrate.add_argument("--labels", required=True)

    sweep = sub.add_parser("sweep", help="benchmark a matrix of model configurations")
    sweep.add_argument("--matrix", required=True, help="YAML or JSON sweep matrix path")
    sweep.add_argument("--project", default="")
    sweep.add_argument("--split", choices=["dev", "test"], default=None)
    sweep.add_argument("--dry-run", action="store_true")
    sweep.add_argument("--max-cost-usd", type=float, default=0.0)
    sweep.add_argument("--run-judge", action="store_true")

    return parser


def _config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    value = json.loads(args.config_json)
    if not isinstance(value, dict):
        raise ValueError("--config-json must be a JSON object")
    return value


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    settings: Settings = get_settings()
    configure_logging(
        settings.model_copy(update={"log_json": True}),
        force=True,
        stream_name="stderr",
    )
    platform = IvalPlatform()

    try:
        if args.group == "manifest":
            return emit(platform.manifest())

        if args.group == "projects":
            if args.action == "init":
                return emit(
                    platform.init_project(
                        args.id,
                        args.corpus,
                        name=args.name,
                        language=args.language,
                        domain=args.domain,
                        seed=args.seed,
                        budget_usd=args.budget_usd,
                    )
                )
            if args.action == "list":
                return emit(platform.list_projects())

        if args.group == "systems":
            if args.action == "register":
                spec = SystemSpec(
                    id=args.id,
                    name=args.name,
                    kind=args.kind,
                    description=args.description,
                    config=_config_from_args(args),
                    capabilities=tuple(
                        dict.fromkeys(("retrieve", "generate", *args.capability))
                    ),
                )
                return emit(platform.register_system(spec).model_dump(mode="json"))
            if args.action == "list":
                return emit([item.model_dump(mode="json") for item in platform.systems.list()])
            if args.action == "health":
                return emit(platform.health(args.system_id))

        if args.group == "datasets":
            if args.action == "register":
                return emit(
                    platform.register_dataset(
                        args.path,
                        dataset_id=args.id,
                        name=args.name,
                        version=args.version,
                        description=args.description,
                        corpus=args.corpus or None,
                    )
                )
            if args.action == "list":
                return emit([item.model_dump(mode="json") for item in platform.datasets.list()])
            if args.action == "migrate":
                dataset = GoldenDataset.load(args.input).migrate_to_v2()
                path = dataset.save_jsonl(args.output)
                return emit(
                    {
                        "output": str(path),
                        "version": dataset.version,
                        "cases": len(dataset.cases),
                    }
                )
            if args.action == "synthesize":
                generator = (
                    ModelSpec.model_validate_json(args.generator_json)
                    if args.generator_json
                    else None
                )
                return emit(
                    platform.synthesize_dataset(
                        args.project,
                        args.n,
                        seed=args.seed if args.seed >= 0 else None,
                        dry_run=args.dry_run,
                        max_cost_usd=args.max_cost_usd,
                        generator=generator,
                    )
                )
            if args.action == "validate":
                return emit(platform.validate_dataset(args.project))
            if args.action == "review":
                decisions = json.loads(args.decisions_json) if args.decisions_json else None
                return emit(platform.review_dataset(args.project, decisions))
            if args.action == "freeze":
                return emit(
                    platform.freeze_dataset(
                        args.project,
                        split=args.split,
                        seed=args.seed if args.seed >= 0 else None,
                    )
                )
            if args.action == "coverage":
                return emit(platform.dataset_coverage(args.project))
            if args.action == "import-logs":
                return emit(platform.import_logs(args.project, args.path))

        if args.group == "corpus" and args.action == "ingest":
            return emit(platform.ingest_corpus(args.project))

        if args.group == "experiments":
            if args.action == "run":
                models = (
                    ModelsConfig.model_validate(json.loads(args.models_json))
                    if args.models_json
                    else ModelsConfig()
                )
                config = ExperimentConfig(
                    system_id=args.system,
                    dataset_id=args.dataset,
                    top_k=args.top_k,
                    gold_span_overlap=args.gold_overlap,
                    comparison_mode=args.comparison_mode,
                    retrieval_system_id=args.retrieval_system,
                    retrieval_mode=args.mode,
                    reranker=args.reranker,
                    alpha=args.alpha,
                    repetitions=args.repetitions,
                    models=models,
                )
                result, feedback = platform.run_experiment(config)
                return emit(
                    {
                        "experiment_id": result.experiment_id,
                        "status": result.status,
                        "metrics": result.metrics,
                        "artifacts": result.artifacts,
                        "feedback": feedback.model_dump(mode="json"),
                    }
                )
            if args.action == "list":
                return emit(platform.list_experiments())
            if args.action == "get":
                result = platform.get_experiment(args.experiment_id)
                return emit(result.model_dump(mode="json"))

        if args.group == "feedback":
            return emit(platform.get_feedback(args.experiment_id).model_dump(mode="json"))
        if args.group == "diagnose":
            return emit(platform.diagnose(args.experiment_id).model_dump(mode="json"))
        if args.group == "compare":
            return emit(
                platform.compare(args.baseline_id, args.candidate_id).model_dump(mode="json")
            )
        if args.group == "scorecard":
            return emit(platform.scorecard(args.experiment_id, args.rubric, args.project))
        if args.group == "leaderboard":
            ids = [item for item in args.experiments.split(",") if item]
            return emit(platform.leaderboard(ids or None, args.rubric, args.project))
        if args.group == "decide":
            ids = [item for item in args.experiments.split(",") if item]
            return emit(platform.decide(ids, args.rubric, args.project))
        if args.group == "judge":
            if args.action == "get":
                return emit(platform.get_judge_report(args.experiment_id))
            if args.action == "run":
                return emit(platform.judge_experiment(args.experiment_id, args.project))
            if args.action == "calibrate":
                return emit(platform.calibrate_judge(args.experiment_id, args.project, args.labels))
        if args.group == "sweep":
            return emit(
                platform.run_sweep(
                    args.matrix,
                    project_id=args.project,
                    split=args.split,
                    dry_run=args.dry_run,
                    max_cost_usd=args.max_cost_usd,
                    run_judge=args.run_judge,
                )
            )
    except PlatformException as exc:
        return emit(exc.as_dict(), 4 if isinstance(exc, NotFoundError) else 2)
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        return emit(
            {
                "code": "validation_error",
                "message": str(exc),
                "suggestion": "check command arguments and JSON payloads",
                "status_code": 422,
            },
            2,
        )
    except Exception as exc:
        return emit(
            {
                "code": "runtime_error",
                "message": str(exc),
                "suggestion": "inspect the experiment trace artifact",
                "status_code": 500,
            },
            3,
        )
    return emit({"code": "validation_error", "message": "unknown command"}, 2)


if __name__ == "__main__":
    raise SystemExit(main())
