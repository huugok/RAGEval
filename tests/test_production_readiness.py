"""Production-readiness tests for embeddings, reranking, synthesis, jury, stats and sweep."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest

from rageval.config import Settings
from rageval.evaluation.datasets import GoldenCase, GoldenDataset
from rageval.evaluation.judge import evaluate_experiment
from rageval.generation.base import GenerationRequest
from rageval.generation.providers import OpenAICompatibleLLMProvider
from rageval.indexing.embeddings import (
    OpenAICompatibleEmbeddingProvider,
    SentenceTransformerEmbeddingProvider,
)
from rageval.ival_cli import main as ival_main
from rageval.platform.comparison import compare
from rageval.platform.models import (
    CaseResult,
    ExperimentConfig,
    ExperimentResult,
    ModelsConfig,
    ModelSpec,
    SystemSpec,
)
from rageval.platform.scoring import build_scorecard, dumps, load_rubric
from rageval.platform.service import IvalPlatform
from rageval.platform.stats import bootstrap_ci, paired_bootstrap_test


def _make_mock_transport(handler: Any) -> httpx.MockTransport:
    return httpx.MockTransport(handler)


def test_openai_embedding_dimensions_forwarded_and_validated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        dim = body.get("dimensions", 4)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [0.5] * dim}
                    for i, _ in enumerate(body["input"])
                ]
            },
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=_make_mock_transport(handler), **kwargs),
    )

    provider = OpenAICompatibleEmbeddingProvider(
        "https://api.example/v1", "text-embedding-3-large", dimension=256
    )
    vectors = provider.embed(["hola", "mundo"])
    assert captured[0]["dimensions"] == 256
    assert len(vectors[0]) == 256

    def bad_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}
        )

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=_make_mock_transport(bad_handler), **kwargs),
    )
    with pytest.raises(ValueError, match="embedding dimension mismatch"):
        provider.embed(["hola"])


def test_sentence_transformer_truncates_and_renormalizes() -> None:
    class _FakeArray:
        def __init__(self, values: list[float]) -> None:
            self._values = values

        def tolist(self) -> list[float]:
            return list(self._values)

    class _FakeST:
        def encode(self, texts: list[str], **kwargs: Any) -> list[_FakeArray]:
            return [_FakeArray([3.0, 4.0, 12.0, 0.0]) for _ in texts]

    provider = object.__new__(SentenceTransformerEmbeddingProvider)
    provider.name = "sentence-transformers"
    provider.model = "fake-matryoshka"
    provider.dimension = 2
    provider._model = _FakeST()

    vectors = provider.embed(["hello"])
    assert len(vectors[0]) == 2
    assert math.isclose(vectors[0][0], 0.6, rel_tol=1e-6)
    assert math.isclose(vectors[0][1], 0.8, rel_tol=1e-6)


def test_llm_provider_effort_null_temperature_and_openrouter_cost(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Respuesta [c1]."}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 35, "cost": 0.0042},
            },
        )

    real_client = httpx.Client
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda **kwargs: real_client(transport=_make_mock_transport(handler), **kwargs),
    )

    provider = OpenAICompatibleLLMProvider(
        "https://openrouter.ai/api/v1",
        "openai/o3-mini",
        temperature=None,
    )
    res = provider.generate(
        GenerationRequest(
            query="test?",
            evidence=(),
            temperature=None,
            parameters={"effort": "high"},
        )
    )
    assert "temperature" not in captured[0]
    assert captured[0]["reasoning_effort"] == "high"
    assert res.tokens_in == 120
    assert res.tokens_out == 35
    assert math.isclose(res.cost_usd, 0.0042)
    assert Settings(llm_temperature=None).llm_temperature is None


def test_reranker_isolation_metrics_and_bootstrap_scorecard(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "policy.md").write_text(
        "# Cobertura\n\nLa póliza cubre daños por agua hasta 1000 EUR por siniestro.\n\n"
        "# Exclusiones\n\nNo cubre desgaste ordinario ni daños intencionados.\n",
        encoding="utf-8",
    )
    ds_path = tmp_path / "ds.jsonl"
    ds = GoldenDataset(
        version="v2",
        cases=[
            GoldenCase(
                id="q1",
                query="¿Cuánto cubre por daños por agua?",
                gold_spans=(),
                relevant_keywords=("agua", "1000"),
                expected_facts=("1000 EUR",),
            ),
            GoldenCase(
                id="q2",
                query="¿Cubre el desgaste ordinario?",
                gold_spans=(),
                relevant_keywords=("desgaste",),
                expected_facts=("desgaste",),
            ),
        ],
    )
    ds.save_jsonl(ds_path)

    platform = IvalPlatform(tmp_path / "ival")
    platform.register_system(
        SystemSpec(
            id="local",
            name="Local",
            kind="local",
            config={"source_dir": str(corpus), "storage_backend": "memory"},
        )
    )
    platform.register_dataset(ds_path, dataset_id="ds", corpus=corpus)
    result, _ = platform.run_experiment(
        ExperimentConfig(system_id="local", dataset_id="ds", top_k=5, reranker="lexical")
    )
    assert "pre_rerank_recall_at_k" in result.metrics
    assert "pre_rerank_ndcg_at_k" in result.metrics
    assert "rerank_ndcg_gain" in result.metrics
    assert result.cases[0].pre_rerank_ndcg_at_k is not None

    rubric = load_rubric()
    card1 = dumps(build_scorecard(result, rubric))
    card2 = dumps(build_scorecard(result, rubric))
    assert card1 == card2
    parsed = json.loads(card1)
    assert "recall_at_k" in parsed["confidence_intervals"]
    assert parsed["confidence_intervals"]["recall_at_k"]["n"] == 2.0


def test_llm_dataset_synthesis_and_full_review_edit(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    doc_text = (
        "# Reembolso\n\n"
        "Los gastos de viaje se reembolsan hasta 250 EUR diarios previa factura.\n"
    )
    (corpus / "travel.md").write_text(doc_text, encoding="utf-8")

    platform = IvalPlatform(tmp_path / "ival")
    platform.init_project("acme", corpus=corpus, language="es")
    gen = ModelSpec(
        provider="openai-compatible",
        model="gpt-synth",
        base_url="https://llm.example/v1",
        input_price_per_1k=0.01,
        output_price_per_1k=0.02,
    )
    dry = platform.synthesize_dataset("acme", n=4, dry_run=True, generator=gen)
    assert dry["mode"] == "llm"
    assert dry["calls"] == 4
    assert dry["cost_usd"] > 0

    class _FakeSynthExec:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, prompt: str) -> str:
            self.calls += 1
            return json.dumps(
                {
                    "query": f"¿Cuál es el límite diario de reembolso de viaje ({self.calls})?",
                    "reference_answer": "El límite diario de reembolso es de 250 EUR.",
                    "gold_quotes": ["hasta 250 EUR diarios"],
                    "required_facts": [{"text": "250 EUR", "kind": "amount"}],
                    "forbidden_claims": ["500 EUR"],
                    "difficulty": "easy",
                }
            )

    summary = platform.dataset_factory.synthesize(
        "acme",
        n=3,
        generator=gen,
        executor=_FakeSynthExec(),
        max_cost_usd=0.0001,
    )
    assert summary["mode"] == "llm"
    assert summary["stopped_by_budget"] is True
    assert summary["cases"] == 1

    # Synthesize 2 cases within budget so we can review and freeze dev/test
    summary2 = platform.dataset_factory.synthesize(
        "acme",
        n=2,
        generator=gen,
        executor=_FakeSynthExec(),
        max_cost_usd=1.0,
    )
    assert summary2["cases"] == 2
    assert summary2["stopped_by_budget"] is False

    review = platform.review_dataset(
        "acme",
        [
            {
                "id": "c0000",
                "status": "edited",
                "by": "hugo",
                "query": "¿Qué tope aplica a viajes?",
                "reference_answer": "Hasta 250 EUR al día con factura.",
                "required_facts": [{"text": "250 EUR", "kind": "amount"}],
                "forbidden_claims": ["sin factura"],
                "expected_behavior": "answer",
            },
            {
                "id": "c0001",
                "status": "accepted",
                "by": "hugo",
            },
        ],
    )
    assert review["by_status"]["edited"] == 1
    assert review["by_status"]["accepted"] == 1
    frozen = platform.freeze_dataset("acme", split="50/50", seed=7)
    assert frozen["frozen"] is True


def test_multi_judge_jury_aggregation_and_cache(tmp_path: Path) -> None:
    class _FixedJudge:
        def __init__(self, score: int, quote: str) -> None:
            self.score = score
            self.quote = quote
            self.calls = 0

        def complete(self, prompt: str) -> str:
            self.calls += 1
            item = {
                "score": self.score,
                "justification": "evaluated",
                "evidence_quote": self.quote,
            }
            return json.dumps(
                {
                    "correctness": item,
                    "faithfulness": item,
                    "usefulness": item,
                    "tone": item,
                }
            )

    judge_a = ModelSpec(
        provider="openai-compatible",
        model="gpt-judge",
        base_url="https://llm.example/v1",
        parameters={"temperature": None, "effort": "high"},
    )
    judge_b = ModelSpec(
        provider="openai-compatible",
        model="qwen-judge",
        base_url="https://llm.example/v1",
    )
    cfg = ExperimentConfig(
        system_id="sys",
        dataset_id="ds",
        models=ModelsConfig(judges=[judge_a, judge_b]),
    )
    ds = GoldenDataset(
        version="v2",
        cases=[
            GoldenCase(
                id="q1",
                query="¿Cubre agua?",
                relevant_keywords=("agua",),
                reference_answer="Sí, hasta 1000 EUR.",
            )
        ],
    )
    res = ExperimentResult(
        experiment_id=cfg.experiment_id,
        config=cfg,
        cases=[
            CaseResult(
                case_id="q1",
                query="¿Cubre agua?",
                answer_text="Cubre hasta 1000 EUR.",
                evidence=[
                    {
                        "chunk_id": "c1",
                        "document_id": "doc",
                        "text": "La póliza cubre hasta 1000 EUR por agua.",
                    }
                ],
            )
        ],
    )
    exec_a = _FixedJudge(2, "cubre hasta 1000 EUR")
    exec_b = _FixedJudge(0, "cubre hasta 1000 EUR")
    report = evaluate_experiment(tmp_path, res, ds, executors=[exec_a, exec_b])
    assert report["panel_size"] == 2
    assert report["scores_0_2"]["correctness"] == 1.0
    assert report["inter_judge_agreement"]["exact_agreement_rate"] == 0.0
    assert exec_a.calls == 1 and exec_b.calls == 1

    # Second call hits cache for both judges
    report2 = evaluate_experiment(tmp_path, res, ds, executors=[exec_a, exec_b])
    assert report2["cache_hits"] == 2
    assert exec_a.calls == 1 and exec_b.calls == 1


def test_stats_and_paired_compare() -> None:
    ci = bootstrap_ci([1.0, 0.8, 0.9, 1.0, 0.7], seed=7)
    assert ci["low"] <= ci["mean"] <= ci["high"]
    test_same = paired_bootstrap_test([0.5, 0.5, 0.5, 0.5, 0.5], [0.5, 0.5, 0.5, 0.5, 0.5])
    assert test_same["significant"] is False

    cfg_a = ExperimentConfig(system_id="a", dataset_id="ds")
    cfg_b = ExperimentConfig(system_id="b", dataset_id="ds")
    cases_a = [
        CaseResult(
            case_id=f"q{i}",
            query="q",
            intent="faq",
            recall_at_k=0.5,
            ndcg_at_k=0.5,
            faithfulness=0.5,
            answer_relevance=0.5,
            behavior_accuracy=1.0,
        )
        for i in range(6)
    ]
    cases_b = [
        CaseResult(
            case_id=f"q{i}",
            query="q",
            intent="faq",
            recall_at_k=1.0,
            ndcg_at_k=1.0,
            faithfulness=1.0,
            answer_relevance=1.0,
            behavior_accuracy=1.0,
        )
        for i in range(6)
    ]
    comp = compare(
        ExperimentResult(
            experiment_id="a",
            config=cfg_a,
            metrics={"recall_at_k": 0.5, "ndcg_at_k": 0.5},
            cases=cases_a,
        ),
        ExperimentResult(
            experiment_id="b",
            config=cfg_b,
            metrics={"recall_at_k": 1.0, "ndcg_at_k": 1.0},
            cases=cases_b,
        ),
    )
    assert comp.case_outcomes["wins"] == 6
    assert comp.statistical_deltas["recall_at_k"]["significant"] is True
    assert "faq" in comp.by_intent


def test_ival_sweep_dry_run_resume_and_pareto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "home"
    monkeypatch.setenv("RAGEVAL_HOME", str(home))
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "doc.md").write_text(
        "# Política\n\nEl plazo máximo de devolución es de 30 días naturales.\n",
        encoding="utf-8",
    )
    ds_path = tmp_path / "ds.jsonl"
    GoldenDataset(
        version="v2",
        cases=[
            GoldenCase(
                id="q1",
                query="¿Cuál es el plazo de devolución?",
                relevant_keywords=("30 días", "devolución"),
                expected_facts=("30 días",),
            ),
            GoldenCase(
                id="q2",
                query="¿Cuántos días naturales hay de plazo?",
                relevant_keywords=("30 días",),
                expected_facts=("30 días",),
            ),
        ],
    ).save_jsonl(ds_path)

    platform = IvalPlatform(home)
    platform.register_system(
        SystemSpec(
            id="local-ref",
            name="Local Ref",
            kind="local",
            config={"source_dir": str(corpus), "storage_backend": "memory"},
        )
    )
    platform.register_dataset(ds_path, dataset_id="gold", corpus=corpus)

    matrix_path = tmp_path / "candidates.yaml"
    matrix_path.write_text(
        json.dumps(
            {
                "system_id": "local-ref",
                "dataset_id": "gold",
                "embeddings": [
                    {
                        "provider": "hashing",
                        "model": "local-hashing-v1",
                        "parameters": {"dimension": 128},
                    },
                    {
                        "provider": "hashing",
                        "model": "local-hashing-v1",
                        "parameters": {"dimension": 256},
                    },
                ],
                "rerankers": [
                    {"provider": "none", "model": "none"},
                    {"provider": "lexical", "model": "lexical-v1"},
                ],
            }
        ),
        encoding="utf-8",
    )

    assert ival_main(["sweep", "--matrix", str(matrix_path), "--dry-run"]) == 0
    dry_out = json.loads(capsys.readouterr().out)
    assert dry_out["dry_run"] is True
    assert dry_out["candidate_count"] == 4

    assert ival_main(["sweep", "--matrix", str(matrix_path)]) == 0
    run_out = json.loads(capsys.readouterr().out)
    assert run_out["executed_count"] == 4
    assert run_out["reused_count"] == 0
    assert len(run_out["leaderboard"]["entries"]) == 4
    assert run_out["decision"]["decision"] in {"winner", "tie", "no_eligible_candidate"}

    # Second sweep reuses all 4 cached experiments
    assert ival_main(["sweep", "--matrix", str(matrix_path)]) == 0
    resume_out = json.loads(capsys.readouterr().out)
    assert resume_out["executed_count"] == 0
    assert resume_out["reused_count"] == 4
