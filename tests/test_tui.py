from __future__ import annotations

import json
from pathlib import Path

import pytest

from rageval.evaluation.datasets import GoldenCase, GoldenDataset
from rageval.ival_cli import main as ival_main
from rageval.platform.models import ExperimentConfig, ModelsConfig, ModelSpec, SystemSpec
from rageval.platform.service import IvalPlatform


def _setup_populated_platform(tmp_path: Path) -> tuple[IvalPlatform, str, str]:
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
    platform.init_project("acme", corpus=corpus, language="es", budget_usd=5.0)
    platform.register_system(
        SystemSpec(
            id="local-ref",
            name="Local Ref",
            kind="local",
            config={"source_dir": str(corpus), "storage_backend": "memory"},
        )
    )
    platform.register_dataset(ds_path, dataset_id="ds", corpus=corpus)
    platform.register_model(
        {
            "id": "emb-16",
            "role": "embedding",
            "preset": "local-hashing",
            "model": "local-hashing-v1",
            "dimensions": 16,
        }
    )

    res_a, _ = platform.run_experiment(
        ExperimentConfig(
            system_id="local-ref",
            dataset_id="ds",
            top_k=5,
            retrieval_mode="lexical",
        )
    )
    res_b, _ = platform.run_experiment(
        ExperimentConfig(
            system_id="local-ref",
            dataset_id="ds",
            top_k=5,
            retrieval_mode="hybrid",
            models=ModelsConfig(
                embedding=ModelSpec(
                    provider="hashing",
                    model="local-hashing-v1",
                    parameters={"dimensions": 16},
                )
            ),
        )
    )
    return platform, res_a.experiment_id, res_b.experiment_id


def test_tui_print_empty_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path / "ival"))
    for view in ("overview", "experiments", "leaderboard", "models", "systems", "projects"):
        code = ival_main(["tui", "--view", view, "--print"])
        assert code == 0
        out = capsys.readouterr().out
        assert out.strip()


def test_tui_print_all_views_and_non_tty_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path / "ival"))
    _, exp_a, exp_b = _setup_populated_platform(tmp_path)

    # Non-TTY automatic fallback (without --print) prints overview cleanly
    code = ival_main(["tui"])
    assert code == 0
    overview = capsys.readouterr().out
    assert "RAGEval / Ival — Overview" in overview
    assert exp_a in overview

    code = ival_main(["tui", "--view", "experiments", "--print"])
    assert code == 0
    exps_out = capsys.readouterr().out
    assert exp_a in exps_out
    assert exp_b in exps_out
    assert "Recall@k" in exps_out

    code = ival_main(["tui", "--view", "leaderboard", "--print"])
    assert code == 0
    lb_out = capsys.readouterr().out
    assert "Leaderboard" in lb_out
    assert "Score" in lb_out

    code = ival_main(["tui", "--view", "models", "--print"])
    assert code == 0
    models_out = capsys.readouterr().out
    assert "emb-16" in models_out
    assert "dimensions=16" in models_out

    code = ival_main(["tui", "--view", "systems", "--print"])
    assert code == 0
    sys_out = capsys.readouterr().out
    assert "local-ref" in sys_out
    assert "ds" in sys_out

    code = ival_main(["tui", "--view", "projects", "--print"])
    assert code == 0
    proj_out = capsys.readouterr().out
    assert "acme" in proj_out

    code = ival_main(["tui", "--view", "detail", "--experiment", exp_a, "--print"])
    assert code == 0
    detail_out = capsys.readouterr().out
    assert f"Experiment {exp_a}" in detail_out
    assert "Metrics:" in detail_out
    assert "Feedback:" in detail_out
    assert "q1" in detail_out

    code = ival_main(
        ["tui", "--view", "compare", "--baseline", exp_a, "--candidate", exp_b, "--print"]
    )
    assert code == 0
    cmp_out = capsys.readouterr().out
    assert f"Comparison: {exp_a} (baseline) vs {exp_b} (candidate)" in cmp_out
    assert "Delta" in cmp_out


def test_tui_validation_errors_emit_structured_stderr(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path / "ival"))

    code = ival_main(["tui", "--view", "detail", "--print"])
    assert code == 2
    err = json.loads(capsys.readouterr().err.strip())
    assert err["code"] == "validation_error"

    code = ival_main(["tui", "--view", "compare", "--baseline", "a", "--print"])
    assert code == 2
    err2 = json.loads(capsys.readouterr().err.strip())
    assert err2["code"] == "validation_error"
