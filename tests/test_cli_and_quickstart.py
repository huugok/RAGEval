"""End-to-end tests for the single JSON-first `rageval` CLI and offline quickstart."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from rageval.cli import main

REPO = Path(__file__).resolve().parents[1]
CORPUS = REPO / "datasets" / "golden" / "documents"
GOLDEN = REPO / "datasets" / "golden" / "golden.jsonl"
BASELINE_RUN = REPO / "examples" / "quickstart" / "baseline_run.jsonl"
CANDIDATE_RUN = REPO / "examples" / "quickstart" / "candidate_run.jsonl"
REVIEWS = REPO / "examples" / "quickstart" / "answer_reviews.jsonl"


def _run_cli(
    capsys: pytest.CaptureFixture[str], argv: list[str]
) -> tuple[int, dict[str, Any], str]:
    code = main(argv)
    captured = capsys.readouterr()
    stream = captured.err if code else captured.out
    payload = json.loads(stream) if stream.strip().startswith("{") else {}
    return code, payload, captured.out


def test_manifest_exposes_workflow_and_schemas(capsys: pytest.CaptureFixture[str]) -> None:
    code, payload, _ = _run_cli(capsys, ["manifest"])
    assert code == 0
    assert payload["name"] == "rageval"
    assert set(payload["schemas"]) == {"GoldenCase", "RunEntry", "AnswerReview"}
    assert payload["exit_codes"]["validation_error"] == 2
    assert payload["exit_codes"]["not_found"] == 4


def test_full_cli_lifecycle(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    code, info, _ = _run_cli(capsys, ["corpus", "inspect", str(CORPUS)])
    assert code == 0
    assert info["document_count"] == 6

    resolved = tmp_path / "golden.resolved.jsonl"
    code, val, _ = _run_cli(
        capsys,
        [
            "dataset",
            "validate",
            str(GOLDEN),
            "--corpus",
            str(CORPUS),
            "--resolve-offsets",
            "--output",
            str(resolved),
            "--strict",
        ],
    )
    assert code == 0
    assert val["valid"] is True
    assert resolved.is_file()

    frozen_dir = tmp_path / "frozen"
    code, manifest, _ = _run_cli(
        capsys,
        [
            "dataset",
            "freeze",
            str(resolved),
            "--corpus",
            str(CORPUS),
            "--output",
            str(frozen_dir),
        ],
    )
    assert code == 0
    assert manifest["frozen"] is True

    base_rep = tmp_path / "base.json"
    cand_rep = tmp_path / "cand.json"
    cand_md = tmp_path / "cand.md"
    code, base_data, _ = _run_cli(
        capsys,
        [
            "evaluate",
            "--dataset",
            str(frozen_dir / "golden.jsonl"),
            "--run",
            str(BASELINE_RUN),
            "--k",
            "1,2,3",
            "--output",
            str(base_rep),
        ],
    )
    assert code == 0
    assert base_data["reranking"] is not None

    code, _cand_data, _ = _run_cli(
        capsys,
        [
            "evaluate",
            "--dataset",
            str(frozen_dir / "golden.jsonl"),
            "--run",
            str(CANDIDATE_RUN),
            "--k",
            "1,2,3",
            "--output",
            str(cand_rep),
            "--md",
            str(cand_md),
        ],
    )
    assert code == 0
    assert cand_md.is_file()

    code, diff_data, _ = _run_cli(capsys, ["compare", str(base_rep), str(cand_rep)])
    assert code == 0
    assert diff_data["overall_verdict"] == "improved"

    review_md = tmp_path / "review.md"
    code, prep_data, _ = _run_cli(
        capsys,
        [
            "answers",
            "prepare",
            "--dataset",
            str(frozen_dir / "golden.jsonl"),
            "--run",
            str(CANDIDATE_RUN),
            "--format",
            "md",
            "--output",
            str(review_md),
        ],
    )
    assert code == 0
    assert prep_data["total_items"] == 10
    assert review_md.is_file()

    final_rep = tmp_path / "final.json"
    code, imported, _ = _run_cli(
        capsys,
        [
            "answers",
            "import",
            "--report",
            str(cand_rep),
            "--reviews",
            str(REVIEWS),
            "--output",
            str(final_rep),
        ],
    )
    assert code == 0
    assert imported["answer_summary"]["pass_rate"] == 1.0


def test_cli_exit_codes_for_not_found_and_validation(capsys: pytest.CaptureFixture[str]) -> None:
    code, err, _ = _run_cli(capsys, ["corpus", "inspect", "/definitely/does/not/exist"])
    assert code == 4
    assert err["code"] == "not_found"

    code, err, _ = _run_cli(
        capsys,
        ["evaluate", "--dataset", str(GOLDEN), "--run", str(BASELINE_RUN), "--k", "0"],
    )
    assert code == 2
    assert err["code"] == "validation_error"


def test_offline_quickstart_script_succeeds(tmp_path: Path) -> None:
    env = os.environ.copy()
    env["RAGEVAL_DEMO_DIR"] = str(tmp_path / "demo")
    proc = subprocess.run(
        ["bash", str(REPO / "examples" / "quickstart" / "run_quickstart.sh")],
        cwd=REPO,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "# RAGEval Evaluation Report" in proc.stdout
    assert (tmp_path / "demo" / "comparison.json").is_file()
    assert (tmp_path / "demo" / "candidate_final.json").is_file()
