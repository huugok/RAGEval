from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from rageval.api.app import create_app
from rageval.evaluation.datasets import GoldenCase, GoldenDataset
from rageval.ival_cli import main as ival_main
from rageval.platform.errors import ValidationError
from rageval.platform.model_profiles import ModelRegistry
from rageval.platform.models import ModelSpec, SystemSpec
from rageval.platform.service import IvalPlatform


def _run_cli(
    capsys: pytest.CaptureFixture[str],
    argv: list[str],
) -> tuple[int, Any]:
    code = ival_main(argv)
    captured = capsys.readouterr()
    stream = captured.err if code else captured.out
    payload = json.loads(stream.strip().splitlines()[-1])
    return code, payload


def _setup_workspace(tmp_path: Path) -> tuple[Path, Path]:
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
    return corpus, ds_path


def test_cli_models_register_list_get_and_project_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "ival"
    monkeypatch.setenv("RAGEVAL_HOME", str(home))
    corpus, _ = _setup_workspace(tmp_path)

    code, _ = _run_cli(
        capsys,
        ["projects", "init", "acme", "--corpus", str(corpus), "--language", "es"],
    )
    assert code == 0

    code, reg = _run_cli(
        capsys,
        [
            "models",
            "register",
            "--id",
            "hash-base",
            "--role",
            "embedding",
            "--preset",
            "local-hashing",
            "--model",
            "local-hashing-v1",
            "--dimensions",
            "64",
            "--description",
            "Global hashing baseline",
        ],
    )
    assert code == 0
    assert reg["id"] == "hash-base"
    assert reg["spec"]["provider"] == "hashing"
    assert reg["spec"]["parameters"]["dimensions"] == 64
    assert (home / "models" / "hash-base.yaml").is_file()

    # Project-scoped profile with same id overrides global when --project is passed
    code, proj_reg = _run_cli(
        capsys,
        [
            "models",
            "register",
            "--project",
            "acme",
            "--id",
            "hash-base",
            "--role",
            "embedding",
            "--preset",
            "local-hashing",
            "--model",
            "local-hashing-v1",
            "--dimensions",
            "128",
        ],
    )
    assert code == 0
    assert proj_reg["spec"]["parameters"]["dimensions"] == 128
    assert (home / "projects" / "acme" / "models.yaml").is_file()

    code, global_got = _run_cli(capsys, ["models", "get", "hash-base"])
    assert code == 0
    assert global_got["spec"]["parameters"]["dimensions"] == 64

    code, proj_got = _run_cli(
        capsys, ["models", "get", "hash-base", "--project", "acme"]
    )
    assert code == 0
    assert proj_got["spec"]["parameters"]["dimensions"] == 128

    code, listed = _run_cli(
        capsys, ["models", "list", "--role", "embedding", "--project", "acme"]
    )
    assert code == 0
    assert len(listed) == 1
    assert listed[0]["id"] == "hash-base"


def test_catalog_yaml_json_presets_and_extends(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "ival"
    monkeypatch.setenv("RAGEVAL_HOME", str(home))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-openai")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-test-openrouter")

    catalog_yaml = tmp_path / "models.yaml"
    catalog_yaml.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "text-emb-3-large-1536",
                        "role": "embedding",
                        "preset": "openai",
                        "model": "text-embedding-3-large",
                        "dimensions": 1536,
                    },
                    {
                        "id": "text-emb-3-large-256",
                        "extends": "text-emb-3-large-1536",
                        "dimensions": 256,
                    },
                    {
                        "id": "o3-mini-medium",
                        "role": "llm",
                        "preset": "openrouter",
                        "model": "openai/o3-mini",
                        "temperature": None,
                        "effort": "medium",
                        "max_tokens": 800,
                        "input_price_per_1k": 0.0011,
                        "output_price_per_1k": 0.0044,
                    },
                    {
                        "id": "o3-mini-high",
                        "extends": "o3-mini-medium",
                        "reasoning_effort": "high",
                    },
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    code, registered = _run_cli(
        capsys, ["models", "register", "--from-file", str(catalog_yaml)]
    )
    assert code == 0
    assert [item["id"] for item in registered] == [
        "text-emb-3-large-1536",
        "text-emb-3-large-256",
        "o3-mini-medium",
        "o3-mini-high",
    ]
    emb_256 = registered[1]
    assert emb_256["spec"]["base_url"] == "https://api.openai.com/v1"
    assert emb_256["spec"]["api_key_env"] == "OPENAI_API_KEY"
    assert emb_256["spec"]["parameters"] == {"dimensions": 256}

    o3_high = registered[3]
    assert o3_high["spec"]["base_url"] == "https://openrouter.ai/api/v1"
    assert o3_high["spec"]["parameters"]["temperature"] is None
    assert "effort" not in o3_high["spec"]["parameters"]
    assert o3_high["spec"]["parameters"]["reasoning_effort"] == "high"

    # Also test JSON catalog with dict-style models and claude-cli/ollama presets
    catalog_json = tmp_path / "extra.json"
    catalog_json.write_text(
        json.dumps(
            {
                "models": {
                    "sonnet-judge": {
                        "role": "judge",
                        "preset": "claude-cli",
                        "model": "sonnet",
                        "effort": "high",
                    },
                    "ollama-qwen": {
                        "role": "llm",
                        "preset": "ollama",
                        "model": "qwen2.5:14b",
                        "temperature": 0.0,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    code, extra = _run_cli(
        capsys, ["models", "register", "--from-file", str(catalog_json)]
    )
    assert code == 0
    assert len(extra) == 2
    assert extra[0]["spec"]["provider"] == "claude-cli"
    assert extra[1]["spec"]["base_url"] == "http://localhost:11434/v1"


def test_experiment_identity_reproducibility_with_alias_and_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "ival"
    monkeypatch.setenv("RAGEVAL_HOME", str(home))
    corpus, ds_path = _setup_workspace(tmp_path)

    _run_cli(
        capsys,
        [
            "systems",
            "register",
            "--id",
            "local-ref",
            "--name",
            "Local Ref",
            "--kind",
            "local",
            "--config-json",
            json.dumps({"source_dir": str(corpus), "storage_backend": "memory"}),
        ],
    )
    _run_cli(
        capsys,
        ["datasets", "register", str(ds_path), "--id", "ds", "--corpus", str(corpus)],
    )
    _run_cli(
        capsys,
        [
            "models",
            "register",
            "--id",
            "emb-16",
            "--role",
            "embedding",
            "--preset",
            "local-hashing",
            "--model",
            "local-hashing-v1",
            "--dimensions",
            "16",
        ],
    )
    _run_cli(
        capsys,
        [
            "models",
            "register",
            "--id",
            "ext-default",
            "--role",
            "llm",
            "--preset",
            "local-extractive",
            "--model",
            "extractive-v1",
        ],
    )

    code, run_alias = _run_cli(
        capsys,
        [
            "experiments",
            "run",
            "--system",
            "local-ref",
            "--dataset",
            "ds",
            "--models-json",
            json.dumps({"llm": "ext-default", "embedding": "emb-16"}),
        ],
    )
    assert code == 0

    inline_models = {
        "llm": {"provider": "extractive", "model": "extractive-v1"},
        "embedding": {
            "provider": "hashing",
            "model": "local-hashing-v1",
            "parameters": {"dimensions": 16},
        },
    }
    code, run_inline = _run_cli(
        capsys,
        [
            "experiments",
            "run",
            "--system",
            "local-ref",
            "--dataset",
            "ds",
            "--models-json",
            json.dumps(inline_models),
        ],
    )
    assert code == 0
    assert run_alias["experiment_id"] == run_inline["experiment_id"]

    # Lightweight override on the alias changes the resolved ModelSpec hash -> new experiment_id
    code, run_override = _run_cli(
        capsys,
        [
            "experiments",
            "run",
            "--system",
            "local-ref",
            "--dataset",
            "ds",
            "--models-json",
            json.dumps(
                {
                    "llm": "ext-default",
                    "embedding": {"profile": "emb-16", "dimensions": 32},
                }
            ),
        ],
    )
    assert code == 0
    assert run_override["experiment_id"] != run_alias["experiment_id"]


def test_synthesize_and_sweep_resolve_aliases_and_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "ival"
    monkeypatch.setenv("RAGEVAL_HOME", str(home))
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    corpus, ds_path = _setup_workspace(tmp_path)

    _run_cli(
        capsys,
        ["projects", "init", "acme", "--corpus", str(corpus), "--language", "es"],
    )
    _run_cli(
        capsys,
        [
            "systems",
            "register",
            "--id",
            "local-ref",
            "--name",
            "Local Ref",
            "--kind",
            "local",
            "--config-json",
            json.dumps({"source_dir": str(corpus), "storage_backend": "memory"}),
        ],
    )
    _run_cli(
        capsys,
        ["datasets", "register", str(ds_path), "--id", "ds", "--corpus", str(corpus)],
    )

    catalog = tmp_path / "catalog.yaml"
    catalog.write_text(
        yaml.safe_dump(
            {
                "models": [
                    {
                        "id": "synth-o3",
                        "role": "llm",
                        "preset": "openrouter",
                        "model": "openai/o3-mini",
                        "temperature": None,
                        "effort": "low",
                        "input_price_per_1k": 0.001,
                        "output_price_per_1k": 0.004,
                    },
                    {
                        "id": "emb-hashing",
                        "role": "embedding",
                        "preset": "local-hashing",
                        "model": "local-hashing-v1",
                        "dimensions": 32,
                    },
                    {
                        "id": "rr-lexical",
                        "role": "reranker",
                        "preset": "local-lexical",
                        "model": "lexical-v1",
                    },
                    {
                        "id": "llm-extractive",
                        "role": "llm",
                        "preset": "local-extractive",
                        "model": "extractive-v1",
                    },
                    {
                        "id": "judge-cli",
                        "role": "judge",
                        "preset": "claude-cli",
                        "model": "sonnet",
                        "effort": "medium",
                    },
                ]
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    code, _ = _run_cli(capsys, ["models", "register", "--from-file", str(catalog)])
    assert code == 0

    # Synthesize dry-run using --generator alias
    code, synth_alias = _run_cli(
        capsys,
        [
            "datasets",
            "synthesize",
            "acme",
            "--n",
            "3",
            "--generator",
            "synth-o3",
            "--dry-run",
        ],
    )
    assert code == 0
    assert synth_alias["mode"] == "llm"
    assert synth_alias["dry_run"] is True
    assert synth_alias["cost_usd"] > 0

    # Synthesize dry-run using --generator-json profile + effort override
    code, synth_override = _run_cli(
        capsys,
        [
            "datasets",
            "synthesize",
            "acme",
            "--n",
            "2",
            "--generator-json",
            json.dumps({"profile": "synth-o3", "effort": "high"}),
            "--dry-run",
        ],
    )
    assert code == 0
    assert synth_override["mode"] == "llm"
    assert synth_override["calls"] == 2

    # Sweep matrix mixing grid aliases, lightweight overrides, and candidates
    matrix_path = tmp_path / "candidates.yaml"
    matrix_path.write_text(
        yaml.safe_dump(
            {
                "system_id": "local-ref",
                "dataset_id": "ds",
                "models": {"judge": "judge-cli"},
                "embeddings": [
                    "emb-hashing",
                    {"profile": "emb-hashing", "dimensions": 64},
                ],
                "rerankers": ["rr-lexical"],
                "llms": ["llm-extractive"],
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    code, sweep_out = _run_cli(
        capsys, ["sweep", "--matrix", str(matrix_path)]
    )
    assert code == 0
    assert sweep_out["executed_count"] == 2
    ids = [row["experiment_id"] for row in sweep_out["candidates"]]
    assert len(set(ids)) == 2


def test_early_validation_credentials_dimensions_and_effort(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    home = tmp_path / "ival"
    monkeypatch.setenv("RAGEVAL_HOME", str(home))
    monkeypatch.delenv("MISSING_KEY_ENV", raising=False)
    corpus, ds_path = _setup_workspace(tmp_path)

    _run_cli(
        capsys,
        ["projects", "init", "acme", "--corpus", str(corpus), "--language", "es"],
    )
    _run_cli(
        capsys,
        [
            "systems",
            "register",
            "--id",
            "local-ref",
            "--name",
            "Local Ref",
            "--kind",
            "local",
            "--config-json",
            json.dumps({"source_dir": str(corpus), "storage_backend": "memory"}),
        ],
    )
    _run_cli(
        capsys,
        ["datasets", "register", str(ds_path), "--id", "ds", "--corpus", str(corpus)],
    )

    # 1. Unset api_key_env fails on register unless --allow-missing-env
    code, err = _run_cli(
        capsys,
        [
            "models",
            "register",
            "--id",
            "missing-env-llm",
            "--role",
            "llm",
            "--preset",
            "openai",
            "--model",
            "gpt-4o-mini",
            "--api-key-env",
            "MISSING_KEY_ENV",
        ],
    )
    assert code == 2
    assert "MISSING_KEY_ENV" in err["message"]

    # 2. Invalid effort fails on register
    code, err_eff = _run_cli(
        capsys,
        [
            "models",
            "register",
            "--id",
            "bad-effort",
            "--role",
            "llm",
            "--preset",
            "local-extractive",
            "--model",
            "extractive-v1",
            "--effort",
            "turbo",
        ],
    )
    assert code == 2
    assert "effort" in err_eff["message"]

    # 3. Invalid dimensions (<=0 or <8 for hashing or on llm) fail on register
    code, err_dim = _run_cli(
        capsys,
        [
            "models",
            "register",
            "--id",
            "bad-dim",
            "--role",
            "embedding",
            "--preset",
            "local-hashing",
            "--model",
            "local-hashing-v1",
            "--dimensions",
            "4",
        ],
    )
    assert code == 2
    assert "dimensions" in err_dim["message"]

    code, err_role_dim = _run_cli(
        capsys,
        [
            "models",
            "register",
            "--id",
            "llm-with-dim",
            "--role",
            "llm",
            "--preset",
            "local-extractive",
            "--model",
            "extractive-v1",
            "--dimensions",
            "256",
        ],
    )
    assert code == 2
    assert "embedding" in err_role_dim["message"]

    # 4. Register with --allow-missing-env, then verify --dry-run catches missing env early
    code, _ = _run_cli(
        capsys,
        [
            "models",
            "register",
            "--id",
            "missing-env-llm",
            "--role",
            "llm",
            "--preset",
            "openai",
            "--model",
            "gpt-4o-mini",
            "--api-key-env",
            "MISSING_KEY_ENV",
            "--allow-missing-env",
        ],
    )
    assert code == 0

    code, err_exp = _run_cli(
        capsys,
        [
            "experiments",
            "run",
            "--system",
            "local-ref",
            "--dataset",
            "ds",
            "--models-json",
            json.dumps({"llm": "missing-env-llm"}),
            "--dry-run",
        ],
    )
    assert code == 2
    assert "MISSING_KEY_ENV" in err_exp["message"]

    matrix_path = tmp_path / "missing_env_sweep.yaml"
    matrix_path.write_text(
        yaml.safe_dump(
            {
                "system_id": "local-ref",
                "dataset_id": "ds",
                "llms": ["missing-env-llm"],
            }
        ),
        encoding="utf-8",
    )
    code, err_sweep = _run_cli(
        capsys, ["sweep", "--matrix", str(matrix_path), "--dry-run"]
    )
    assert code == 2
    assert "MISSING_KEY_ENV" in err_sweep["message"]

    code, err_synth = _run_cli(
        capsys,
        [
            "datasets",
            "synthesize",
            "acme",
            "--n",
            "2",
            "--generator",
            "missing-env-llm",
            "--dry-run",
        ],
    )
    assert code == 2
    assert "MISSING_KEY_ENV" in err_synth["message"]

    # Once env var is set, dry-run passes for all three
    monkeypatch.setenv("MISSING_KEY_ENV", "sk-now-set")
    code, ok_exp = _run_cli(
        capsys,
        [
            "experiments",
            "run",
            "--system",
            "local-ref",
            "--dataset",
            "ds",
            "--models-json",
            json.dumps({"llm": "missing-env-llm"}),
            "--dry-run",
        ],
    )
    assert code == 0
    assert ok_exp["dry_run"] is True

    code, ok_sweep = _run_cli(
        capsys, ["sweep", "--matrix", str(matrix_path), "--dry-run"]
    )
    assert code == 0
    assert ok_sweep["dry_run"] is True


def test_http_api_models_endpoints_and_experiment_aliases(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RAGEVAL_HOME", str(tmp_path / "ival"))
    corpus, ds_path = _setup_workspace(tmp_path)
    platform = IvalPlatform(tmp_path / "ival")
    platform.register_system(
        SystemSpec(
            id="local-ref",
            name="Local Ref",
            kind="local",
            config={"source_dir": str(corpus), "storage_backend": "memory"},
        )
    )
    platform.register_dataset(ds_path, dataset_id="ds", corpus=corpus)

    client = TestClient(create_app())

    resp = client.post(
        "/v1/models",
        json={
            "id": "emb-32",
            "role": "embedding",
            "spec": {
                "preset": "local-hashing",
                "model": "local-hashing-v1",
                "dimensions": 32,
            },
        },
    )
    assert resp.status_code == 201
    assert resp.json()["spec"]["parameters"]["dimensions"] == 32

    list_resp = client.get("/v1/models", params={"role": "embedding"})
    assert list_resp.status_code == 200
    assert [item["id"] for item in list_resp.json()] == ["emb-32"]

    get_resp = client.get("/v1/models/emb-32")
    assert get_resp.status_code == 200
    assert get_resp.json()["id"] == "emb-32"

    exp_resp = client.post(
        "/v1/experiments",
        json={
            "system_id": "local-ref",
            "dataset_id": "ds",
            "models": {"embedding": "emb-32"},
        },
    )
    assert exp_resp.status_code == 201
    assert exp_resp.json()["status"] == "completed"


def test_registry_role_mismatch_raises_validation_error(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "ival")
    registry.register(
        {
            "id": "emb-only",
            "role": "embedding",
            "spec": ModelSpec(provider="hashing", model="local-hashing-v1").model_dump(),
        }
    )
    platform = IvalPlatform(tmp_path / "ival")
    with pytest.raises(ValidationError):
        platform.resolve_model("emb-only", role="llm")
