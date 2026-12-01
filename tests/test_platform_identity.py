"""Fase 0: experiment identity, caching and embedding-specific indexes."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rageval.platform.adapters import LocalSystemAdapter
from rageval.platform.identity import code_revision
from rageval.platform.models import (
    ExperimentConfig,
    ExperimentResult,
    ModelsConfig,
    ModelSpec,
    SystemSpec,
)
from rageval.platform.registry import ExperimentStore

ROOT = Path(__file__).resolve().parents[1]


def models(llm_model: str = "gpt-x", embedding_model: str = "local-hashing-v1") -> ModelsConfig:
    return ModelsConfig(
        llm=ModelSpec(provider="openai-compatible", model=llm_model),
        embedding=ModelSpec(provider="hashing", model=embedding_model),
        reranker=ModelSpec(provider="lexical", model="lexical-v1"),
    )


def test_model_specs_have_distinct_fingerprints() -> None:
    assert ModelSpec(provider="openai-compatible", model="gpt-x").fingerprint != ModelSpec(
        provider="openai-compatible", model="gpt-y"
    ).fingerprint
    assert ModelSpec(provider="hashing", model="v1").fingerprint == ModelSpec(
        provider="hashing", model="v1"
    ).fingerprint


def test_experiment_id_includes_models_and_artifact_hashes() -> None:
    base = ExperimentConfig(system_id="s", dataset_id="d", models=models("gpt-x"))
    different_llm = ExperimentConfig(system_id="s", dataset_id="d", models=models("gpt-y"))
    different_embedding = ExperimentConfig(
        system_id="s", dataset_id="d", models=models("gpt-x", "emb-v2")
    )
    different_dataset = base.model_copy(update={"dataset_checksum": "abc123"})
    different_rubric = base.model_copy(
        update={"models": base.models.model_copy(update={"rubric_hash": "r1"})}
    )
    assert len({base.experiment_id, different_llm.experiment_id}) == 2
    assert base.experiment_id != different_embedding.experiment_id
    assert base.experiment_id != different_dataset.experiment_id
    assert base.experiment_id != different_rubric.experiment_id
    assert code_revision()


def test_experiment_store_never_overwrites_an_existing_result(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path)
    config = ExperimentConfig(system_id="s", dataset_id="d", models=models("gpt-x"))
    first = ExperimentResult(
        experiment_id=config.experiment_id, config=config, metrics={"mrr": 0.9}
    )
    files = store.save(first)
    original = Path(files["result"]).read_text(encoding="utf-8")

    duplicate = ExperimentResult(
        experiment_id=config.experiment_id, config=config, metrics={"mrr": 0.1}
    )
    cached_files = store.save(duplicate)
    assert cached_files == files
    assert Path(files["result"]).read_text(encoding="utf-8") == original
    assert store.get(config.experiment_id).metrics["mrr"] == 0.9


def test_local_adapter_uses_a_separate_index_per_embedding(tmp_path: Path) -> None:
    spec = SystemSpec(
        id="local-index-test",
        name="Local",
        kind="local",
        config={
            "source_dir": str(ROOT / "datasets" / "golden" / "documents"),
            "storage_backend": "memory",
        },
    )
    first = LocalSystemAdapter(spec)
    first.configure(ExperimentConfig(system_id=spec.id, dataset_id="d", models=models("gpt-x")))
    second = LocalSystemAdapter(spec)
    second.configure(
        ExperimentConfig(
            system_id=spec.id, dataset_id="d", models=models("gpt-y", "embedding-v2")
        )
    )
    assert first.index_name != second.index_name
    assert "embedding-v2" not in first.index_name
    assert first.health().details["index_name"] == first.index_name


def test_model_spec_rejects_inline_credentials() -> None:
    with pytest.raises(ValidationError):
        ModelSpec(provider="x", model="y", api_key_env="lowercase-name")
    with pytest.raises(ValidationError):
        ModelSpec(provider="x", model="y", parameters={"api_key": "secret"})
