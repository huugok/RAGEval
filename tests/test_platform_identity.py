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
        llm=ModelSpec(
            provider="openai-compatible",
            model=llm_model,
            base_url="http://llm.test/v1",
        ),
        embedding=ModelSpec(provider="hashing", model=embedding_model),
        reranker=ModelSpec(provider="lexical", model="lexical-v1"),
    )


def test_model_specs_have_distinct_fingerprints() -> None:
    assert (
        ModelSpec(provider="openai-compatible", model="gpt-x").fingerprint
        != ModelSpec(provider="openai-compatible", model="gpt-y").fingerprint
    )
    assert (
        ModelSpec(provider="hashing", model="v1").fingerprint
        == ModelSpec(provider="hashing", model="v1").fingerprint
    )


def test_experiment_id_includes_models_and_artifact_hashes() -> None:
    base = ExperimentConfig(system_id="s", dataset_id="d", models=models("gpt-x"))
    different_llm = ExperimentConfig(system_id="s", dataset_id="d", models=models("gpt-y"))
    different_embedding = ExperimentConfig(
        system_id="s", dataset_id="d", models=models("gpt-x", "emb-v2")
    )
    different_dataset = base.model_copy(update={"dataset_checksum": "abc123"})
    different_system_version = base.model_copy(update={"system_version": "2.0"})
    different_rubric = base.model_copy(
        update={"models": base.models.model_copy(update={"rubric_hash": "r1"})}
    )
    assert len({base.experiment_id, different_llm.experiment_id}) == 2
    assert base.experiment_id != different_embedding.experiment_id
    assert base.experiment_id != different_dataset.experiment_id
    assert base.experiment_id != different_system_version.experiment_id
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
        ExperimentConfig(system_id=spec.id, dataset_id="d", models=models("gpt-y", "embedding-v2"))
    )
    assert first.index_name != second.index_name
    assert "embedding-v2" not in first.index_name
    assert first.health().details["index_name"] == first.index_name


def test_local_adapter_applies_model_specs_to_runtime_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[object] = []

    class CapturingPipeline:
        def __init__(self, settings: object) -> None:
            captured.append(settings)

    monkeypatch.setattr("rageval.platform.adapters.local.RAGPipeline", CapturingPipeline)
    monkeypatch.setenv("RAGEVAL_LLM_KEY", "llm-secret")
    monkeypatch.setenv("RAGEVAL_EMBED_KEY", "embedding-secret")
    spec = SystemSpec(
        id="runtime-models",
        name="Runtime models",
        kind="local",
        config={"storage_backend": "memory"},
    )
    models_config = ModelsConfig(
        llm=ModelSpec(
            provider="openai-compatible",
            model="candidate-llm",
            base_url="http://llm.test/v1",
            api_key_env="RAGEVAL_LLM_KEY",
            parameters={"temperature": 0.2, "seed": 7},
            prompt_template="Question: {{QUESTION}}\nEvidence: {{EVIDENCE}}",
            max_tokens=321,
            retries=2,
            input_price_per_1k=0.1,
            output_price_per_1k=0.2,
        ),
        embedding=ModelSpec(
            provider="openai-compatible",
            model="candidate-embedding",
            base_url="http://embedding.test/v1",
            api_key_env="RAGEVAL_EMBED_KEY",
            parameters={"dimension": 256},
        ),
    )
    LocalSystemAdapter(spec).configure(
        ExperimentConfig(system_id=spec.id, dataset_id="dataset", models=models_config)
    )
    settings = captured[0]
    assert settings.llm_provider == "openai-compatible"
    assert settings.llm_base_url == "http://llm.test/v1"
    assert settings.llm_model == "candidate-llm"
    assert settings.llm_api_key == "llm-secret"
    assert settings.llm_temperature == 0.2
    assert settings.llm_max_tokens == 321
    assert settings.llm_retries == 2
    assert settings.llm_parameters == {"seed": 7}
    assert settings.llm_prompt_template == models_config.llm.prompt_template
    assert settings.llm_input_price_per_1k == 0.1
    assert settings.embedding_provider == "openai-compatible"
    assert settings.embedding_base_url == "http://embedding.test/v1"
    assert settings.embedding_api_key == "embedding-secret"
    assert settings.embedding_dim == 256

    missing_url = ModelsConfig(llm=ModelSpec(provider="openai-compatible", model="candidate-llm"))
    with pytest.raises(ValueError, match="base_url"):
        LocalSystemAdapter(spec).configure(
            ExperimentConfig(system_id=spec.id, dataset_id="dataset", models=missing_url)
        )


def test_local_adapter_uses_reranker_model_spec_and_env_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[object] = []

    class CapturingPipeline:
        def __init__(self, settings: object) -> None:
            captured.append(settings)

    monkeypatch.setattr("rageval.platform.adapters.local.RAGPipeline", CapturingPipeline)
    monkeypatch.setenv("RAGEVAL_COHERE_KEY", "reranker-secret")
    spec = SystemSpec(
        id="runtime-reranker",
        name="Runtime reranker",
        kind="local",
        config={"storage_backend": "memory"},
    )
    models_config = ModelsConfig(
        reranker=ModelSpec(
            provider="cohere",
            model="rerank-v4",
            base_url="https://rerank.example",
            api_key_env="RAGEVAL_COHERE_KEY",
        )
    )
    LocalSystemAdapter(spec).configure(
        ExperimentConfig(system_id=spec.id, dataset_id="dataset", models=models_config)
    )
    assert captured[0].reranker_provider == "cohere"
    assert captured[0].reranker_model == "rerank-v4"
    assert captured[0].reranker_api_key == "reranker-secret"

    with pytest.raises(ValueError, match="disagree"):
        LocalSystemAdapter(spec).configure(
            ExperimentConfig(
                system_id=spec.id,
                dataset_id="dataset",
                reranker="none",
                models=models_config,
            )
        )


def test_model_spec_rejects_inline_credentials() -> None:
    with pytest.raises(ValidationError):
        ModelSpec(provider="x", model="y", api_key_env="lowercase-name")
    with pytest.raises(ValidationError):
        ModelSpec(provider="x", model="y", parameters={"api_key": "secret"})
    with pytest.raises(ValidationError):
        ModelSpec(
            provider="x",
            model="y",
            parameters={"client": {"headers": {"Authorization": "Bearer secret"}}},
        )
    with pytest.raises(ValidationError, match="base_url"):
        ModelSpec(
            provider="openai-compatible",
            model="gpt",
            base_url="https://user:password@example.test/v1",
        )


def test_experiment_identity_comprehensive_and_git_isolated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify all score-affecting fields change identity and git_sha is controllable."""
    monkeypatch.setattr("rageval.platform.runner.code_revision", lambda: "live-sha-ignored")
    base = ExperimentConfig(
        system_id="sys-a",
        dataset_id="ds-a",
        top_k=5,
        gold_span_overlap=0.6,
        comparison_mode="end_to_end",
        retrieval_mode="hybrid",
        reranker="lexical",
        alpha=0.5,
        min_rerank_score=0.0,
        repetitions=1,
        filters={"b": "2", "a": "1"},
        models=models("gpt-x", "emb-v1"),
        dataset_checksum="ds-chk-1",
        git_sha="pinned-rev-1",
        system_version="1.0",
        dataset_version="1.0",
    )
    # Canonical filters order and dataset_version label-only exclusion:
    same_canonical = base.model_copy(
        update={"filters": {"a": "1", "b": "2"}, "dataset_version": "2.0"}
    )
    assert base.experiment_id == same_canonical.experiment_id

    # Every relevant parameter or artifact change must produce a distinct ID:
    variants = [
        base.model_copy(update={"system_id": "sys-b"}),
        base.model_copy(update={"dataset_id": "ds-b"}),
        base.model_copy(update={"dataset_checksum": "ds-chk-2"}),
        base.model_copy(update={"system_version": "2.0"}),
        base.model_copy(update={"git_sha": "pinned-rev-2"}),
        base.model_copy(update={"top_k": 10}),
        base.model_copy(update={"gold_span_overlap": 0.75}),
        base.model_copy(update={"comparison_mode": "gold_context"}),
        base.model_copy(update={"retrieval_mode": "lexical"}),
        base.model_copy(update={"reranker": "none"}),
        base.model_copy(update={"alpha": 0.7}),
        base.model_copy(update={"min_rerank_score": 0.2}),
        base.model_copy(update={"repetitions": 3}),
        base.model_copy(update={"filters": {"a": "1", "b": "3"}}),
        base.model_copy(update={"models": models("gpt-z", "emb-v1")}),
        base.model_copy(update={"models": models("gpt-x", "emb-v2")}),
        base.model_copy(
            update={
                "models": base.models.model_copy(
                    update={"reranker": ModelSpec(provider="cohere", model="rerank-v3.5")}
                )
            }
        ),
        base.model_copy(
            update={
                "models": base.models.model_copy(
                    update={
                        "llm": ModelSpec(
                            provider="openai-compatible",
                            model="gpt-x",
                            base_url="http://llm.test/v1",
                            prompt_template="Q: {{QUESTION}}\nE: {{EVIDENCE}}",
                        )
                    }
                )
            }
        ),
        base.model_copy(
            update={
                "models": base.models.model_copy(
                    update={
                        "judge": ModelSpec(
                            provider="openai-compatible",
                            model="gpt-4o",
                            base_url="http://judge.test/v1",
                            prompt_template="Judge: {{INPUT_JSON}}",
                        )
                    }
                )
            }
        ),
        base.model_copy(
            update={"models": base.models.model_copy(update={"rubric_hash": "rubric-v2"})}
        ),
    ]
    ids = [base.experiment_id] + [v.experiment_id for v in variants]
    assert len(set(ids)) == len(ids)
