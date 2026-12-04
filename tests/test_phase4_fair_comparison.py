"""Fase 4: comparación justa con evidencia fija y contexto de oro."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock
from time import sleep

import pytest

from rageval.evaluation import GoldenCase, GoldSpan
from rageval.platform.errors import ExperimentError
from rageval.platform.evidence import EvidenceCache
from rageval.platform.models import (
    ExperimentConfig,
    ModelsConfig,
    ModelSpec,
    SystemSpec,
    digest,
)
from rageval.platform.registry import DatasetRegistry
from rageval.platform.service import IvalPlatform

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "datasets" / "golden" / "documents"
GOLD = "hasta 1000 EUR por daños por agua"


def dataset(tmp_path: Path, case: GoldenCase, name: str = "cases") -> Path:
    path = tmp_path / f"{name}.jsonl"
    path.write_text(case.model_dump_json() + "\n", encoding="utf-8")
    return path


def platform_with_system(tmp_path: Path, system_id: str) -> IvalPlatform:
    platform = IvalPlatform(tmp_path)
    platform.register_system(
        SystemSpec(
            id=system_id,
            name=system_id,
            kind="local",
            config={"source_dir": str(CORPUS), "storage_backend": "memory"},
        )
    )
    return platform


def trace_of(result: object) -> list[dict[str, object]]:
    path = Path(result.artifacts["trace"])
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_prompt_template_is_versioned_in_the_experiment_id() -> None:
    first = ModelSpec(
        provider="openai-compatible",
        model="m",
        base_url="http://llm.test/v1",
        prompt_template="v1\n{{QUESTION}}\n{{EVIDENCE}}",
        max_tokens=100,
        retries=2,
    )
    second = first.model_copy(
        update={"prompt_template": "v2\n{{QUESTION}}\n{{EVIDENCE}}"}
    )
    assert first.fingerprint != second.fingerprint
    config_a = ExperimentConfig(system_id="s", dataset_id="d", models=ModelsConfig(llm=first))
    config_b = ExperimentConfig(system_id="s", dataset_id="d", models=ModelsConfig(llm=second))
    assert config_a.models.prompt_hash == digest(first.prompt_template)
    assert config_a.experiment_id != config_b.experiment_id


def test_fixed_retrieval_cache_keys_include_retrieval_versions() -> None:
    config = ExperimentConfig(
        system_id="candidate",
        dataset_id="dataset",
        comparison_mode="fixed_retrieval",
        retrieval_system_id="reference",
    )
    base = EvidenceCache.key(config, "case-1", retrieval_version="v1")
    new_code = EvidenceCache.key(
        config.model_copy(update={"git_sha": "new-code"}), "case-1", retrieval_version="v1"
    )
    new_retriever = EvidenceCache.key(config, "case-1", retrieval_version="v2")
    assert base != new_code
    assert base != new_retriever


def test_fixed_retrieval_cache_lock_serializes_threads(tmp_path: Path) -> None:
    cache = EvidenceCache(tmp_path)
    state_lock = Lock()
    active = 0
    maximum_active = 0

    def work() -> None:
        nonlocal active, maximum_active
        with cache.lock("same-key"):
            with state_lock:
                active += 1
                maximum_active = max(maximum_active, active)
            sleep(0.02)
            with state_lock:
                active -= 1

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: work(), range(2)))
    assert maximum_active == 1


def test_fixed_retrieval_reuses_identical_evidence(tmp_path: Path) -> None:
    case = GoldenCase(
        id="c1",
        query="¿Qué daños cubre la póliza?",
        relevant_sources=["policy.md"],
        relevant_keywords=("daños",),
    )
    path = dataset(tmp_path, case)
    platform = platform_with_system(tmp_path, "candidate-a")
    platform.register_dataset(path, dataset_id="fixed", corpus=CORPUS)
    platform.register_system(
        SystemSpec(
            id="candidate-b",
            name="B",
            kind="local",
            config={"source_dir": str(CORPUS), "storage_backend": "memory"},
        )
    )
    registries = (tmp_path / "datasets.json", tmp_path / "systems.json")
    assert all(item.is_file() for item in registries)
    assert DatasetRegistry(tmp_path).get("fixed").corpus_source == str(CORPUS)

    common = {
        "system_id": "candidate-a",
        "dataset_id": "fixed",
        "comparison_mode": "fixed_retrieval",
        "retrieval_system_id": "candidate-a",
    }
    first, _ = platform.run_experiment(
        ExperimentConfig(
            **common,
            models=ModelsConfig(
                llm=ModelSpec(provider="extractive", model="extractive-a")
            ),
        )
    )
    second, _ = platform.run_experiment(
        ExperimentConfig(
            **{**common, "system_id": "candidate-b"},
            models=ModelsConfig(
                llm=ModelSpec(provider="extractive", model="extractive-b")
            ),
        )
    )
    first_trace = [event for event in trace_of(first) if event["event"] == "retrieve"]
    second_trace = [event for event in trace_of(second) if event["event"] == "retrieve"]
    assert len(first_trace) == len(second_trace) == 1
    assert first_trace[0]["source"] == "retrieved"
    assert second_trace[0]["source"] == "cache"
    assert first_trace[0]["evidence_fingerprint"] == second_trace[0]["evidence_fingerprint"]
    assert first.cases[0].relevant_ids == second.cases[0].relevant_ids


def test_gold_context_feeds_only_gold_excerpts(tmp_path: Path) -> None:
    case = GoldenCase(
        id="c1",
        query="Cobertura por agua",
        relevant_sources=["policy.md"],
        gold_spans=(GoldSpan(document_id="policy", start=0, end=len(GOLD), text=GOLD),),
    )
    path = dataset(tmp_path, case)
    platform = platform_with_system(tmp_path, "gold-system")
    platform.register_dataset(path, dataset_id="gold")
    config = ExperimentConfig(
        system_id="gold-system", dataset_id="gold", comparison_mode="gold_context"
    )
    result, _ = platform.run_experiment(config)
    retrieve = next(event for event in trace_of(result) if event["event"] == "retrieve")
    generate = next(event for event in trace_of(result) if event["event"] == "generate")
    assert retrieve["source"] == "gold"
    assert retrieve["result_ids"] == ["gold-0"]
    assert generate["comparison_mode"] == "gold_context"
    assert generate["evidence_fingerprint"] == retrieve["evidence_fingerprint"]
    assert result.cases[0].recall_at_k == 1.0


def test_gold_context_requires_gold_text(tmp_path: Path) -> None:
    case = GoldenCase(id="c1", query="Cobertura", relevant_sources=["policy.md"])
    path = dataset(tmp_path, case)
    platform = platform_with_system(tmp_path, "no-gold")
    platform.register_dataset(path, dataset_id="no-gold")
    with pytest.raises(ExperimentError):
        platform.run_experiment(
            ExperimentConfig(
                system_id="no-gold", dataset_id="no-gold", comparison_mode="gold_context"
            )
        )
