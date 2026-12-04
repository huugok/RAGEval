"""Tests for platform contracts, registries and adapters."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import httpx
import pytest
from pydantic import ValidationError

import rageval.platform.registry as registry_module
from rageval.platform.adapters import HTTPSystemAdapter, LocalSystemAdapter, make_adapter
from rageval.platform.errors import NotFoundError
from rageval.platform.errors import ValidationError as PlatformValidationError
from rageval.platform.models import (
    DatasetSpec,
    ExperimentConfig,
    ExperimentResult,
    FeedbackReport,
    ModelsConfig,
    ModelSpec,
    SystemSpec,
    digest,
)
from rageval.platform.registry import DatasetRegistry, ExperimentStore, SystemRegistry

ROOT = Path(__file__).resolve().parents[1]


def local_spec(tmp_path: Path) -> SystemSpec:
    return SystemSpec(
        id="local-test",
        name="Local reference",
        kind="local",
        config={
            "source_dir": str(ROOT / "datasets" / "golden" / "documents"),
            "storage_backend": "memory",
        },
    )


def http_spec() -> SystemSpec:
    return SystemSpec(
        id="external-test",
        name="External",
        kind="http",
        config={
            "retrieve_url": "http://localhost:9999/retrieve",
            "generate_url": "http://localhost:9999/generate",
            "health_url": "http://localhost:9999/health",
            "timeout_seconds": 1,
            "retries": 1,
        },
    )


def test_system_spec_validates_kind_urls_and_credentials() -> None:
    with pytest.raises(ValidationError, match="environment variable"):
        SystemSpec(id="bad", name="bad", kind="http", config={"api_key": "secret"})
    with pytest.raises(ValidationError, match="retrieve_url"):
        SystemSpec(id="bad", name="bad", kind="http", config={})
    referenced = SystemSpec(
        id="http-ref",
        name="HTTP with env credential",
        kind="http",
        config={
            "retrieve_url": "http://localhost/retrieve",
            "generate_url": "http://localhost/generate",
            "api_key_env": "RAGEVAL_TEST_KEY",
        },
    )
    assert referenced.config["api_key_env"] == "RAGEVAL_TEST_KEY"
    with pytest.raises(ValidationError, match="credentials"):
        SystemSpec(
            id="nested-secret",
            name="Bad",
            kind="http",
            config={
                "retrieve_url": "http://localhost/retrieve",
                "generate_url": "http://localhost/generate",
                "client": {"headers": [{"Authorization": "Bearer inline-secret"}]},
            },
        )
    with pytest.raises(ValidationError, match="URLs must not embed"):
        SystemSpec(
            id="url-secret",
            name="Bad URL",
            kind="http",
            config={
                "retrieve_url": "https://user:password@example.test/retrieve",
                "generate_url": "https://example.test/generate",
            },
        )
    spec = http_spec()
    assert spec.capabilities == ("retrieve", "generate")
    assert "secret" not in json.dumps(spec.model_dump())


def test_experiment_config_has_deterministic_id() -> None:
    config = ExperimentConfig(system_id="s", dataset_id="d", top_k=5)
    same = ExperimentConfig(system_id="s", dataset_id="d", top_k=5)
    other = ExperimentConfig(system_id="s", dataset_id="d", top_k=7)
    assert config.experiment_id == same.experiment_id
    assert config.experiment_id != other.experiment_id
    assert len(config.experiment_id) == 16
    with pytest.raises(ValidationError):
        ExperimentConfig(system_id="s", dataset_id="d", top_k=0)


def test_system_registry_roundtrip_and_errors(tmp_path: Path) -> None:
    registry = SystemRegistry(tmp_path)
    spec = local_spec(tmp_path)
    assert registry.register(spec) == spec
    assert registry.get("local-test").kind == "local"
    assert [item.id for item in registry.list()] == ["local-test"]
    with pytest.raises(PlatformValidationError):
        registry.register(spec)
    with pytest.raises(NotFoundError):
        registry.get("missing")
    # Persistence across instances
    assert SystemRegistry(tmp_path).get("local-test").name == "Local reference"
    registry.remove("local-test")
    assert registry.list() == []


def test_dataset_registry_validates_and_checksums(tmp_path: Path) -> None:
    registry = DatasetRegistry(tmp_path)
    source = ROOT / "datasets" / "golden" / "queries.jsonl"
    spec = registry.register(source, dataset_id="golden", version="1.0")
    assert isinstance(spec, DatasetSpec)
    assert spec.case_count == 15
    assert spec.checksum == digest(source.read_text(encoding="utf-8"))
    assert DatasetRegistry(tmp_path).load_cases("golden").cases[0].id == "q01"
    with pytest.raises(NotFoundError):
        registry.register(tmp_path / "missing.jsonl", dataset_id="bad")
    with pytest.raises(NotFoundError):
        registry.get("unknown")


def test_experiment_store_saves_artifacts(tmp_path: Path) -> None:
    store = ExperimentStore(tmp_path)
    config = ExperimentConfig(system_id="s", dataset_id="d")
    result = ExperimentResult(
        experiment_id=config.experiment_id, config=config, metrics={"mrr": 0.5}
    )
    feedback = FeedbackReport(experiment_id=config.experiment_id, summary="ok")
    files = store.save(
        result, feedback, trace=[{"event": "retrieve", "case_id": "q01"}]
    )
    assert Path(files["result"]).is_file()
    assert Path(files["trace"]).read_text().count("\n") == 1
    assert store.get(config.experiment_id).metrics["mrr"] == 0.5
    assert store.get_feedback(config.experiment_id).summary == "ok"
    assert store.list()[0]["experiment_id"] == config.experiment_id
    with pytest.raises(NotFoundError):
        store.get("does-not-exist")


def test_experiment_store_does_not_publish_partial_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ExperimentStore(tmp_path)
    config = ExperimentConfig(system_id="system", dataset_id="dataset")
    result = ExperimentResult(experiment_id=config.experiment_id, config=config)
    atomic_write = registry_module.atomic_write

    def fail_result(path: Path, content: str) -> None:
        if path.name == "result.json":
            raise OSError("simulated disk failure")
        atomic_write(path, content)

    monkeypatch.setattr(registry_module, "atomic_write", fail_result)
    with pytest.raises(OSError, match="simulated disk failure"):
        store.save(result, trace=[{"event": "retrieve"}])

    assert not store.run_dir(config.experiment_id).exists()
    assert not list(store.runs_dir.glob(f".{config.experiment_id}.tmp-*"))


def test_concurrent_experiment_saves_keep_one_complete_artifact_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = ExperimentStore(tmp_path)
    config = ExperimentConfig(system_id="system", dataset_id="dataset")
    first = ExperimentResult(
        experiment_id=config.experiment_id, config=config, metrics={"mrr": 0.1}
    )
    second = ExperimentResult(
        experiment_id=config.experiment_id, config=config, metrics={"mrr": 0.9}
    )
    barrier = Barrier(2)
    rename = registry_module.os.rename
    visible_during_save: list[dict[str, object]] = []

    def synchronized_rename(source: str | Path, destination: str | Path) -> None:
        visible_during_save.extend(store.list())
        barrier.wait(timeout=5)
        rename(source, destination)

    monkeypatch.setattr(registry_module.os, "rename", synchronized_rename)
    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(store.save, first, trace=[{"writer": "one"}])
        two = pool.submit(store.save, second, trace=[{"writer": "two"}])
        paths = [one.result(timeout=10), two.result(timeout=10)]

    assert paths[0] == paths[1]
    assert visible_during_save == []
    saved = store.get(config.experiment_id)
    assert saved.metrics["mrr"] in {0.1, 0.9}
    trace_path = Path(paths[0]["trace"])
    assert json.loads(trace_path.read_text(encoding="utf-8").splitlines()[0]) in [
        {"writer": "one"},
        {"writer": "two"},
    ]


def test_adapter_factory_selects_known_kinds(tmp_path: Path) -> None:
    assert isinstance(make_adapter(local_spec(tmp_path)), LocalSystemAdapter)
    assert isinstance(make_adapter(http_spec()), HTTPSystemAdapter)
    with pytest.raises(ValueError, match="unsupported"):
        make_adapter(SystemSpec.model_construct(id="xx", name="xx", kind="unknown", config={}))


def test_local_adapter_retrieves_and_generates(tmp_path: Path) -> None:
    adapter = LocalSystemAdapter(local_spec(tmp_path))
    adapter.configure(ExperimentConfig(system_id="local-test", dataset_id="golden", top_k=5))
    assert adapter.health().healthy
    items = adapter.retrieve("¿Cuál es el límite de comida?", 5)
    assert items and items[0].source_uri.endswith(".md")
    output = adapter.generate("¿Cuál es el límite de comida?", items[:1])
    assert not output.abstained and "25 EUR" in output.text
    assert output.citations and output.provider


def test_http_adapter_parses_responses_and_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    original_client = httpx.Client
    calls = {"count": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        if request.url.path == "/health":
            return httpx.Response(200, json={"ok": True})
        if request.url.path == "/retrieve":
            assert request.headers.get("Authorization") == "Bearer test-key"
            return httpx.Response(
                200,
                json={
                    "results": [
                        {"chunk_id": "abc123", "text": "texto", "score": 0.9, "document_id": "d1"}
                    ]
                },
            )
        if request.url.path == "/generate":
            payload = json.loads(request.content)
            assert payload["evidence"][0]["chunk_id"] == "abc123"
            return httpx.Response(
                200,
                json={
                    "text": "Respuesta [abc123]",
                    "citations": ["abc123"],
                    "confidence": 0.8,
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "cost_usd": 0.01},
                },
            )
        return httpx.Response(404)

    monkeypatch.setenv("RAGEVAL_TEST_KEY", "test-key")
    base = http_spec()
    spec = SystemSpec.model_validate(
        {
            **base.model_dump(mode="python"),
            "config": {**base.config, "api_key_env": "RAGEVAL_TEST_KEY"},
        }
    )
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: original_client(transport=httpx.MockTransport(handler)),
    )
    adapter = HTTPSystemAdapter(spec)
    assert adapter.health().healthy
    items = adapter.retrieve("q", 5)
    assert items[0].chunk_id == "abc123"
    output = adapter.generate("q", items)
    assert output.text == "Respuesta [abc123]"
    assert output.cost_usd == 0.01

    def failing(request: httpx.Request) -> httpx.Response:
        calls["count"] += 1
        return httpx.Response(500)

    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: original_client(transport=httpx.MockTransport(failing)),
    )
    with pytest.raises(RuntimeError, match="after 2 attempts"):
        adapter.retrieve("q", 5)


def test_http_adapter_forwards_non_secret_candidate_model_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_client = httpx.Client
    seen: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        seen.append(payload)
        if request.url.path == "/retrieve":
            return httpx.Response(
                200,
                json={"results": [{"chunk_id": "chunk-1", "text": "evidence"}]},
            )
        return httpx.Response(
            200,
            json={"text": "answer", "citations": ["chunk-1"]},
        )

    monkeypatch.setenv("RAGEVAL_LLM_KEY", "do-not-forward")
    monkeypatch.setattr(
        httpx,
        "Client",
        lambda *args, **kwargs: original_client(
            transport=httpx.MockTransport(handler)
        ),
    )
    experiment = ExperimentConfig(
        system_id="external-test",
        dataset_id="gold",
        models=ModelsConfig(
            llm=ModelSpec(
                provider="openai-compatible",
                model="candidate-model",
                base_url="http://provider.test/v1",
                api_key_env="RAGEVAL_LLM_KEY",
                prompt_template="Q {{QUESTION}}\n{{EVIDENCE}}",
            )
        ),
    )
    adapter = HTTPSystemAdapter(http_spec())
    with pytest.raises(ValueError, match="model_override"):
        adapter.configure(experiment)

    spec = http_spec().model_copy(
        update={"capabilities": ("retrieve", "generate", "model_override")}
    )
    adapter = HTTPSystemAdapter(spec)
    adapter.configure(experiment)
    evidence = adapter.retrieve("query", 3)
    adapter.generate("query", evidence)

    assert len(seen) == 2
    for payload in seen:
        assert payload["models"]["llm"]["model"] == "candidate-model"  # type: ignore[index]
        assert "api_key_env" not in payload["models"]["llm"]  # type: ignore[index]
        assert "do-not-forward" not in json.dumps(payload)
