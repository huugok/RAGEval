"""Pointwise LLM judging with validated evidence, execution adapters and cache."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, Protocol, cast

import httpx
from pydantic import BaseModel, Field

from rageval.evaluation.datasets import GoldenCase, GoldenDataset
from rageval.evaluation.text import normalize_text
from rageval.judge_prompt import DEFAULT_JUDGE_PROMPT, JUDGE_PROMPT_VERSION
from rageval.platform.models import ExperimentResult, ModelSpec, digest
from rageval.platform.registry import atomic_write

DIMENSIONS = ("correctness", "faithfulness", "usefulness", "tone")
JudgeScore = Literal[0, 1, 2]


class JudgeDimensionResult(BaseModel):
    score: JudgeScore
    justification: str = Field(min_length=1)
    evidence_quote: str = Field(min_length=1)


class JudgeVerdict(BaseModel):
    case_id: str
    repetition: int = Field(default=0, ge=0)
    input_hash: str
    judge_hash: str
    correctness: JudgeDimensionResult
    faithfulness: JudgeDimensionResult
    usefulness: JudgeDimensionResult
    tone: JudgeDimensionResult


class CalibrationLabel(BaseModel):
    case_id: str = Field(min_length=1)
    repetition: int = Field(default=0, ge=0)
    correctness: JudgeScore
    faithfulness: JudgeScore
    usefulness: JudgeScore
    tone: JudgeScore


class JudgeExecutor(Protocol):
    def complete(self, prompt: str) -> str: ...


class OpenAICompatibleJudgeExecutor:
    """JSON-mode executor for OpenAI-compatible endpoints (Ollama, vLLM, etc.)."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        timeout: float = 90.0,
        client: httpx.Client | None = None,
    ) -> None:
        if not spec.base_url or not spec.model:
            raise ValueError("openai-compatible judge needs base_url and model")
        self.spec = spec
        self.timeout = timeout
        self.client = client

    def complete(self, prompt: str) -> str:
        api_key = ""
        if self.spec.api_key_env:
            api_key = os.environ.get(self.spec.api_key_env, "")
            if not api_key:
                raise ValueError(f"environment variable {self.spec.api_key_env} is not set")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        base_url = self.spec.base_url.rstrip("/")
        endpoint = (
            base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"
        )
        request = {
            "model": self.spec.model,
            "messages": [
                {
                    "role": "system",
                    "content": "Return a valid JSON object only. Do not include markdown.",
                },
                {"role": "user", "content": prompt},
            ],
            "temperature": 0,
            "max_tokens": self.spec.max_tokens or 1200,
            "response_format": {"type": "json_object"},
        }
        if self.client is not None:
            response = self.client.post(
                endpoint, headers=headers, json=request, timeout=self.timeout
            )
        else:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(endpoint, headers=headers, json=request)
        response.raise_for_status()
        payload = response.json()
        return str(payload["choices"][0]["message"]["content"])


class ClaudeCLIJudgeExecutor:
    """Run `claude -p` using the user's CLI subscription, never an API key."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        executable: str = "claude",
        timeout: float = 180.0,
        run: Any = subprocess.run,
    ) -> None:
        if spec.api_key_env:
            raise ValueError("claude-cli judge uses the CLI subscription, not API credentials")
        self.spec = spec
        self.executable = executable
        self.timeout = timeout
        self.run = run

    def complete(self, prompt: str) -> str:
        env = os.environ.copy()
        env.pop("ANTHROPIC_API_KEY", None)
        command = [
            self.executable,
            "-p",
            "--output-format",
            "json",
        ]
        if self.spec.model and self.spec.model not in {"default", "subscription"}:
            command.extend(["--model", self.spec.model])
        completed = cast(
            subprocess.CompletedProcess[str],
            self.run(
                command,
                input=prompt,
                text=True,
                capture_output=True,
                timeout=self.timeout,
                check=False,
                env=env,
            ),
        )
        if completed.returncode:
            detail = (completed.stderr or completed.stdout).strip()[-1000:]
            raise RuntimeError(f"claude -p failed ({completed.returncode}): {detail}")
        output = completed.stdout.strip()
        try:
            payload = json.loads(output)
        except json.JSONDecodeError:
            return output
        result_value: object = payload.get("result") if isinstance(payload, dict) else None
        if isinstance(result_value, str):
            return result_value
        return output


def make_judge_executor(spec: ModelSpec) -> JudgeExecutor:
    if spec.provider == "openai-compatible":
        return OpenAICompatibleJudgeExecutor(spec)
    if spec.provider == "claude-cli":
        if spec.api_key_env:
            raise ValueError("claude-cli judge must use the CLI subscription, not API credentials")
        return ClaudeCLIJudgeExecutor(spec)
    if spec.provider == "disabled":
        raise ValueError("LLM judge is disabled in this experiment")
    raise ValueError(f"unsupported judge provider: {spec.provider}")


class JudgeCache:
    """Content-addressed, immutable cache of pointwise judge verdicts."""

    def __init__(self, root: Path) -> None:
        self.directory = root / "cache" / "judge"

    def path(self, input_hash: str) -> Path:
        return self.directory / f"{input_hash}.json"

    def get(self, input_hash: str) -> JudgeVerdict | None:
        path = self.path(input_hash)
        if not path.is_file():
            return None
        try:
            return JudgeVerdict.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def put(self, verdict: JudgeVerdict) -> None:
        path = self.path(verdict.input_hash)
        if self.get(verdict.input_hash) is not None:
            return
        atomic_write(path, verdict.model_dump_json(indent=2))


def _strip_fence(text: str) -> str:
    match = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*", text, flags=re.DOTALL)
    return match.group(1) if match else text.strip()


def _family(spec: ModelSpec) -> str:
    if spec.family.strip():
        return spec.family.casefold().strip()
    if spec.provider == "claude-cli":
        return "anthropic/claude"
    model = spec.model.casefold().rsplit("/", 1)[-1]
    for family, prefixes in (
        ("anthropic/claude", ("claude",)),
        ("openai/gpt", ("gpt", "o1", "o3", "o4")),
        ("google/gemini", ("gemini",)),
        ("meta/llama", ("llama",)),
        ("alibaba/qwen", ("qwen",)),
        ("deepseek", ("deepseek",)),
        ("mistral", ("mistral", "codestral", "mixtral")),
        ("cohere/command", ("command",)),
    ):
        if model.startswith(prefixes):
            return family
    return f"{spec.provider.casefold()}/{model.split('-', 1)[0]}"


class JudgeService:
    """Evaluate one answer at a time; cache and verify every result."""

    def __init__(
        self,
        root: Path,
        spec: ModelSpec,
        judge_hash: str,
        *,
        executor: JudgeExecutor | None = None,
    ) -> None:
        self.spec = spec
        self.judge_hash = judge_hash
        self.executor = executor or make_judge_executor(spec)
        self.cache = JudgeCache(root)
        self.prompt_hash = digest(spec.prompt_template or DEFAULT_JUDGE_PROMPT)
        self.calls_made = 0
        self.cache_hits = 0
        self.retry_count = 0

    def _complete(self, prompt: str) -> str:
        for attempt in range(self.spec.retries + 1):
            try:
                return self.executor.complete(prompt)
            except httpx.HTTPStatusError as exc:
                retryable = exc.response.status_code == 429 or exc.response.status_code >= 500
                if not retryable or attempt == self.spec.retries:
                    raise
            except (httpx.TransportError, OSError, subprocess.TimeoutExpired):
                if attempt == self.spec.retries:
                    raise
            self.retry_count += 1
            time.sleep(min(0.2 * (2**attempt), 1.0))
        raise RuntimeError("judge executor exhausted retries")

    def _prompt(self, case: GoldenCase, answer: str, passages: list[dict[str, str]]) -> str:
        input_data = {
            "case": case.model_dump(mode="json", exclude={"review"}),
            "answer": re.sub(r"\[[A-Za-z0-9_-]{6,40}\]", "[source]", answer),
            "passages": passages,
        }
        serialized = json.dumps(input_data, ensure_ascii=False, sort_keys=True)
        template = self.spec.prompt_template or DEFAULT_JUDGE_PROMPT
        return template.replace("{{INPUT_JSON}}", serialized)

    def judge(
        self,
        case: GoldenCase,
        answer: str,
        passages: list[dict[str, str]],
        *,
        repetition: int = 0,
    ) -> JudgeVerdict | None:
        usable = [passage for passage in passages if passage.get("text", "").strip()]
        if not usable:
            return None
        input_data = {
            "schema": JUDGE_PROMPT_VERSION,
            "judge_hash": self.judge_hash,
            "prompt_hash": self.prompt_hash,
            "case": case.model_dump(mode="json", exclude={"review"}),
            "answer": answer,
            "passages": usable,
        }
        input_hash = digest(
            json.dumps(input_data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        cached = self.cache.get(input_hash)
        if cached is not None:
            self.cache_hits += 1
            return cached.model_copy(update={"case_id": case.id, "repetition": repetition})
        self.calls_made += 1
        raw = _strip_fence(self._complete(self._prompt(case, answer, usable)))
        parsed: Any = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError("judge response must be a JSON object")
        verdict = JudgeVerdict.model_validate(
            {
                "case_id": case.id,
                "repetition": repetition,
                "input_hash": input_hash,
                "judge_hash": self.judge_hash,
                **{dimension: parsed.get(dimension) for dimension in DIMENSIONS},
            }
        )
        normalized_passages = [normalize_text(item["text"]) for item in usable]
        for dimension in DIMENSIONS:
            quote = normalize_text(getattr(verdict, dimension).evidence_quote)
            if not quote or not any(quote in passage for passage in normalized_passages):
                raise ValueError(f"judge {dimension} evidence_quote must match a supplied passage")
        self.cache.put(verdict)
        return verdict


def evaluate_experiment(
    root: Path,
    result: ExperimentResult,
    dataset: GoldenDataset,
    *,
    executor: JudgeExecutor | None = None,
) -> dict[str, Any]:
    """Judge all cases with retrieved context and produce aggregate metrics."""
    spec = result.config.models.judge
    service = JudgeService(
        root,
        spec,
        result.config.models.judge_hash or digest(spec.fingerprint),
        executor=executor,
    )
    by_id = {case.id: case for case in dataset.cases}
    verdicts: list[JudgeVerdict] = []
    skipped: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    for row in result.cases:
        case = by_id.get(row.case_id)
        if case is None:
            raise ValueError(f"experiment case is missing from its dataset: {row.case_id}")
        passages = [
            {
                "chunk_id": str(item.get("chunk_id", "")),
                "document_id": str(item.get("document_id", "")),
                "text": str(item.get("text", "")),
            }
            for item in row.evidence
        ]
        try:
            verdict = service.judge(case, row.answer_text, passages, repetition=row.repetition)
        except Exception as exc:
            errors.append(
                {
                    "case_id": row.case_id,
                    "repetition": row.repetition,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            continue
        if verdict is None:
            skipped.append({"case_id": row.case_id, "repetition": row.repetition})
        else:
            verdicts.append(verdict)

    scores = {
        dimension: (
            sum(getattr(verdict, dimension).score for verdict in verdicts) / len(verdicts)
            if verdicts
            else 0.0
        )
        for dimension in DIMENSIONS
    }
    normalized = {f"judge_{key}": round(value / 2, 6) for key, value in scores.items()}
    judge_family = _family(spec)
    candidate_family = _family(result.config.models.llm)
    warnings: list[str] = []
    if judge_family == candidate_family:
        warnings.append(
            f"judge and candidate share the {judge_family} model family; "
            "consider using an independent judge"
        )
    return {
        "experiment_id": result.experiment_id,
        "judge_hash": service.judge_hash,
        "judge_model": spec.model,
        "judge_family": judge_family,
        "candidate_family": candidate_family,
        "prompt_hash": service.prompt_hash,
        "case_count": len(result.cases),
        "judged_count": len(verdicts),
        "calls_made": service.calls_made,
        "cache_hits": service.cache_hits,
        "retry_count": service.retry_count,
        "skipped": skipped,
        "errors": errors,
        "scores_0_2": {key: round(value, 6) for key, value in scores.items()},
        "metrics": normalized,
        "warnings": warnings,
        "reliability": {
            "status": "uncalibrated",
            "reliable": False,
            "cohen_kappa": None,
            "by_dimension": {},
            "label_count": 0,
        },
        "verdicts": [item.model_dump(mode="json") for item in verdicts],
    }


def cohen_kappa(human: Sequence[int], judge: Sequence[int]) -> float:
    """Cohen's kappa for two categorical annotators."""
    if len(human) != len(judge) or not human:
        raise ValueError("kappa needs equally sized, non-empty rating sequences")
    if any(value not in {0, 1, 2} for value in (*human, *judge)):
        raise ValueError("ratings must be 0, 1 or 2")
    count = len(human)
    observed = sum(left == right for left, right in zip(human, judge, strict=True)) / count
    expected = sum(
        human.count(category) * judge.count(category) / (count * count) for category in (0, 1, 2)
    )
    if expected == 1.0:
        return 1.0 if observed == 1.0 else 0.0
    return (observed - expected) / (1 - expected)


def calibrate_report(
    report: dict[str, Any],
    labels: Sequence[CalibrationLabel],
) -> dict[str, Any]:
    """Compare judge labels with at least 30 human labels and attach reliability."""
    if len(labels) < 30:
        raise ValueError(f"calibration requires at least 30 human labels; got {len(labels)}")
    keys = [(label.case_id, label.repetition) for label in labels]
    if len(keys) != len(set(keys)):
        raise ValueError("calibration labels contain duplicate case/repetition keys")
    if len({label.case_id for label in labels}) < 30:
        raise ValueError("calibration requires 30 distinct manually labeled cases")
    verdicts = {
        (verdict["case_id"], verdict["repetition"]): verdict for verdict in report["verdicts"]
    }
    missing = [key for key in keys if key not in verdicts]
    if missing:
        raise ValueError(f"judge verdict missing for {len(missing)} calibration labels")
    kappas = {
        dimension: cohen_kappa(
            [getattr(label, dimension) for label in labels],
            [verdicts[(label.case_id, label.repetition)][dimension]["score"] for label in labels],
        )
        for dimension in DIMENSIONS
    }
    average = sum(kappas.values()) / len(kappas)
    reliable = all(value >= 0.6 for value in kappas.values())
    calibrated = dict(report)
    calibrated["reliability"] = {
        "status": "reliable" if reliable else "unreliable",
        "reliable": reliable,
        "cohen_kappa": round(average, 6),
        "by_dimension": {key: round(value, 6) for key, value in kappas.items()},
        "label_count": len(labels),
    }
    return calibrated
