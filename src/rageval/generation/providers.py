"""Grounded answer providers: deterministic extractive and OpenAI-compatible."""

from __future__ import annotations

import re
import time

import httpx

from rageval.domain import Document
from rageval.generation.base import GenerationRequest, GenerationResult, LLMProvider
from rageval.generation.context import SYSTEM_PROMPT, ContextBuilder
from rageval.indexing.embeddings import tokenize

_SENTENCE = re.compile(r"(?<=[.!?。])\s+|\n+")
_STOPWORDS = frozenset(
    {
        "el",
        "la",
        "los",
        "las",
        "de",
        "del",
        "por",
        "que",
        "es",
        "un",
        "una",
        "unos",
        "unas",
        "y",
        "o",
        "en",
        "al",
        "se",
        "su",
        "sus",
        "a",
        "lo",
        "the",
        "is",
        "of",
        "to",
        "and",
        "for",
        "with",
        "what",
        "how",
        "when",
        "who",
        "cual",
        "cuál",
        "cuanto",
        "cuánto",
    }
)


class ExtractiveLLMProvider:
    """Deterministic baseline: copies the best-supported evidence sentences.

    Each returned sentence carries its chunk id so the generator can validate
    every claim. This is a real answer strategy for small corpora, not a stub:
    it never invents text and never answers without evidence.
    """

    name = "extractive"

    def generate(self, request: GenerationRequest) -> GenerationResult:
        query_terms = set(tokenize(request.query)) - _STOPWORDS
        if not request.evidence:
            return GenerationResult(text="")
        best = max(item.rerank_score for item in request.evidence)
        candidates = [item for item in request.evidence if item.rerank_score >= best - 0.15]
        sentences: list[tuple[float, str, str]] = []
        for item in candidates:
            for sentence in _SENTENCE.split(item.excerpt):
                text = sentence.strip()
                if not text:
                    continue
                terms = set(tokenize(text)) - _STOPWORDS
                coverage = len(query_terms & terms) / len(query_terms) if query_terms else 0.0
                has_number = any(character.isdigit() for character in text)
                if coverage <= 0.0 or (len(text) < 25 and not has_number):
                    continue
                score = coverage + (0.1 if has_number else 0.0) + 0.05 * item.rerank_score
                sentences.append((score, text, item.hit.chunk.id))
        sentences.sort(key=lambda entry: (-entry[0], entry[2], entry[1]))
        selected: list[str] = []
        seen: set[str] = set()
        for score, text, chunk_id in sentences:
            if score <= 0 or text in seen:
                continue
            selected.append(f"{text} [{chunk_id}]")
            seen.add(text)
            if len(selected) >= request.max_sentences:
                break
        return GenerationResult(text=" ".join(selected))


class OpenAICompatibleLLMProvider:
    """HTTP adapter for any OpenAI-compatible chat-completions endpoint."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        temperature: float | None = 0.0,
        documents: dict[str, Document] | None = None,
        max_context_chars: int = 6000,
        prompt_template: str = "",
        retries: int = 0,
        input_price_per_1k: float = 0.0,
        output_price_per_1k: float = 0.0,
        timeout: float = 60.0,
    ) -> None:
        if not base_url or not model:
            raise ValueError("base_url and model are required")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.name = "openai-compatible"
        if prompt_template and (
            "{{QUESTION}}" not in prompt_template or "{{EVIDENCE}}" not in prompt_template
        ):
            raise ValueError("prompt_template must include {{QUESTION}} and {{EVIDENCE}}")
        self.context = ContextBuilder(documents or {}, max_context_chars, prompt_template)
        self.input_price_per_1k = input_price_per_1k
        self.output_price_per_1k = output_price_per_1k
        self.timeout = timeout
        self.retries = retries

    def generate(self, request: GenerationRequest) -> GenerationResult:
        prompt = self.context.prompt(request.query, request.evidence)
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body: dict[str, object] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        if request.temperature is not None:
            body["temperature"] = request.temperature
        if request.max_tokens:
            body["max_tokens"] = request.max_tokens
        for key, value in request.parameters.items():
            if key in {"model", "messages", "temperature", "max_tokens"}:
                continue
            if (
                key == "effort"
                and "reasoning_effort" not in request.parameters
                and "reasoning" not in request.parameters
            ):
                body["reasoning_effort"] = value
            else:
                body[key] = value
        for attempt in range(self.retries + 1):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        headers=headers,
                        json=body,
                    )
                    response.raise_for_status()
                    payload = response.json()
                break
            except httpx.HTTPStatusError as exc:
                if attempt == self.retries or (
                    exc.response.status_code != 429 and exc.response.status_code < 500
                ):
                    raise
            except httpx.TransportError:
                if attempt == self.retries:
                    raise
            time.sleep(min(0.1 * (attempt + 1), 0.5))
        text = payload["choices"][0]["message"]["content"].strip()
        usage = payload.get("usage", {})
        tokens_in = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)))
        tokens_out = int(usage.get("completion_tokens", usage.get("output_tokens", 0)))
        raw_cost = usage.get("cost")
        if isinstance(raw_cost, (int, float)) and raw_cost >= 0:
            cost = float(raw_cost)
        else:
            cost = (
                tokens_in / 1000 * self.input_price_per_1k
                + tokens_out / 1000 * self.output_price_per_1k
            )
        return GenerationResult(text, cost, tokens_in, tokens_out)


def make_llm_provider(
    name: str,
    *,
    base_url: str = "",
    model: str = "",
    api_key: str = "",
    temperature: float | None = 0.0,
    documents: dict[str, Document] | None = None,
    max_context_chars: int = 6000,
    prompt_template: str = "",
    retries: int = 0,
    input_price_per_1k: float = 0.0,
    output_price_per_1k: float = 0.0,
) -> LLMProvider:
    if name == "extractive":
        return ExtractiveLLMProvider()
    if name == "openai-compatible":
        return OpenAICompatibleLLMProvider(
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=temperature,
            documents=documents,
            max_context_chars=max_context_chars,
            prompt_template=prompt_template,
            retries=retries,
            input_price_per_1k=input_price_per_1k,
            output_price_per_1k=output_price_per_1k,
        )
    raise ValueError(f"unknown LLM provider: {name}")
