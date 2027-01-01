"""Grounded answer generation with citation validation and abstention."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

from rageval.config import Settings
from rageval.domain import Answer, Citation, Document, Evidence
from rageval.generation.base import GenerationRequest, GenerationResult, LLMProvider
from rageval.indexing.embeddings import tokenize
from rageval.logging import get_logger

logger = get_logger(__name__)

_CITATION = re.compile(r"\[([A-Za-z0-9_-]{6,40})\]")
_CITATION_ATTACH = re.compile(r"([.!?。])\s+(\[[A-Za-z0-9_-]{6,40}\])")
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
_NEGATIONS = frozenset(
    {
        "no",
        "not",
        "sin",
        "nunca",
        "jamás",
        "ni",
        "excluye",
        "excluidos",
        "excepto",
        "never",
        "without",
        "neither",
    }
)

_ABSTENTION_TEXT = {
    "no_results": "No hay evidencia indexada para responder a esta pregunta.",
    "insufficient_evidence": (
        "No puedo responder con fiabilidad: la evidencia recuperada es insuficiente "
        "o no guarda relación con la pregunta."
    ),
    "ambiguous_evidence": (
        "La evidencia recuperada es ambigua y no permite distinguir una respuesta fiable."
    ),
    "conflicting_evidence": (
        "La evidencia recuperada contiene afirmaciones contradictorias sobre la pregunta."
    ),
}


def coverage(query: str, texts: Sequence[str]) -> float:
    terms = set(tokenize(query)) - _STOPWORDS
    if not terms:
        return 0.0
    found: set[str] = set()
    for text in texts:
        found.update(set(tokenize(text)) - _STOPWORDS)
    return len(terms & found) / len(terms)


def _is_negated(text: str) -> bool:
    return bool(set(tokenize(text)) & _NEGATIONS)


class GroundedGenerator:
    """Validates LLM output against evidence before returning an answer."""

    def __init__(
        self,
        documents: Mapping[str, Document],
        provider: LLMProvider,
        settings: Settings,
    ) -> None:
        self.documents = documents
        self.provider = provider
        self.settings = settings

    def assess(self, query: str, evidence: Sequence[Evidence]) -> tuple[float, str | None]:
        """Return confidence and an optional abstention reason."""
        if not evidence:
            return 0.0, "no_results"
        term_coverage = max(coverage(query, [item.excerpt]) for item in evidence)
        if term_coverage == 0.0:
            return 0.0, "insufficient_evidence"

        top = evidence[0].rerank_score
        mean = sum(item.rerank_score for item in evidence) / len(evidence)
        confidence = min(1.0, 0.6 * top + 0.25 * mean + 0.15 * term_coverage)

        if len(evidence) >= 2:
            first, second = evidence[0], evidence[1]
            close = abs(first.rerank_score - second.rerank_score) <= self.settings.conflict_margin
            first_tokens = set(tokenize(first.excerpt))
            second_tokens = set(tokenize(second.excerpt))
            union = first_tokens | second_tokens
            similarity = len(first_tokens & second_tokens) / len(union) if union else 0.0
            both_on_topic = (
                min(coverage(query, [first.excerpt]), coverage(query, [second.excerpt])) >= 0.8
            )
            if (
                close
                and similarity >= 0.3
                and both_on_topic
                and _is_negated(first.excerpt) != _is_negated(second.excerpt)
            ):
                return confidence, "conflicting_evidence"
            if (
                close
                and similarity < 0.15
                and term_coverage < 0.5
                and confidence < self.settings.min_confidence
            ):
                return confidence, "ambiguous_evidence"

        if confidence < self.settings.min_confidence:
            return confidence, "insufficient_evidence"
        return confidence, None

    def _citations(self, markers: set[str], evidence: Sequence[Evidence]) -> list[Citation]:
        by_id = {item.hit.chunk.id: item for item in evidence}
        ordered_ids: list[str] = []
        seen: set[str] = set()
        for item in evidence:
            chunk_id = item.hit.chunk.id
            if chunk_id in markers and chunk_id not in seen:
                ordered_ids.append(chunk_id)
                seen.add(chunk_id)
        citations: list[Citation] = []
        for chunk_id in ordered_ids:
            item = by_id[chunk_id]
            document = self.documents.get(item.hit.chunk.document_id)
            citations.append(
                Citation(
                    chunk_id=chunk_id,
                    document_id=item.hit.chunk.document_id,
                    source_uri=document.source_uri if document else item.hit.chunk.document_id,
                    title=document.title if document else item.hit.chunk.document_id,
                    section_path=item.hit.chunk.section_path,
                    quote=item.excerpt,
                )
            )
        return citations

    def generate(
        self,
        query: str,
        evidence: Sequence[Evidence],
        *,
        latency_ms: float = 0.0,
    ) -> Answer:
        confidence, reason = self.assess(query, evidence)
        if reason is not None:
            logger.info("answer abstained", reason=reason, confidence=round(confidence, 3))
            return Answer(
                query=query,
                text=_ABSTENTION_TEXT[reason],
                confidence=confidence,
                abstained=True,
                abstention_reason=reason,
                evidence=list(evidence),
                latency_ms=latency_ms,
                provider=self.provider.name,
            )

        result: GenerationResult = self.provider.generate(
            GenerationRequest(
                query=query,
                evidence=tuple(evidence),
                max_sentences=self.settings.max_sentences_per_answer,
                temperature=self.settings.llm_temperature,
                max_tokens=self.settings.llm_max_tokens,
                parameters=self.settings.llm_parameters,
            )
        )
        valid_ids = {item.hit.chunk.id for item in evidence}
        generated = _CITATION_ATTACH.sub(r"\2\1", result.text)
        kept_sentences: list[str] = []
        used_markers: set[str] = set()
        for sentence in _SENTENCE.split(generated):
            text = sentence.strip()
            if not text:
                continue
            markers = {marker for marker in _CITATION.findall(text) if marker in valid_ids}
            if not markers:
                logger.debug("discarding uncited sentence", sentence=text[:120])
                continue
            content = _CITATION.sub("", text).strip()
            if not content:
                if kept_sentences:
                    kept_sentences[-1] = f"{kept_sentences[-1]} {text}"
                continue
            kept_sentences.append(text)
            used_markers.update(markers)

        invalid = [marker for marker in _CITATION.findall(generated) if marker not in valid_ids]
        issues = ["invalid_citation_format"] if invalid else []
        if not kept_sentences:
            # A malformed citation is a formatting defect, not an abstention:
            # the generated text is kept so scoring can measure it separately.
            return Answer(
                query=query,
                text=generated or result.text,
                confidence=confidence,
                citation_issues=issues or ["missing_citation"],
                evidence=list(evidence),
                latency_ms=latency_ms,
                cost_usd=result.cost_usd,
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                provider=self.provider.name,
            )

        return Answer(
            query=query,
            text=" ".join(kept_sentences),
            citations=self._citations(used_markers, evidence),
            citation_issues=issues,
            confidence=confidence,
            evidence=list(evidence),
            latency_ms=latency_ms,
            cost_usd=result.cost_usd,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            provider=self.provider.name,
        )
