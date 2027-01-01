"""Bridge for delegating answer evaluation to the developer's own coding model."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from rageval.corpus import CorpusDocument, load_corpus_documents
from rageval.errors import NotFoundError, ValidationError
from rageval.metrics import mean
from rageval.models import (
    AnswerReview,
    AnswerReviewBundle,
    AnswerReviewItem,
    AnswerSummary,
    EvaluationReport,
    GoldenDataset,
    ReviewContextChunk,
    RunEntry,
    sha256_text,
)
from rageval.relevance import match_items_to_spans, resolve_span_text

ANSWER_RUBRIC = {
    "correctness": (
        "0 = wrong or contradicts golden excerpts; 1 = partially correct or misses key details; "
        "2 = accurate and aligned with golden excerpts (or properly abstains if unanswerable)."
    ),
    "faithfulness": (
        "0 = hallucinates unsupported facts; 1 = minor extrapolation beyond context; "
        "2 = every factual claim is grounded in the provided context."
    ),
    "completeness": (
        "0 = misses the core answer; 1 = covers part of the required excerpts/key_points; "
        "2 = covers all required excerpts and key_points cleanly."
    ),
    "verdict": (
        "'pass' = correctness=2 and faithfulness=2 and completeness>=1; "
        "'partial' = helpful but incomplete or minor flaw; "
        "'fail' = incorrect, unfaithful, or failed to abstain on an unanswerable question."
    ),
}


def prepare_answer_review(
    dataset: GoldenDataset,
    run_entries: Sequence[RunEntry],
    *,
    corpus_dir: str | Path | None = None,
    overlap_threshold: float = 0.6,
    max_context: int = 5,
) -> AnswerReviewBundle:
    """Build a compact review bundle for the developer's coding model to evaluate RAG answers."""
    if max_context < 1:
        raise ValidationError("max_context must be >= 1")
    documents: list[CorpusDocument] = (
        load_corpus_documents(corpus_dir) if corpus_dir is not None and str(corpus_dir) else []
    )
    by_id = {entry.case_id: entry for entry in run_entries}
    items: list[AnswerReviewItem] = []

    for case in dataset.cases:
        entry = by_id.get(case.id)
        if entry is None or entry.answer is None or not entry.answer.strip():
            continue

        resolved_spans = [(span, resolve_span_text(span, documents)) for span in case.gold_spans]
        if entry.reranked is not None:
            context_stage: Literal["reranked", "retrieved", "none"] = "reranked"
            raw_context = entry.reranked[:max_context]
        elif entry.retrieved:
            context_stage = "retrieved"
            raw_context = entry.retrieved[:max_context]
        else:
            context_stage = "none"
            raw_context = ()

        match = match_items_to_spans(resolved_spans, raw_context, threshold=overlap_threshold)
        context_chunks = [
            ReviewContextChunk(
                rank=idx + 1,
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                score=chunk.score,
                matches_gold=bool(match.item_matched_spans[idx]),
                matched_span_indices=list(match.item_matched_spans[idx]),
                text=chunk.text,
            )
            for idx, chunk in enumerate(raw_context)
        ]
        covered = sum(1 for rank in match.span_first_rank if rank is not None)

        items.append(
            AnswerReviewItem(
                case_id=case.id,
                query=case.query,
                type=case.type,
                difficulty=case.difficulty,
                answerable=case.answerable,
                gold_excerpts=[
                    {"document_id": span.document_id, "text": text} for span, text in resolved_spans
                ],
                key_points=list(case.key_points),
                notes=case.notes,
                context_stage=context_stage,
                context_used=context_chunks,
                gold_spans_covered=covered,
                total_gold_spans=len(resolved_spans),
                answer=entry.answer.strip(),
            )
        )

    canonical_run = "\n".join(
        entry.model_dump_json(exclude_none=True)
        for entry in sorted(run_entries, key=lambda item: item.case_id)
    )
    return AnswerReviewBundle(
        dataset_sha256=dataset.content_sha256,
        run_sha256=sha256_text(canonical_run),
        total_items=len(items),
        rubric=ANSWER_RUBRIC,
        output_schema=AnswerReview.model_json_schema(),
        items=items,
    )


def render_answer_bundle_markdown(bundle: AnswerReviewBundle) -> str:
    """Render an AnswerReviewBundle as concise Markdown for direct inspection by a coding agent."""
    lines = [
        "# Answer Review Bundle",
        "",
        f"Total answers to review: **{bundle.total_items}**",
        "",
        "## Rubric (0-2 per dimension)",
        "",
    ]
    for dim, desc in bundle.rubric.items():
        lines.append(f"- **{dim}:** {desc}")
    lines.append("")

    for item in bundle.items:
        lines.extend(
            [
                "---",
                f"## `{item.case_id}` ({item.type} · {item.difficulty} · "
                f"{'answerable' if item.answerable else 'UNANSWERABLE'})",
                "",
                f"**Question:** {item.query}",
                "",
                f"**Gold Excerpts** (covered in context: "
                f"{item.gold_spans_covered}/{item.total_gold_spans}):",
            ]
        )
        if item.gold_excerpts:
            for idx, excerpt in enumerate(item.gold_excerpts, start=1):
                lines.append(f"{idx}. `[{excerpt['document_id']}]` {excerpt['text']}")
        else:
            lines.append("- *(None — question is unanswerable; RAG should abstain)*")

        if item.key_points:
            lines.append("")
            lines.append("**Key points:** " + "; ".join(item.key_points))
        if item.notes:
            lines.append(f"**Notes:** {item.notes}")

        lines.extend(["", f"**Context sent to LLM (`{item.context_stage}`):**"])
        if item.context_used:
            for chunk in item.context_used:
                tag = "GOLD" if chunk.matches_gold else "noise"
                doc = f" [{chunk.document_id}]" if chunk.document_id else ""
                lines.append(f"- #{chunk.rank}{doc} ({tag}): {chunk.text}")
        else:
            lines.append("- *(no context chunks)*")

        lines.extend(["", "**RAG Answer:**", f"> {item.answer}", ""])

    return "\n".join(lines) + "\n"


def load_answer_reviews(path: str | Path) -> list[AnswerReview]:
    """Load AnswerReview records from a JSONL file written by the developer's model."""
    source = Path(path)
    if not source.is_file():
        raise NotFoundError(
            f"answer reviews file not found: {source}",
            "write one JSON object per line matching AnswerReview schema",
        )
    try:
        content = source.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValidationError(f"cannot read answer reviews {source}: {exc}") from exc

    reviews: list[AnswerReview] = []
    for line_no, raw in enumerate(content.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            reviews.append(AnswerReview.model_validate(json.loads(stripped)))
        except (json.JSONDecodeError, ValueError) as exc:
            raise ValidationError(
                f"invalid answer review at {source}:{line_no}: {exc}",
                "match AnswerReview fields: case_id, correctness, faithfulness, completeness, "
                "verdict, rationale",
            ) from exc

    if not reviews:
        raise ValidationError(f"answer reviews file is empty: {source}")

    ids = [r.case_id for r in reviews]
    if len(ids) != len(set(ids)):
        seen: set[str] = set()
        dups = sorted({cid for cid in ids if cid in seen or seen.add(cid)})  # type: ignore[func-returns-value]
        raise ValidationError(f"duplicate case_id in answer reviews: {', '.join(dups)}")
    return reviews


def import_answer_reviews(
    report: EvaluationReport,
    reviews: Sequence[AnswerReview],
) -> EvaluationReport:
    """Merge developer-model answer reviews into an EvaluationReport with root-cause attribution."""
    review_map = {review.case_id: review for review in reviews}
    known_ids = {case.case_id for case in report.cases}
    unknown = sorted(set(review_map) - known_ids)
    if unknown:
        raise ValidationError(
            f"answer reviews reference unknown case_id(s): {', '.join(unknown)}",
            "ensure every reviewed case_id exists in the evaluation report",
        )

    k_key = str(report.primary_k)
    updated_cases = []
    matched_reviews: list[AnswerReview] = []

    ret_ok_pass = 0
    ret_ok_fail = 0
    ret_miss_fail = 0
    ret_miss_pass = 0
    gen_fail_ids: list[str] = []
    ret_fail_ids: list[str] = []

    for case in report.cases:
        review = review_map.get(case.case_id)
        updated_cases.append(case.model_copy(update={"answer_review": review}))
        if review is None:
            continue
        matched_reviews.append(review)

        if not case.answerable:
            if review.verdict == "pass":
                ret_ok_pass += 1
            elif review.verdict == "fail":
                ret_ok_fail += 1
                gen_fail_ids.append(case.case_id)
            continue

        stage = case.reranking or case.retrieval
        retrieval_ok = bool(stage is not None and stage.full_coverage_at_k.get(k_key, 0.0) >= 1.0)
        if review.verdict == "pass":
            if retrieval_ok:
                ret_ok_pass += 1
            else:
                ret_miss_pass += 1
        elif review.verdict == "fail":
            if retrieval_ok:
                ret_ok_fail += 1
                gen_fail_ids.append(case.case_id)
            else:
                ret_miss_fail += 1
                ret_fail_ids.append(case.case_id)

    total = len(matched_reviews)
    summary = AnswerSummary(
        reviewed_cases=total,
        pass_rate=round(sum(1 for r in matched_reviews if r.verdict == "pass") / total, 4)
        if total
        else 0.0,
        partial_rate=round(sum(1 for r in matched_reviews if r.verdict == "partial") / total, 4)
        if total
        else 0.0,
        fail_rate=round(sum(1 for r in matched_reviews if r.verdict == "fail") / total, 4)
        if total
        else 0.0,
        mean_correctness=round(mean([float(r.correctness) for r in matched_reviews]), 4),
        mean_faithfulness=round(mean([float(r.faithfulness) for r in matched_reviews]), 4),
        mean_completeness=round(mean([float(r.completeness) for r in matched_reviews]), 4),
        retrieval_ok_and_answer_pass=ret_ok_pass,
        retrieval_ok_but_answer_fail=ret_ok_fail,
        retrieval_miss_and_answer_fail=ret_miss_fail,
        retrieval_miss_but_answer_pass=ret_miss_pass,
        generation_failure_case_ids=gen_fail_ids,
        retrieval_failure_case_ids=ret_fail_ids,
    )
    return report.model_copy(update={"cases": updated_cases, "answer_summary": summary})
