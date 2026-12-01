"""Deterministic, evidence-backed diagnosis of experiment results."""

from __future__ import annotations

from collections import defaultdict

from rageval.platform.models import ExperimentResult, Finding, RecommendedAction


def _action(
    action_id: str,
    description: str,
    config_path: str,
    suggested_value: str,
    expected_effect: str,
    priority: int,
) -> RecommendedAction:
    return RecommendedAction(
        action_id=action_id,
        description=description,
        config_path=config_path,
        suggested_value=suggested_value,
        expected_effect=expected_effect,
        priority=priority,
    )


def analyze(result: ExperimentResult) -> list[Finding]:
    """Derive findings from measured metrics; no LLM judgment involved."""
    metrics = result.metrics
    findings: list[Finding] = []
    config = result.config

    recall = metrics.get("answerable_recall_at_k", metrics.get("recall_at_k", 0.0))
    mrr = metrics.get("mrr", 0.0)
    low_recall_cases = [item.case_id for item in result.cases if item.recall_at_k < 0.5]

    if recall < 0.85:
        findings.append(
            Finding(
                code="low_recall",
                severity="high" if recall < 0.7 else "medium",
                title="Relevant evidence is missing from the candidate set",
                detail=(
                    f"Answerable Recall@{config.top_k} is {recall:.3f}, below the 0.85 target. "
                    "Increasing candidate depth or fusing retrieval channels usually helps."
                ),
                metric_values={"answerable_recall_at_k": recall, "mrr": mrr},
                case_ids=low_recall_cases[:10],
                recommended_actions=[
                    _action(
                        "increase_top_k",
                        "Raise retrieval depth so more relevant chunks reach the reranker.",
                        "top_k",
                        str(min(100, max(config.top_k * 2, config.top_k + 5))),
                        "increases recall; may increase latency and reduce precision",
                        1,
                    ),
                    _action(
                        "use_hybrid",
                        "Combine lexical and semantic channels instead of one strategy.",
                        "retrieval_mode",
                        "hybrid",
                        "increases recall on exact terms and paraphrases",
                        2,
                    ),
                ],
            )
        )
    elif mrr < 0.7:
        findings.append(
            Finding(
                code="poor_ranking",
                severity="medium",
                title="Relevant evidence is retrieved but ranked too low",
                detail=(
                    f"Recall is {recall:.3f} but MRR is only {mrr:.3f}. "
                    "Focus on reranking rather than candidate generation."
                ),
                metric_values={"answerable_recall_at_k": recall, "mrr": mrr},
                case_ids=[item.case_id for item in result.cases if item.mrr == 0.0][:10],
                recommended_actions=[
                    _action(
                        "enable_reranker",
                        "Enable the dedicated lexical reranker.",
                        "reranker",
                        "lexical",
                        "improves MRR and nDCG without changing the candidate pool",
                        1,
                    )
                ],
            )
        )

    faithfulness = metrics.get("faithfulness", 0.0)
    if faithfulness < 0.8:
        findings.append(
            Finding(
                code="low_faithfulness",
                severity="high" if faithfulness < 0.6 else "medium",
                title="Answers contain claims weakly supported by cited evidence",
                detail=(
                    f"Faithfulness is {faithfulness:.3f}. Check context construction and "
                    "the requirement that every sentence carries a valid citation."
                ),
                metric_values={"faithfulness": faithfulness},
                case_ids=[item.case_id for item in result.cases if item.faithfulness < 0.6][:10],
                recommended_actions=[
                    _action(
                        "enable_reranker",
                        "Feed the generator fewer, better-ranked chunks.",
                        "reranker",
                        "lexical",
                        "reduces unsupported claims caused by irrelevant context",
                        2,
                    ),
                    _action(
                        "lower_min_rerank",
                        "Lower the reranker threshold only if relevant chunks are filtered out.",
                        "min_rerank_score",
                        "0.0",
                        "increases context coverage; verify faithfulness after applying",
                        3,
                    ),
                ],
            )
        )

    wrong_abstention = [
        item.case_id
        for item in result.cases
        if not item.abstention_correct
    ]
    abstention_accuracy = metrics.get("abstention_accuracy", 0.0)
    if wrong_abstention:
        findings.append(
            Finding(
                code="abstention_mismatch",
                severity="high",
                title="Abstention behaviour does not match answerability labels",
                detail=(
                    f"{len(wrong_abstention)} cases abstained incorrectly; "
                    f"abstention accuracy is {abstention_accuracy:.3f}."
                ),
                metric_values={"abstention_accuracy": abstention_accuracy},
                case_ids=wrong_abstention[:10],
                recommended_actions=[
                    _action(
                        "lower_confidence_threshold",
                        "Lower the generation confidence threshold if answerable cases abstain.",
                        "min_confidence",
                        "0.15",
                        "increases answer coverage; re-check unanswerable cases",
                        1,
                    ),
                    _action(
                        "review_labels",
                        "Review dataset answerability labels before tuning thresholds.",
                        "dataset",
                        "verify expected results",
                        "avoids tuning to mislabelled cases",
                        1,
                    ),
                ],
            )
        )

    citation = metrics.get("citation_correctness", 0.0)
    if citation < 0.9:
        findings.append(
            Finding(
                code="citation_mismatch",
                severity="medium",
                title="Citations point to chunks not labelled as relevant",
                detail=(
                    f"Citation correctness is {citation:.3f}. This often reflects overlapping "
                    "chunks or coarse relevance labels rather than a generation failure."
                ),
                metric_values={"citation_correctness": citation},
                case_ids=[
                    item.case_id
                    for item in result.cases
                    if item.citation_correctness < 0.6
                ][:10],
                recommended_actions=[
                    _action(
                        "tighten_labels",
                        "Refine expected chunk IDs in the dataset for the affected cases.",
                        "dataset.relevant_chunk_ids",
                        "explicit chunk ids",
                        "removes ambiguity from keyword-based relevance resolution",
                        2,
                    )
                ],
            )
        )

    p95 = metrics.get("latency_p95_ms", 0.0)
    if p95 > 500:
        findings.append(
            Finding(
                code="high_latency",
                severity="medium",
                title="End-to-end latency exceeds 500 ms p95",
                detail=f"Latency p95 is {p95:.1f} ms.",
                metric_values={"latency_p95_ms": p95},
                case_ids=[],
                recommended_actions=[
                    _action(
                        "reduce_top_k",
                        "Reduce retrieval depth.",
                        "top_k",
                        str(max(3, config.top_k // 2)),
                        "lowers latency; monitor recall impact",
                        2,
                    ),
                    _action(
                        "faster_provider",
                        "Use a local or cached embedding/generation provider.",
                        "llm_provider",
                        "extractive",
                        "removes network latency and cost",
                        3,
                    ),
                ],
            )
        )

    cost = metrics.get("cost_per_query_usd", 0.0)
    if cost > 0.01:
        findings.append(
            Finding(
                code="high_cost",
                severity="low",
                title="Cost per query is above 0.01 USD",
                detail=f"Cost per query is {cost:.4f} USD.",
                metric_values={"cost_per_query_usd": cost},
                case_ids=[],
                recommended_actions=[
                    _action(
                        "reduce_context",
                        "Reduce context size sent to the generation provider.",
                        "max_context_chars",
                        "3000",
                        "lowers token cost; monitor answer relevance",
                        3,
                    )
                ],
            )
        )

    by_intent: dict[str, list[float]] = defaultdict(list)
    for item in result.cases:
        if item.intent and item.answerable:
            by_intent[item.intent].append(item.recall_at_k)
    for intent, values in by_intent.items():
        average = sum(values) / len(values)
        if average < recall - 0.15 and len(values) >= 2:
            findings.append(
                Finding(
                    code="weak_intent",
                    severity="medium",
                    title=f"Weak retrieval for intent '{intent}'",
                    detail=f"Recall for this intent is {average:.3f} versus {recall:.3f} overall.",
                    metric_values={"intent_recall": average, "overall_recall": recall},
                    case_ids=[item.case_id for item in result.cases if item.intent == intent][:10],
                    recommended_actions=[
                        _action(
                            "add_examples",
                            "Add dataset examples for this intent to guide tuning.",
                            "dataset",
                            f"more {intent} cases",
                            "makes the weakness measurable and tracks fixes",
                            2,
                        )
                    ],
                )
            )

    if result.errors:
        findings.append(
            Finding(
                code="execution_errors",
                severity="critical",
                title="Some cases failed during execution",
                detail=f"{len(result.errors)} case(s) raised errors.",
                metric_values={"error_count": float(len(result.errors))},
                case_ids=[error.split(":")[0] for error in result.errors][:10],
                recommended_actions=[
                    _action(
                        "inspect_trace",
                        "Inspect the trace artifact for the failing cases.",
                        "artifacts.trace",
                        "trace.jsonl",
                        "identifies the adapter or network fault",
                        1,
                    )
                ],
            )
        )
    return findings
