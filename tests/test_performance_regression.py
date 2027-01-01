from __future__ import annotations

from pathlib import Path

import pytest

from rageval.domain import Chunk, Document, QueryFilters, SearchHit
from rageval.evaluation.datasets import GoldenCase, GoldenDataset, GoldSpan, RequiredFact
from rageval.evaluation.relevance import span_overlap
from rageval.evaluation.text import fold, normalize_text
from rageval.indexing.embeddings import HashingEmbeddingProvider
from rageval.indexing.lexical import LexicalIndex
from rageval.indexing.vector import VectorIndex
from rageval.platform.models import ExperimentConfig, SystemSpec
from rageval.platform.scoring import build_scorecard, load_rubric
from rageval.platform.service import IvalPlatform
from rageval.platform.stats import bootstrap_ci, paired_bootstrap_test
from rageval.reranking.providers import LexicalReranker


def test_hashing_embedding_exact_baseline() -> None:
    emb = HashingEmbeddingProvider(dimension=64)
    vecs = emb.embed(
        [
            "La póliza cubre daños por agua hasta 1.000 € durante 30 días.",
            "Coverage includes fire and theft up to $2,500 USD.",
        ]
    )
    assert vecs[0][:8] == pytest.approx(
        [
            0.165564117513,
            0.0,
            0.0,
            0.165564117513,
            0.205212456167,
            0.0977848349,
            -0.0977848349,
            0.0,
        ],
        abs=1e-11,
    )
    assert vecs[1][:8] == pytest.approx(
        [
            0.185936488181,
            0.185936488181,
            0.109817085198,
            0.185936488181,
            0.0,
            0.109817085198,
            -0.109817085198,
            0.109817085198,
        ],
        abs=1e-11,
    )


def test_text_normalization_and_span_overlap_baseline() -> None:
    assert (
        normalize_text("La póliza cubre daños por agua hasta 1.000 € durante 30 días.")
        == "la poliza cubre danos por agua hasta 1000 eur durante 30 day"
    )
    assert (
        normalize_text("Coverage includes fire and theft up to $2,500 USD en 12 horas.")
        == "coverage includes fire and theft up to usd 2500 usd en 12 hour"
    )
    assert fold("Póliza €1.000 / $50") == "poliza  eur 1.000 /  usd 50"
    assert (
        span_overlap(
            "daños por agua hasta 1000 EUR",
            "La póliza cubre daños por agua hasta 1000 EUR por siniestro.",
        )
        == 1.0
    )
    assert span_overlap(
        "cubre daños por agua incendio y robo",
        "cubre daños por agua y granizo",
    ) == pytest.approx(0.7, abs=1e-12)


def test_lexical_vector_and_reranker_exact_baseline() -> None:
    docs = {
        "d1": Document(
            id="d1",
            source_uri="file:///d1.md",
            title="Doc 1",
            content="Cobertura agua",
            content_hash="h1",
            metadata={"category": "agua"},
        ),
        "d2": Document(
            id="d2",
            source_uri="file:///d2.md",
            title="Doc 2",
            content="Cobertura robo",
            content_hash="h2",
            metadata={"category": "robo"},
        ),
    }
    chunks = [
        Chunk(
            id="c1",
            document_id="d1",
            text="La póliza cubre daños por agua hasta 1000 EUR.",
            ordinal=0,
            start_char=0,
            end_char=45,
            section_path=("Cobertura",),
        ),
        Chunk(
            id="c2",
            document_id="d1",
            text="Franquicia de 100 EUR en daños por agua.",
            ordinal=1,
            start_char=46,
            end_char=86,
            section_path=("Franquicia",),
        ),
        Chunk(
            id="c3",
            document_id="d2",
            text="La póliza cubre robo hasta 2000 EUR.",
            ordinal=0,
            start_char=0,
            end_char=36,
            section_path=("Robo",),
        ),
    ]

    lex = LexicalIndex()
    lex.rebuild(chunks, docs)
    lex_unfiltered = lex.search("daños por agua", top_k=5)
    assert [cid for cid, _ in lex_unfiltered] == ["c2", "c1"]
    assert [s for _, s in lex_unfiltered] == pytest.approx(
        [4.410010887737, 4.200010369274], abs=1e-11
    )
    lex_filtered = lex.search(
        "póliza cubre", top_k=5, filters=QueryFilters(metadata={"category": "robo"})
    )
    assert [cid for cid, _ in lex_filtered] == ["c3"]
    assert lex_filtered[0][1] == pytest.approx(3.094744482623, abs=1e-11)

    emb = HashingEmbeddingProvider(dimension=64)
    v_idx = VectorIndex(dimension=64)
    v_vecs = emb.embed([c.text for c in chunks])
    v_idx.rebuild(
        {c.id: v for c, v in zip(chunks, v_vecs, strict=True)},
        {c.id: c for c in chunks},
        docs,
    )
    q_vec = emb.embed(["daños por agua"])[0]
    vec_unfiltered = v_idx.search(q_vec, top_k=5)
    assert [cid for cid, _ in vec_unfiltered] == ["c2", "c1", "c3"]
    assert [s for _, s in vec_unfiltered] == pytest.approx(
        [0.652097408802, 0.222265323657, -0.113228712138], abs=1e-11
    )
    vec_filtered = v_idx.search(q_vec, top_k=5, filters=QueryFilters(document_ids=("d2",)))
    assert [cid for cid, _ in vec_filtered] == ["c3"]
    assert vec_filtered[0][1] == pytest.approx(-0.113228712138, abs=1e-11)

    rr = LexicalReranker()
    hits = [SearchHit(chunk=c, score=1.0 / (i + 1)) for i, c in enumerate(chunks)]
    reranked = rr.rerank("daños por agua", hits, top_n=3)
    assert [ev.hit.chunk.id for ev in reranked] == ["c1", "c2", "c3"]
    assert [ev.rerank_score for ev in reranked] == pytest.approx(
        [0.85, 0.8, 0.033333333333], abs=1e-11
    )


def test_full_experiment_scorecard_and_compare_quality_baseline(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    cases = []
    for i in range(12):
        amount = 1000 + i * 100
        text = (
            f"# Política {i}\n\n"
            f"La póliza {i} del ramo_{i} cubre daños por agua hasta {amount} EUR por siniestro "
            f"con franquicia de {50 + i * 10} EUR y plazo de {10 + i} días.\n\n"
            "## Exclusiones\n\nExclusiones generales: desgaste ordinario y negligencia grave.\n"
        )
        (corpus / f"doc_{i:02d}.md").write_text(text, encoding="utf-8")
        cases.append(
            GoldenCase(
                id=f"q{i:02d}",
                query=f"¿Cuánto cubre la póliza {i} del ramo_{i} por daños por agua?",
                gold_spans=(
                    GoldSpan(
                        document_id=f"doc_{i:02d}.md",
                        start=0,
                        end=10,
                        text=(
                            f"La póliza {i} del ramo_{i} cubre daños por agua "
                            f"hasta {amount} EUR por siniestro"
                        ),
                    ),
                ),
                reference_answer=f"Cubre hasta {amount} EUR por siniestro.",
                required_facts=(RequiredFact(text=f"{amount} EUR", kind="amount"),),
                relevant_keywords=(f"póliza {i}", f"{amount}"),
                expected_facts=(f"{amount} EUR",),
                intent="coverage",
            )
        )
    ds_path = tmp_path / "ds.jsonl"
    GoldenDataset(version="v2", cases=cases).save_jsonl(ds_path)

    platform = IvalPlatform(tmp_path / "ival")
    platform.register_system(
        SystemSpec(
            id="local-ref",
            name="Local",
            kind="local",
            config={"source_dir": str(corpus), "storage_backend": "memory"},
        )
    )
    platform.register_dataset(ds_path, dataset_id="ds", corpus=corpus)

    res_h, _ = platform.run_experiment(
        ExperimentConfig(
            system_id="local-ref",
            dataset_id="ds",
            top_k=5,
            retrieval_mode="hybrid",
            git_sha="perf-baseline-v1",
        )
    )
    res_l, _ = platform.run_experiment(
        ExperimentConfig(
            system_id="local-ref",
            dataset_id="ds",
            top_k=5,
            retrieval_mode="lexical",
            git_sha="perf-baseline-v1",
        )
    )
    res_h_repeat, _ = platform.run_experiment(
        ExperimentConfig(
            system_id="local-ref",
            dataset_id="ds",
            top_k=5,
            retrieval_mode="hybrid",
            git_sha="perf-baseline-v1",
        )
    )

    assert len(res_h.experiment_id) == 16
    assert res_h.experiment_id == res_h_repeat.experiment_id
    assert res_h.experiment_id != res_l.experiment_id
    assert res_h.metrics["recall_at_k"] == 1.0
    assert res_h.metrics["pre_rerank_recall_at_k"] == 1.0
    assert res_h.metrics["answerable_recall_at_k"] == 1.0
    assert res_h.metrics["ndcg_at_k"] >= 0.90
    assert res_h.metrics["mrr"] >= 0.90
    assert res_h.metrics["faithfulness"] >= 0.25
    assert res_h.metrics["forbidden_claims_rate"] == 0.0
    assert res_h.metrics["required_fact_cases"] == 12.0
    assert len(res_h.cases[0].retrieved_ids) == 5
    assert set(res_h.cases[0].relevant_ids) <= set(res_h.cases[0].retrieved_ids)

    expected_lexical = {
        "answerable_ndcg_at_k": 1.0,
        "answerable_recall_at_k": 1.0,
        "mrr": 1.0,
        "ndcg_at_k": 1.0,
        "precision_at_k": 0.4,
        "recall_at_k": 1.0,
        "rerank_ndcg_gain": 0.0,
    }
    for key, expected in expected_lexical.items():
        assert res_l.metrics[key] == pytest.approx(expected, abs=1e-5), key

    card = build_scorecard(res_h, load_rubric())
    assert 0.0 < card["score"] < 100.0
    assert card["passed"] is False

    cmp = platform.compare(res_l.experiment_id, res_h.experiment_id)
    assert cmp.case_outcomes["losses"] == 0
    assert cmp.deltas["faithfulness"] >= 0.0

    ci1 = bootstrap_ci([1.0, 0.8, 0.9, 1.0, 0.7], seed=7)
    ci2 = bootstrap_ci([1.0, 0.8, 0.9, 1.0, 0.7], seed=7)
    assert ci1 == ci2
    assert ci1["low"] <= ci1["mean"] <= ci1["high"]
    pb_small = paired_bootstrap_test([0.1, 0.2, 0.1, 0.2, 0.1], [0.8, 0.9, 0.8, 0.9, 0.8], seed=7)
    assert pb_small["delta"] == pytest.approx(0.7, abs=1e-6)
    assert pb_small["p_value"] == pytest.approx(0.0625, abs=1e-6)
    assert pb_small["significant"] is False

    pb_six = paired_bootstrap_test(
        [0.1, 0.2, 0.1, 0.2, 0.1, 0.2], [0.8, 0.9, 0.8, 0.9, 0.8, 0.9], seed=7
    )
    assert pb_six["delta"] == pytest.approx(0.7, abs=1e-6)
    assert pb_six["p_value"] == pytest.approx(0.03125, abs=1e-6)
    assert pb_six["significant"] is True
