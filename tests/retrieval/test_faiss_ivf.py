"""Deterministic CPU coverage of the immutable FAISS IVF-PQ store."""

import asyncio

import faiss
import numpy as np
import pytest

from rag_stack_evaluator.static_rag_evaluator.vectordb.faiss_ivf import FaissIVF


@pytest.fixture
def store_factory(tmp_path):
    def create(metric="l2"):
        return FaissIVF(
            embedding_model="mock", similarity_metric=metric,
            collection_name="test", path=str(tmp_path / metric),
            embedding_dim=64, index_type="pq", nlist=4, M=8,
            nbits=4, nprobe=4, faiss_indexing_thread=1,
        )
    return create


@pytest.fixture
def embeddings():
    # PQ requires at least 16 * 39 vectors; keep training local and bounded.
    return np.random.default_rng(7).standard_normal((640, 64)).astype(np.float32)


def test_index_roundtrip_and_immutable_store(store_factory, embeddings):
    store = store_factory()
    identifiers = [f"doc-{i}" for i in range(len(embeddings))]
    store.add_embedding(identifiers, embeddings.tolist())
    assert store.index.ntotal == len(identifiers)

    store.add_embedding(identifiers[:10], embeddings[:10].tolist())
    assert store.index.ntotal == len(identifiers)
    _, neighbors = store.index.search(embeddings[:1], 5)
    assert neighbors[0][0] == 0
    assert asyncio.run(store.is_exist(["doc-0", "missing", "doc-5"])) == [True, False, True]
    fetched = asyncio.run(store.fetch(["doc-0", "doc-1", "missing"]))
    assert len(fetched[0]) == len(fetched[1]) == 64
    assert fetched[2] == []
    with pytest.raises(NotImplementedError):
        asyncio.run(store.delete(["doc-0"]))

    restored = store_factory()
    assert restored.index.ntotal == len(identifiers)
    assert asyncio.run(restored.is_exist(["doc-0", "doc-639", "missing"])) == [True, True, False]
    assert restored.index.fine_quantizer is not None
    assert asyncio.run(restored.fetch(["doc-0"])) == [fetched[0]]
    assert faiss.omp_get_max_threads() == 1


@pytest.mark.parametrize("metric", ["cosine", "ip"])
def test_similarity_metric_supports_index_and_search(store_factory, embeddings, metric):
    store = store_factory(metric)
    store.add_embedding([str(i) for i in range(len(embeddings))], embeddings.tolist())
    assert store.index.ntotal == len(embeddings)
    assert store.index.metric_type == faiss.METRIC_INNER_PRODUCT
    query = embeddings[:1].copy()
    if metric == "cosine":
        faiss.normalize_L2(query)
    scores, neighbors = store.index.search(query, 3)
    assert neighbors.shape == scores.shape == (1, 3)
    assert np.isfinite(scores).all()
    assert (neighbors >= 0).all()


@pytest.mark.parametrize(
    "index_type, nbits, factory, index_class",
    [
        ("pq", 4, "IVF2974,PQ64x4fs", faiss.IndexIVFPQFastScan),
        ("pq", 8, "IVF2974,PQ64x8", faiss.IndexIVFPQ),
        ("flat", 4, "IVF2974,Flat", faiss.IndexIVFFlat),
    ],
)
def test_ivf_factory_matches_calibrated_kernel(index_type, nbits, factory, index_class):
    store = FaissIVF(
        embedding_model="mock", embedding_dim=768, nlist=2974,
        M=64, index_type=index_type, nbits=nbits, nprobe=16,
    )
    assert store._factory_string() == factory
    store._build_index()
    assert isinstance(store.index, index_class)
    assert store.index.nprobe == 16
    assert store._on_disk_shape(store.index) == store._expected_shape()
    if index_type == "pq":
        assert store.index.by_residual == (nbits != 4)


@pytest.mark.parametrize("nbits", [0, 4.5, True, "04", " 4", "4fs"])
def test_ivf_rejects_ambiguous_widths(nbits):
    with pytest.raises(ValueError, match="nbits"):
        FaissIVF(embedding_model="mock", nbits=nbits)


@pytest.mark.parametrize("nbits", [4, "4"])
def test_ivf_pq4_rejects_residual_fastscan(nbits):
    with pytest.raises(ValueError, match="non-residual FastScan"):
        FaissIVF(embedding_model="mock", nbits=nbits, by_residual=True)


def test_fastscan_has_separate_cache_and_ingest_marker(tmp_path, monkeypatch, embeddings):
    from rag_stack_evaluator.static_rag_evaluator.static_rag_evaluator import (
        StaticRAGEvaluatorQualityOnly as evaluator,
    )

    monkeypatch.setenv("RAG_STACK_CACHE_DIR", str(tmp_path))
    cfg = dict(
        name="ivf", db_type="faiss_ivf", embedding_model="mock",
        embedding_dim=64, nlist=4, M=8, index_type="pq", nbits=4,
    )
    resolved, = evaluator._resolve_vectordb_paths([cfg], chunk_hash="corpus")
    assert resolved["path"].endswith("_fastscan")
    assert "path" not in cfg
    for index_type, width in (("pq", 8), ("flat", 4)):
        other, = evaluator._resolve_vectordb_paths(
            [dict(cfg, index_type=index_type, nbits=width)], chunk_hash="corpus",
        )
        assert not other["path"].endswith("_fastscan")
    store = FaissIVF(**resolved, faiss_indexing_thread=1)
    store.add_embedding([str(i) for i in range(len(embeddings))], embeddings)
    assert evaluator._cached_faiss_vectordb_ready(resolved, len(embeddings))
    restored = FaissIVF(**resolved, read_only=True)
    assert isinstance(restored.index, faiss.IndexIVFPQFastScan)
    assert not restored.index.by_residual
    assert restored.index.fine_quantizer is not None
    np.testing.assert_array_equal(restored.index.reconstruct(2), store.index.reconstruct(2))
