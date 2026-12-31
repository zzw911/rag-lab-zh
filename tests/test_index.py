"""向量索引与 Embedding 持久化测试：保存/加载后检索结果完全一致。"""

from __future__ import annotations

import numpy as np
import pytest

from src.embedding import TfidfEmbedder
from src.index import VectorIndex
from tests.conftest import make_chunk

TEXTS = [
    "BM25 使用词频与逆文档频率计算相关性。",
    "向量检索使用余弦相似度衡量语义相似度。",
    "LoRA 使用低秩分解减少可训练参数。",
    "注意力机制通过查询、键、值计算相关性。",
]
CHUNKS = [make_chunk("c{}".format(index), text, doc_id="d{}".format(index)) for index, text in enumerate(TEXTS)]


def _embedder() -> TfidfEmbedder:
    return TfidfEmbedder(use_lsa=True, lsa_dim=3).fit(TEXTS)


def test_embedding_shape_and_normalization():
    embedder = _embedder()
    vectors = embedder.encode(TEXTS)
    assert vectors.shape == (4, 3)
    assert embedder.dim == 3
    norms = np.linalg.norm(vectors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    query = embedder.encode_query("BM25 词频")
    assert query.shape == (3,)
    assert np.linalg.norm(query) == pytest.approx(1.0, abs=1e-5)


def test_vector_index_ranking():
    embedder = _embedder()
    index = VectorIndex(CHUNKS, embedder.encode(TEXTS))
    hits = index.search(embedder.encode_query("低秩分解 微调参数"), k=2)
    assert hits[0].chunk.chunk_id == "c2"
    assert hits[0].score > hits[1].score


def test_vector_index_save_load_identical(tmp_path):
    embedder = _embedder()
    index = VectorIndex(CHUNKS, embedder.encode(TEXTS))
    prefix = tmp_path / "vector_index"
    index.save(prefix)
    loaded = VectorIndex.load(prefix)

    assert [chunk.chunk_id for chunk in loaded.chunks] == [chunk.chunk_id for chunk in CHUNKS]
    assert [chunk.text for chunk in loaded.chunks] == [chunk.text for chunk in CHUNKS]
    assert loaded.dim == index.dim

    query = embedder.encode_query("余弦相似度 语义匹配")
    original = index.search(query, k=3)
    restored = loaded.search(query, k=3)
    assert [hit.chunk.chunk_id for hit in original] == [hit.chunk.chunk_id for hit in restored]
    assert np.allclose([hit.score for hit in original], [hit.score for hit in restored], atol=1e-6)


def test_embedding_save_load_identical(tmp_path):
    embedder = _embedder()
    prefix = tmp_path / "embedder"
    embedder.save(prefix)
    loaded = TfidfEmbedder.load(prefix)

    assert loaded.vocab == embedder.vocab
    assert loaded.dim == embedder.dim
    assert np.allclose(embedder.encode(TEXTS), loaded.encode(TEXTS), atol=1e-6)
    assert np.allclose(embedder.encode_query("BM25"), loaded.encode_query("BM25"), atol=1e-6)


def test_zero_query_returns_no_results():
    embedder = _embedder()
    index = VectorIndex(CHUNKS, embedder.encode(TEXTS))
    assert index.search(np.zeros(3, dtype=np.float32), k=2) == []


def test_dimension_mismatch_raises():
    embedder = _embedder()
    index = VectorIndex(CHUNKS, embedder.encode(TEXTS))
    with pytest.raises(ValueError):
        index.search(np.ones(5, dtype=np.float32), k=2)
    with pytest.raises(ValueError):
        VectorIndex(CHUNKS, np.ones((3, 3), dtype=np.float32))


def test_load_missing_files_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        VectorIndex.load(tmp_path / "not_exists")
    with pytest.raises(FileNotFoundError):
        TfidfEmbedder.load(tmp_path / "not_exists")
