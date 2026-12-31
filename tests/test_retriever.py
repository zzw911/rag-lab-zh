"""检索层测试：BM25 排序 sanity 与 RRF 融合正确性（手算校验）。"""

from __future__ import annotations

import pytest

from src.embedding import TfidfEmbedder
from src.index import VectorIndex
from src.retriever import (
    BM25Retriever,
    HybridRetriever,
    VectorRetriever,
    fuse_rrf,
)
from tests.conftest import make_chunk

CHUNKS = [
    make_chunk("c0", "注意力机制通过查询、键、值计算相关性，是 Transformer 的核心。", doc_id="doc_attn"),
    make_chunk("c1", "BM25 使用词频与逆文档频率计算文本相关性，适合关键词检索。", doc_id="doc_bm25"),
    make_chunk("c2", "向量检索使用余弦相似度衡量语义相似度，适合语义匹配。", doc_id="doc_vec"),
    make_chunk("c3", "LoRA 使用低秩分解减少可训练参数，降低微调成本。", doc_id="doc_lora"),
]


def test_bm25_keyword_chunk_ranks_first():
    retriever = BM25Retriever(CHUNKS)
    results = retriever.search("BM25 词频 逆文档频率", k=4)
    assert results
    assert results[0].chunk.chunk_id == "c1"
    assert results[0].score > 0
    assert results[0].ranks == {"bm25": 1}
    # 其余块不含 BM25 关键词，应排在后面或得分为 0 被过滤
    assert all(result.chunk.chunk_id != "c1" for result in results[1:])


def test_bm25_returns_empty_for_oov_query():
    retriever = BM25Retriever(CHUNKS)
    assert retriever.search("红烧肉 菜谱", k=3) == []


def test_vector_retriever_ranks_semantically_close_chunk():
    texts = [chunk.search_text for chunk in CHUNKS]
    embedder = TfidfEmbedder(use_lsa=False).fit(texts)
    index = VectorIndex(CHUNKS, embedder.encode(texts))
    retriever = VectorRetriever(embedder, index)
    results = retriever.search("余弦相似度 语义匹配", k=2)
    assert results[0].chunk.chunk_id == "c2"
    assert results[0].ranks == {"vector": 1}


def test_hybrid_retriever_fuses_two_sources():
    texts = [chunk.search_text for chunk in CHUNKS]
    embedder = TfidfEmbedder(use_lsa=False).fit(texts)
    vector = VectorRetriever(embedder, VectorIndex(CHUNKS, embedder.encode(texts)))
    hybrid = HybridRetriever(BM25Retriever(CHUNKS), vector, candidate_k=10)
    results = hybrid.search("BM25 词频", k=3)
    assert results
    assert results[0].chunk.chunk_id == "c1"
    assert "bm25" in results[0].ranks
    assert results[0].score > 0


def test_rrf_hand_computed_two_lists():
    fused = fuse_rrf([[0, 1], [1, 2]], weights=[1.0, 1.0], k=60)
    scores = dict(fused)
    assert [index for index, _ in fused] == [1, 0, 2]
    assert scores[1] == pytest.approx(1.0 / 62 + 1.0 / 61)
    assert scores[0] == pytest.approx(1.0 / 61)
    assert scores[2] == pytest.approx(1.0 / 62)


def test_rrf_weights_respected():
    only_first = fuse_rrf([[0, 1], [2, 0]], weights=[1.0, 0.0], k=10)
    assert [index for index, _ in only_first] == [0, 1]
    only_second = fuse_rrf([[0, 1], [2, 0]], weights=[0.0, 1.0], k=10)
    assert [index for index, _ in only_second] == [2, 0]


def test_rrf_empty_and_single_list():
    assert fuse_rrf([]) == []
    fused = fuse_rrf([[5, 3]], k=60)
    assert [index for index, _ in fused] == [5, 3]
    # k 越小，排名差异被放大
    small_k = dict(fuse_rrf([[0, 1]], k=1))
    large_k = dict(fuse_rrf([[0, 1]], k=100))
    assert small_k[0] - small_k[1] > large_k[0] - large_k[1]


def test_rrf_invalid_weights():
    with pytest.raises(ValueError):
        fuse_rrf([[0, 1], [1, 2]], weights=[1.0])
