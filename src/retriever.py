"""检索器：BM25（中文字符 bigram）、稠密向量检索、RRF 混合检索。

- BM25 完全用标准库 + numpy 自实现，k1=1.5, b=0.75，IDF 采用
  log(1 + (N - df + 0.5) / (df + 0.5))；
- 混合检索用 RRF（Reciprocal Rank Fusion）融合两路排名，
  score(d) = sum_i w_i / (rrf_k + rank_i(d))，默认 rrf_k=60；
- 所有检索器共享同一份切块顺序，返回结果带 chunk 下标与各路排名，便于重排与消融分析。
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .chunker import Chunk
from .embedding import TfidfEmbedder, tokenize, tokenize_query
from .index import VectorIndex

DEFAULT_RRF_K = 60.0
DEFAULT_CANDIDATE_K = 20


@dataclass
class RetrievalResult:
    """一条检索结果（chunk + 分数 + 来源排名）。"""

    chunk: Chunk
    idx: int
    score: float
    retriever: str = ""
    ranks: Dict[str, int] = field(default_factory=dict)
    rerank_score: float = 0.0

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def section(self) -> str:
        return self.chunk.section

    def to_dict(self) -> Dict:
        return {
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "start": self.chunk.start,
            "end": self.chunk.end,
            "score": round(float(self.score), 6),
            "rerank_score": round(float(self.rerank_score), 6),
            "retriever": self.retriever,
            "ranks": dict(self.ranks),
            "text": self.chunk.text,
        }


def fuse_rrf(
    rankings: Sequence[Sequence[int]],
    weights: Optional[Sequence[float]] = None,
    k: float = DEFAULT_RRF_K,
) -> List[Tuple[int, float]]:
    """倒数排名融合。

    参数 rankings 是若干路检索结果的下标序列（按相关性从高到低），
    返回 [(idx, fused_score)]，按分数降序；同分时按首次出现顺序稳定排序。
    """
    if not rankings:
        return []
    if weights is None:
        weights = [1.0] * len(rankings)
    if len(weights) != len(rankings):
        raise ValueError("weights 数量必须与 rankings 一致")
    scores: Dict[int, float] = {}
    first_seen: Dict[int, int] = {}
    order_counter = 0
    for ranking, weight in zip(rankings, weights):
        weight = float(weight)
        if weight <= 0:
            continue
        for rank, index in enumerate(ranking, start=1):
            index = int(index)
            scores[index] = scores.get(index, 0.0) + weight / (float(k) + rank)
            if index not in first_seen:
                first_seen[index] = order_counter
                order_counter += 1
    return sorted(scores.items(), key=lambda item: (-item[1], first_seen[item[0]]))


class BM25Index:
    """BM25 倒排打分（实现简单，适合小语料；不建复杂倒排表）。"""

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("BM25 需要至少一个 chunk")
        self.chunks: List[Chunk] = list(chunks)
        self.k1 = k1
        self.b = b
        self.doc_tokens: List[Counter] = []
        self.doc_len: List[int] = []
        document_freq: Counter = Counter()
        for chunk in self.chunks:
            tokens = tokenize(chunk.search_text)
            counts = Counter(tokens)
            self.doc_tokens.append(counts)
            self.doc_len.append(len(tokens))
            document_freq.update(counts.keys())
        self.num_docs = len(self.chunks)
        self.avgdl = (sum(self.doc_len) / self.num_docs) if self.num_docs else 0.0
        self.idf: Dict[str, float] = {
            token: math.log(1.0 + (self.num_docs - freq + 0.5) / (freq + 0.5))
            for token, freq in document_freq.items()
        }

    def _score(self, query_tokens: Sequence[str], doc_index: int) -> float:
        counts = self.doc_tokens[doc_index]
        doc_len = self.doc_len[doc_index] or 1
        score = 0.0
        for token in query_tokens:
            tf = counts.get(token, 0)
            if tf == 0:
                continue
            idf = self.idf.get(token, 0.0)
            denominator = tf + self.k1 * (1.0 - self.b + self.b * doc_len / max(self.avgdl, 1e-9))
            score += idf * tf * (self.k1 + 1.0) / denominator
        return score

    def search(self, query: str, k: int = DEFAULT_CANDIDATE_K) -> List[Tuple[int, float]]:
        """返回 [(chunk_idx, bm25_score)]，分数降序，过滤 0 分。"""
        query_tokens = tokenize_query(query)
        if not query_tokens:
            return []
        scores = [(index, self._score(query_tokens, index)) for index in range(self.num_docs)]
        scores = [item for item in scores if item[1] > 0]
        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[: max(1, int(k))]


class BM25Retriever:
    """BM25 检索器封装。"""

    name = "bm25"

    def __init__(self, chunks: Sequence[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.index = BM25Index(chunks, k1=k1, b=b)
        self.chunks: List[Chunk] = self.index.chunks

    def search(self, query: str, k: int = DEFAULT_CANDIDATE_K) -> List[RetrievalResult]:
        hits = self.index.search(query, k=k)
        results = []
        for rank, (index, score) in enumerate(hits, start=1):
            results.append(
                RetrievalResult(
                    chunk=self.chunks[index],
                    idx=index,
                    score=float(score),
                    retriever=self.name,
                    ranks={self.name: rank},
                )
            )
        return results


class VectorRetriever:
    """稠密向量检索器封装。"""

    name = "vector"

    def __init__(self, embedder: TfidfEmbedder, index: VectorIndex) -> None:
        self.embedder = embedder
        self.index = index
        self.chunks: List[Chunk] = index.chunks
        self._position = {id(chunk): position for position, chunk in enumerate(self.chunks)}

    def search(self, query: str, k: int = DEFAULT_CANDIDATE_K) -> List[RetrievalResult]:
        query_vector = self.embedder.encode_query(query)
        results = []
        if not np.any(query_vector):
            return results
        hits = self.index.search(query_vector, k=k)
        for rank, hit in enumerate(hits, start=1):
            position = self._position[id(hit.chunk)]
            results.append(
                RetrievalResult(
                    chunk=hit.chunk,
                    idx=position,
                    score=float(hit.score),
                    retriever=self.name,
                    ranks={self.name: rank},
                )
            )
        return results


class HybridRetriever:
    """BM25 + 向量检索的 RRF 混合检索。

    weights = (bm25_weight, vector_weight)，默认 (1.0, 1.0)；
    candidate_k 控制每路召回数量，返回 top-k 融合结果。
    """

    name = "hybrid"

    def __init__(
        self,
        bm25: BM25Retriever,
        vector: VectorRetriever,
        weights: Tuple[float, float] = (1.0, 1.0),
        rrf_k: float = DEFAULT_RRF_K,
        candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> None:
        self.bm25 = bm25
        self.vector = vector
        self.weights = weights
        self.rrf_k = rrf_k
        self.candidate_k = candidate_k
        self.chunks: List[Chunk] = bm25.chunks
        if len(self.chunks) != len(vector.chunks):
            raise ValueError("BM25 与向量检索的 chunk 数量不一致")
        for left, right in zip(self.chunks, vector.chunks):
            if left.chunk_id != right.chunk_id:
                raise ValueError("BM25 与向量检索的 chunk 顺序不一致")

    def search(self, query: str, k: int = 10) -> List[RetrievalResult]:
        bm25_hits = self.bm25.search(query, k=self.candidate_k)
        vector_hits = self.vector.search(query, k=self.candidate_k)
        rankings = [[hit.idx for hit in bm25_hits], [hit.idx for hit in vector_hits]]
        fused = fuse_rrf(rankings, weights=self.weights, k=self.rrf_k)

        bm25_rank = {hit.idx: rank for rank, hit in enumerate(bm25_hits, start=1)}
        vector_rank = {hit.idx: rank for rank, hit in enumerate(vector_hits, start=1)}
        results: List[RetrievalResult] = []
        for index, score in fused[: max(1, int(k))]:
            ranks: Dict[str, int] = {}
            if index in bm25_rank:
                ranks["bm25"] = bm25_rank[index]
            if index in vector_rank:
                ranks["vector"] = vector_rank[index]
            results.append(
                RetrievalResult(
                    chunk=self.chunks[index],
                    idx=index,
                    score=float(score),
                    retriever=self.name,
                    ranks=ranks,
                )
            )
        return results
