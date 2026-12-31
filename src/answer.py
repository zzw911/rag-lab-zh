"""RAG 主流程：检索 → 重排 → 拼上下文 → 生成 → 引用解析与回退校验。"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .chunker import Chunk, chunk_corpus
from .embedding import TfidfEmbedder
from .index import VectorIndex
from .llm import BaseLLM, MockLLM
from .prompt import build_messages, extract_citation_ids, is_refusal
from .rerank import HeuristicReranker
from .retriever import (
    BM25Retriever,
    HybridRetriever,
    RetrievalResult,
    VectorRetriever,
)
from .loader import Document, load_corpus


@dataclass
class Citation:
    """答案中 [n] 引用与具体 chunk 的映射。"""

    index: int
    chunk: Chunk

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def title(self) -> str:
        return self.chunk.title

    @property
    def section(self) -> str:
        return self.chunk.section

    def to_dict(self) -> Dict:
        return {
            "index": self.index,
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "section": self.chunk.section,
            "start": self.chunk.start,
            "end": self.chunk.end,
        }


@dataclass
class RAGAnswer:
    """一次 RAG 问答的完整结果。"""

    question: str
    answer: str
    citations: List[Citation]
    contexts: List[RetrievalResult]
    provider: str = "mock"
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    total_ms: float = 0.0
    citation_fallback: bool = False
    invalid_citations: List[int] = field(default_factory=list)

    @property
    def cited_docs(self) -> List[str]:
        return [citation.doc_id for citation in self.citations]

    def to_dict(self) -> Dict:
        return {
            "question": self.question,
            "answer": self.answer,
            "provider": self.provider,
            "citations": [citation.to_dict() for citation in self.citations],
            "contexts": [result.to_dict() for result in self.contexts],
            "timings": {
                "retrieval_ms": round(self.retrieval_ms, 3),
                "generation_ms": round(self.generation_ms, 3),
                "total_ms": round(self.total_ms, 3),
            },
            "citation_fallback": self.citation_fallback,
            "invalid_citations": list(self.invalid_citations),
        }


def validate_citations(
    text: str,
    contexts: Sequence[RetrievalResult],
) -> Tuple[str, List[Citation], List[int], bool]:
    """解析答案中的引用编号并校验。

    - 越界的编号从文本中删除，并记录到 invalid 列表；
    - 若答案不是拒答却没有任何有效引用，则回退补上最相关资料的引用（fallback=True）。

    返回 (清洗后的文本, 引用列表, 非法编号, 是否发生回退)。
    """
    citation_ids = extract_citation_ids(text)
    invalid = [index for index in citation_ids if index < 1 or index > len(contexts)]
    valid = [index for index in citation_ids if 1 <= index <= len(contexts)]

    cleaned = text or ""
    for index in invalid:
        cleaned = re.sub(r"\[{}\]".format(index), "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    citations = [Citation(index=index, chunk=contexts[index - 1].chunk) for index in valid]
    fallback = False
    if not citations and contexts and not is_refusal(cleaned):
        cleaned = cleaned + " 依据资料[1]。"
        citations = [Citation(index=1, chunk=contexts[0].chunk)]
        fallback = True
    return cleaned, citations, invalid, fallback


class RAGPipeline:
    """完整 RAG 流程封装，供 demo / CLI / web / 评测共用。"""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: TfidfEmbedder,
        vector_index: VectorIndex,
        bm25: BM25Retriever,
        vector: VectorRetriever,
        hybrid: HybridRetriever,
        reranker: Optional[HeuristicReranker],
        llm: Optional[BaseLLM] = None,
        top_k: int = 5,
        candidate_k: int = 20,
    ) -> None:
        self.chunks: List[Chunk] = list(chunks)
        self.embedder = embedder
        self.vector_index = vector_index
        self.bm25 = bm25
        self.vector = vector
        self.hybrid = hybrid
        self.reranker = reranker
        self.llm: BaseLLM = llm or MockLLM()
        self.top_k = top_k
        self.candidate_k = candidate_k

    # -------------------------------------------------------------- build
    @classmethod
    def build(
        cls,
        docs: Optional[Sequence[Document]] = None,
        corpus_dir: Optional[Path] = None,
        strategy: str = "heading_aware",
        use_lsa: bool = True,
        lsa_dim: int = 64,
        top_k: int = 5,
        candidate_k: int = 20,
        use_rerank: bool = True,
        llm: Optional[BaseLLM] = None,
        chunk_options: Optional[Dict] = None,
    ) -> "RAGPipeline":
        if docs is None:
            if corpus_dir is None:
                raise ValueError("build 需要 docs 或 corpus_dir 之一")
            docs = load_corpus(Path(corpus_dir))
        chunks = chunk_corpus(docs, strategy, **(chunk_options or {}))
        texts = [chunk.search_text for chunk in chunks]
        embedder = TfidfEmbedder(use_lsa=use_lsa, lsa_dim=lsa_dim).fit(texts)
        vectors = embedder.encode(texts)
        vector_index = VectorIndex(chunks, vectors)
        bm25 = BM25Retriever(chunks)
        vector = VectorRetriever(embedder, vector_index)
        hybrid = HybridRetriever(bm25, vector, candidate_k=candidate_k)
        reranker = HeuristicReranker() if use_rerank else None
        if llm is None:
            llm = MockLLM(chunks=chunks)
        return cls(
            chunks=chunks,
            embedder=embedder,
            vector_index=vector_index,
            bm25=bm25,
            vector=vector,
            hybrid=hybrid,
            reranker=reranker,
            llm=llm,
            top_k=top_k,
            candidate_k=candidate_k,
        )

    # ----------------------------------------------------------- retrieve
    def retrieve(self, question: str, top_k: Optional[int] = None, mode: str = "hybrid_rerank") -> List[RetrievalResult]:
        """按指定检索方式返回 top-k 结果。

        mode: bm25 | vector | hybrid | hybrid_rerank
        """
        top_k = int(top_k or self.top_k)
        if mode == "bm25":
            return self.bm25.search(question, k=top_k)
        if mode == "vector":
            return self.vector.search(question, k=top_k)
        if mode == "hybrid":
            return self.hybrid.search(question, k=top_k)
        if mode == "hybrid_rerank":
            candidates = self.hybrid.search(question, k=max(top_k * 4, self.candidate_k))
            if self.reranker is None:
                return candidates[:top_k]
            return self.reranker.rerank(question, candidates, top_k=top_k)
        raise ValueError("未知检索方式: {}，可选 bm25/vector/hybrid/hybrid_rerank".format(mode))

    # ------------------------------------------------------------- answer
    def answer(self, question: str, mode: str = "hybrid_rerank", top_k: Optional[int] = None) -> RAGAnswer:
        started = time.perf_counter()
        retrieval_started = time.perf_counter()
        contexts = self.retrieve(question, top_k=top_k, mode=mode)
        retrieval_ms = (time.perf_counter() - retrieval_started) * 1000.0

        generation_started = time.perf_counter()
        messages = build_messages(question, contexts)
        response = self.llm.generate(
            messages,
            question=question,
            contexts=[result.chunk for result in contexts],
        )
        generation_ms = (time.perf_counter() - generation_started) * 1000.0

        cleaned, citations, invalid, fallback = validate_citations(response.text, contexts)
        total_ms = (time.perf_counter() - started) * 1000.0
        return RAGAnswer(
            question=question,
            answer=cleaned,
            citations=citations,
            contexts=contexts,
            provider=response.provider,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            citation_fallback=fallback,
            invalid_citations=invalid,
        )

    # ------------------------------------------------------------ helpers
    def prompt_preview(self, question: str, top_k: Optional[int] = None) -> str:
        """返回给真实 LLM 的 messages 文本预览，便于调试提示词。"""
        contexts = self.retrieve(question, top_k=top_k)
        messages = build_messages(question, contexts)
        lines = ["[system]", messages[0]["content"], "", "[user]", messages[1]["content"]]
        return "\n".join(lines)

    def describe(self) -> Dict:
        """系统配置摘要，写入评测报告。"""
        return {
            "num_chunks": len(self.chunks),
            "num_docs": len({chunk.doc_id for chunk in self.chunks}),
            "embedding_dim": self.embedder.dim,
            "embedding_model": "char n-gram TF-IDF" + (" + LSA" if self.embedder.components is not None else ""),
            "top_k": self.top_k,
            "candidate_k": self.candidate_k,
            "retrieval": "BM25 + Vector + RRF" + (" + HeuristicRerank" if self.reranker else ""),
            "llm": self.llm.name,
        }
