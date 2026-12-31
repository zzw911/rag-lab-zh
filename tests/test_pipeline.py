"""端到端测试：RAG 主流程、引用校验与评测函数可运行。"""

from __future__ import annotations

import json

import pytest

from src.answer import RAGPipeline, validate_citations
from src.chunker import STRATEGIES
from src.eval import (
    evaluate_generation,
    evaluate_retrieval,
    format_strategy_table,
    load_qa,
)
from src.prompt import extract_citation_ids

QA_ITEMS = [
    {
        "id": "t1",
        "question": "KV Cache 为什么能缓存复用？",
        "gold_answer": "历史 token 的 K、V 不变，可以缓存复用。",
        "gold_doc": "a_kv",
        "answer_keywords": ["缓存", "复用"],
        "difficulty": "easy",
    },
    {
        "id": "t2",
        "question": "BM25 如何计算文本相关性？",
        "gold_answer": "BM25 使用词频与逆文档频率计算相关性。",
        "gold_doc": "b_rag",
        "answer_keywords": ["词频", "逆文档频率"],
        "difficulty": "medium",
    },
]


@pytest.fixture
def qa_path(tmp_path):
    path = tmp_path / "qa.jsonl"
    lines = [json.dumps(item, ensure_ascii=False) for item in QA_ITEMS]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def system(small_docs):
    return RAGPipeline.build(docs=small_docs, strategy="heading_aware")


def test_pipeline_answer_has_valid_citations(system):
    answer = system.answer("KV Cache 为什么能缓存复用？")
    assert answer.answer
    assert answer.citations
    assert any(citation.doc_id == "a_kv" for citation in answer.citations)
    cited_ids = extract_citation_ids(answer.answer)
    assert cited_ids
    assert all(1 <= index <= len(answer.contexts) for index in cited_ids)
    for citation in answer.citations:
        assert citation.chunk is answer.contexts[citation.index - 1].chunk
        assert citation.doc_id == answer.contexts[citation.index - 1].chunk.doc_id
    assert answer.total_ms >= 0


def test_all_strategies_build_and_answer(small_docs):
    for strategy in STRATEGIES:
        pipeline = RAGPipeline.build(docs=small_docs, strategy=strategy, use_lsa=False)
        assert pipeline.chunks
        answer = pipeline.answer("BM25 如何计算文本相关性？")
        assert answer.contexts
        assert answer.answer
        assert any(citation.doc_id == "b_rag" for citation in answer.citations)


def test_answer_is_deterministic(system):
    first = system.answer("KV Cache 为什么能缓存复用？")
    second = system.answer("KV Cache 为什么能缓存复用？")
    assert first.answer == second.answer
    assert first.cited_docs == second.cited_docs


def test_validate_citations_fallback_when_missing(system):
    contexts = system.retrieve("KV Cache 为什么能缓存复用？", top_k=3)
    cleaned, citations, invalid, fallback = validate_citations("这是一个足够长的答案内容但没有引用编号", contexts)
    assert fallback is True
    assert citations and citations[0].chunk is contexts[0].chunk
    assert "[1]" in cleaned
    assert invalid == []


def test_validate_citations_removes_invalid_ids(system):
    contexts = system.retrieve("KV Cache 为什么能缓存复用？", top_k=3)
    cleaned, citations, invalid, fallback = validate_citations("这是一个足够长的答案内容[99]", contexts)
    assert invalid == [99]
    assert "[99]" not in cleaned
    assert fallback is True
    assert citations[0].index == 1


def test_evaluate_retrieval_and_generation(system, qa_path):
    qa_items = load_qa(qa_path)
    assert len(qa_items) == 2
    assert qa_items[0]["gold_docs"] == ["a_kv"]

    retrieval = evaluate_retrieval(system, qa_items, mode="hybrid_rerank")
    for key in ("recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"):
        assert key in retrieval["metrics"]
        assert 0.0 <= retrieval["metrics"][key] <= 1.0
    assert retrieval["metrics"]["recall@5"] >= retrieval["metrics"]["recall@1"]
    assert len(retrieval["per_question"]) == 2

    generation = evaluate_generation(system, qa_items)
    assert generation["metrics"]["num_questions"] == 2
    for key in ("citation_accuracy", "keyword_hit_rate", "fact_hit_rate", "refusal_rate", "hallucination_rate"):
        assert key in generation["metrics"]
    assert len(generation["per_question"]) == 2


def test_format_strategy_table(system, qa_path):
    qa_items = load_qa(qa_path)
    evaluation = {
        "retrieval": {"hybrid_rerank": evaluate_retrieval(system, qa_items)},
        "generation": evaluate_generation(system, qa_items),
        "chunk_stats": {"num_chunks": len(system.chunks)},
    }
    results = {"heading_aware": evaluation}
    table = format_strategy_table(results)
    assert "heading_aware" in table
    assert "recall@1" in table
    generation_table = format_strategy_table(results, metric_source="generation")
    assert "citation_accuracy" in generation_table


def test_chunk_offsets_allow_source_traceback():
    """任一 chunk 的 text 都可以用 doc.text[start:end] 精确还原（用于引用溯源）。"""
    from pathlib import Path

    from src.loader import load_corpus

    corpus = load_corpus(Path(__file__).resolve().parents[1] / "data" / "corpus")
    assert corpus
    docs = {doc.doc_id: doc for doc in corpus}
    pipeline = RAGPipeline.build(docs=corpus, strategy="sentence_pack", use_lsa=False)
    for chunk in pipeline.chunks:
        doc = docs[chunk.doc_id]
        assert doc.text[chunk.start : chunk.end] == chunk.text
