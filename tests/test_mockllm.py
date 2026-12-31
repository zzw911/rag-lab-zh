"""MockLLM 测试：确定性生成、引用编号映射、拒答与标题过滤。"""

from __future__ import annotations

from src.llm import MockLLM, REFUSAL_ANSWER
from src.prompt import extract_citation_ids


def _contexts():
    kv_chunk = make_context(
        "c1",
        "## 二、KV Cache 原理\n- 自回归解码时历史 token 的 K、V 不变，可以缓存复用。\n- 缓存的显存占用随序列长度线性增长。",
        doc_id="doc_kv",
        title="KV Cache 与推理优化",
        section="二、KV Cache 原理",
    )
    bm25_chunk = make_context(
        "c2",
        "## 一、BM25 检索\n- BM25 使用词频与逆文档频率计算相关性。\n- 混合检索用 RRF 融合两路排名。",
        doc_id="doc_rag",
        title="RAG 原理与工程",
        section="一、BM25 检索",
    )
    return kv_chunk, bm25_chunk


def make_context(chunk_id, text, doc_id, title, section):
    from src.chunker import Chunk

    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=title,
        section=section,
        start=0,
        end=len(text),
        text=text,
    )


def _generate(llm, question, contexts):
    messages = [
        {"role": "system", "content": "系统提示"},
        {"role": "user", "content": question},
    ]
    return llm.generate(messages, question=question, contexts=contexts)


def test_mock_generates_answer_with_valid_citation():
    kv_chunk, bm25_chunk = _contexts()
    contexts = [kv_chunk, bm25_chunk]
    llm = MockLLM(chunks=contexts)
    response = _generate(llm, "KV Cache 为什么能缓存复用？", contexts)
    assert response.provider == "mock"
    assert "缓存" in response.text
    assert "[1]" in response.text
    ids = extract_citation_ids(response.text)
    assert ids and all(1 <= index <= len(contexts) for index in ids)
    # 引用编号 [n] 必须映射到第 n 个 context，且来源文档一致
    for index in ids:
        assert contexts[index - 1].doc_id in ("doc_kv", "doc_rag")
    assert not response.text.lstrip().startswith("#")


def test_mock_citation_index_maps_to_second_context():
    kv_chunk, bm25_chunk = _contexts()
    contexts = [kv_chunk, bm25_chunk]
    llm = MockLLM(chunks=contexts)
    response = _generate(llm, "BM25 使用词频与逆文档频率计算相关性吗？", contexts)
    ids = extract_citation_ids(response.text)
    assert ids == [2]
    assert "BM25" in response.text


def test_mock_refuses_out_of_domain_question():
    kv_chunk, bm25_chunk = _contexts()
    llm = MockLLM(chunks=[kv_chunk, bm25_chunk])
    response = _generate(llm, "如何做红烧肉？", [kv_chunk, bm25_chunk])
    assert response.text == REFUSAL_ANSWER
    assert extract_citation_ids(response.text) == []


def test_mock_refuses_without_contexts():
    llm = MockLLM()
    response = _generate(llm, "KV Cache 是什么？", [])
    assert response.text == REFUSAL_ANSWER


def test_mock_is_deterministic():
    kv_chunk, bm25_chunk = _contexts()
    llm = MockLLM(chunks=[kv_chunk, bm25_chunk])
    first = _generate(llm, "KV Cache 为什么能缓存复用？", [kv_chunk, bm25_chunk])
    second = _generate(llm, "KV Cache 为什么能缓存复用？", [kv_chunk, bm25_chunk])
    assert first.text == second.text


def test_mock_does_not_emit_markdown_headings():
    kv_chunk, bm25_chunk = _contexts()
    llm = MockLLM(chunks=[kv_chunk, bm25_chunk])
    response = _generate(llm, "KV Cache 原理是什么？", [kv_chunk, bm25_chunk])
    for line in response.text.split("。"):
        assert not line.strip().startswith("#")
