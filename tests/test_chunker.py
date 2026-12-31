"""分块策略测试：边界、重叠、元数据与三种策略的通用性质。"""

from __future__ import annotations

import pytest

from src.chunker import (
    STRATEGIES,
    chunk_corpus,
    chunk_document,
    fixed_size_with_overlap,
    heading_aware,
    sentence_pack,
    split_sentences,
)


def test_split_sentences_keeps_delimiters():
    spans = split_sentences("第一句。第二句！第三句？")
    assert len(spans) == 3
    assert spans[0] == (0, 4)
    joined = "".join("第一句。第二句！第三句？"[start:end] for start, end in spans)
    assert joined == "第一句。第二句！第三句？"


def test_fixed_size_boundaries_without_overlap(sample_doc):
    chunks = fixed_size_with_overlap(sample_doc, chunk_size=60, overlap=0, snap_to_sentence=False, min_chars=1)
    assert len(chunks) >= 3
    assert chunks[0].start == 0
    assert chunks[-1].end == len(sample_doc.text)
    for chunk in chunks:
        assert 0 < len(chunk.text) <= 60
        # 元数据与原文严格对齐
        assert sample_doc.text[chunk.start : chunk.end] == chunk.text
        assert chunk.doc_id == sample_doc.doc_id
        assert chunk.title == sample_doc.title
        assert chunk.section
    for previous, following in zip(chunks, chunks[1:]):
        assert following.start >= previous.end  # 无重叠


def test_fixed_size_overlap_creates_shared_text(sample_doc):
    chunks = fixed_size_with_overlap(sample_doc, chunk_size=80, overlap=30, snap_to_sentence=False, min_chars=1)
    overlaps = [previous.end - following.start for previous, following in zip(chunks, chunks[1:])]
    assert max(overlaps) >= 20
    for overlap, chunk in zip(overlaps, chunks[1:]):
        assert 0 <= overlap <= 30
        assert sample_doc.text[chunk.start : chunk.end] == chunk.text


def test_fixed_size_invalid_overlap(sample_doc):
    with pytest.raises(ValueError):
        fixed_size_with_overlap(sample_doc, chunk_size=50, overlap=50)
    with pytest.raises(ValueError):
        fixed_size_with_overlap(sample_doc, chunk_size=50, overlap=-1)
    with pytest.raises(ValueError):
        fixed_size_with_overlap(sample_doc, chunk_size=0, overlap=0)


def test_heading_aware_uses_section_titles(sample_doc):
    chunks = heading_aware(sample_doc, max_chars=200)
    sections = {chunk.section for chunk in chunks}
    assert "一、KV Cache 原理" in sections
    assert "二、显存优化" in sections
    for chunk in chunks:
        assert sample_doc.text[chunk.start : chunk.end] == chunk.text


def test_heading_aware_splits_long_section(sample_doc):
    chunks = heading_aware(sample_doc, max_chars=45, min_chars=1)
    same_section = [chunk for chunk in chunks if chunk.section == "一、KV Cache 原理"]
    assert len(same_section) >= 2
    for chunk in same_section:
        assert chunk.start < chunk.end
    # 切分后按顺序覆盖原章节，不重叠
    for previous, following in zip(same_section, same_section[1:]):
        assert following.start >= previous.end


def test_sentence_pack_limits_and_no_overlap(sample_doc):
    chunks = sentence_pack(sample_doc, max_chars=60, overlap_sentences=0, min_chars=1)
    assert len(chunks) >= 2
    assert chunks[0].start == 0
    assert chunks[-1].end == len(sample_doc.text)
    for chunk in chunks:
        assert len(chunk.text) <= 60
        assert sample_doc.text[chunk.start : chunk.end] == chunk.text
    for previous, following in zip(chunks, chunks[1:]):
        assert following.start >= previous.end


def test_sentence_pack_overlap_reuses_sentences(sample_doc):
    without = sentence_pack(sample_doc, max_chars=60, overlap_sentences=0, min_chars=1)
    with_overlap = sentence_pack(sample_doc, max_chars=60, overlap_sentences=1, min_chars=1)
    assert len(with_overlap) >= len(without)
    overlaps = [previous.end - following.start for previous, following in zip(with_overlap, with_overlap[1:])]
    assert any(overlap > 0 for overlap in overlaps)


def test_all_strategies_metadata_and_ids(sample_doc, tmp_path):
    for strategy in STRATEGIES:
        chunks = chunk_document(sample_doc, strategy)
        assert chunks
        ids = [chunk.chunk_id for chunk in chunks]
        assert len(ids) == len(set(ids))
        for chunk in chunks:
            assert chunk.doc_id == sample_doc.doc_id
            assert chunk.title == sample_doc.title
            assert 0 <= chunk.start < chunk.end <= len(sample_doc.text)
            assert chunk.text.strip()
            assert sample_doc.text[chunk.start : chunk.end] == chunk.text


def test_chunk_corpus_multiple_docs(small_docs):
    for strategy in STRATEGIES:
        chunks = chunk_corpus(small_docs, strategy)
        doc_ids = {chunk.doc_id for chunk in chunks}
        assert doc_ids == {doc.doc_id for doc in small_docs}
        chunk_ids = [chunk.chunk_id for chunk in chunks]
        assert len(chunk_ids) == len(set(chunk_ids))
        # chunk_id 里包含策略与文档标识，便于溯源
        assert all("::" in chunk_id for chunk_id in chunk_ids)


def test_unknown_strategy_raises(sample_doc):
    with pytest.raises(ValueError):
        chunk_document(sample_doc, "no_such_strategy")
    with pytest.raises(ValueError):
        chunk_corpus([sample_doc], "no_such_strategy")
