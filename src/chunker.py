"""三种分块策略。

- fixed_size_with_overlap：固定字符长度窗口 + 重叠，可选按句末标点回退对齐；
- heading_aware：按 Markdown H2 章节切分，超长章节按句子再切；
- sentence_pack：先分句，再把句子贪心打包到目标长度。

约定：Chunk.text 与 doc.text[start:end] 完全一致（两端空白已裁剪），
因此引用溯源时可以精确回指原文位置。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

from .loader import Document

STRATEGIES = ("fixed_size_with_overlap", "heading_aware", "sentence_pack")

SENTENCE_END_CHARS = set("。！？!?；;")
DEFAULT_OPTIONS = {
    "fixed_size_with_overlap": {"chunk_size": 300, "overlap": 60, "snap_to_sentence": True, "min_chars": 10},
    "heading_aware": {"max_chars": 600, "min_chars": 10},
    "sentence_pack": {"max_chars": 360, "overlap_sentences": 1, "min_chars": 10},
}


@dataclass
class Chunk:
    """一个检索单元。"""

    chunk_id: str
    doc_id: str
    title: str
    section: str
    start: int
    end: int
    text: str

    @property
    def search_text(self) -> str:
        """用于检索/向量化的文本：拼接标题与章节，增强短块的主题信号。"""
        parts = [self.title, self.section, self.text]
        return " ".join(part for part in parts if part)

    def to_dict(self) -> Dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            doc_id=data["doc_id"],
            title=data.get("title", ""),
            section=data.get("section", ""),
            start=int(data.get("start", 0)),
            end=int(data.get("end", 0)),
            text=data["text"],
        )


@lru_cache(maxsize=8192)
def _split_sentences_cached(text: str) -> Tuple[Tuple[int, int], ...]:
    spans: List[Tuple[int, int]] = []
    start = 0
    for index, char in enumerate(text):
        if char in SENTENCE_END_CHARS or char == "\n":
            end = index + 1
            if text[start:end].strip():
                spans.append((start, end))
            start = end
    if start < len(text) and text[start:].strip():
        spans.append((start, len(text)))
    return tuple(spans)


def split_sentences(text: str) -> List[Tuple[int, int]]:
    """按句末标点、分号和换行切分，返回 [(start, end)]，保留分隔符。"""
    if not text:
        return []
    return list(_split_sentences_cached(text))


def _trim_offsets(text: str, start: int, end: int) -> Tuple[int, int]:
    start = max(0, start)
    end = min(len(text), end)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def section_for_offset(doc: Document, offset: int) -> str:
    """返回覆盖给定字符偏移的章节标题（找不到时返回最近的前一节）。"""
    if not doc.sections:
        return ""
    current = doc.sections[0].heading
    for section in doc.sections:
        if section.start <= offset < section.end:
            return section.heading
        if section.start <= offset:
            current = section.heading
    return current


def _make_chunk(
    doc: Document,
    strategy: str,
    index: int,
    start: int,
    end: int,
    section: Optional[str] = None,
) -> Optional[Chunk]:
    s, e = _trim_offsets(doc.text, start, end)
    if e <= s:
        return None
    return Chunk(
        chunk_id="{}::{}::{:03d}".format(doc.doc_id, strategy, index),
        doc_id=doc.doc_id,
        title=doc.title,
        section=section if section is not None else section_for_offset(doc, s),
        start=s,
        end=e,
        text=doc.text[s:e],
    )


def fixed_size_with_overlap(
    doc: Document,
    chunk_size: int = 300,
    overlap: int = 60,
    snap_to_sentence: bool = True,
    min_chars: int = 10,
    strategy_name: str = "fixed_size_with_overlap",
) -> List[Chunk]:
    """固定长度 + 重叠分块。snap_to_sentence 时尽量在句末标点处收尾。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须为正整数")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap 必须满足 0 <= overlap < chunk_size")
    text = doc.text
    length = len(text)
    chunks: List[Chunk] = []
    position = 0
    while position < length:
        raw_start = position
        end = min(length, raw_start + chunk_size)
        if snap_to_sentence and end < length:
            floor = raw_start + max(1, chunk_size // 2)
            for cursor in range(end - 1, floor - 1, -1):
                if text[cursor] in SENTENCE_END_CHARS or text[cursor] == "\n":
                    end = cursor + 1
                    break
        chunk = _make_chunk(doc, strategy_name, len(chunks), raw_start, end)
        if chunk is not None and len(chunk.text) >= min_chars:
            chunks.append(chunk)
        next_position = end - overlap
        if next_position <= raw_start:
            next_position = raw_start + max(1, chunk_size - overlap)
        position = next_position
    return chunks


def heading_aware(
    doc: Document,
    max_chars: int = 600,
    min_chars: int = 10,
    strategy_name: str = "heading_aware",
) -> List[Chunk]:
    """按章节分块；超长章节在句子边界处再切，章节标题保留在元数据中。"""
    if max_chars <= 0:
        raise ValueError("max_chars 必须为正整数")
    text = doc.text
    chunks: List[Chunk] = []
    for section in doc.sections:
        section_text = text[section.start : section.end]
        if len(section_text) <= max_chars:
            chunk = _make_chunk(doc, strategy_name, len(chunks), section.start, section.end, section.heading)
            if chunk is not None and len(chunk.text) >= min_chars:
                chunks.append(chunk)
            continue

        # 章节过长：跳过标题行，对正文按句子打包；第一块仍从标题行开始。
        newline = section_text.find("\n")
        content_start = section.start + (newline + 1 if newline >= 0 else 0)
        spans = split_sentences(text[content_start : section.end])
        if not spans:
            chunk = _make_chunk(doc, strategy_name, len(chunks), section.start, section.end, section.heading)
            if chunk is not None:
                chunks.append(chunk)
            continue
        spans = [(content_start + s, content_start + e) for s, e in spans]
        part_start = section.start
        cursor = 0
        while cursor < len(spans):
            part_end = spans[cursor][1]
            cursor += 1
            while cursor < len(spans):
                candidate_end = spans[cursor][1]
                if candidate_end - part_start > max_chars:
                    break
                part_end = candidate_end
                cursor += 1
            chunk = _make_chunk(doc, strategy_name, len(chunks), part_start, part_end, section.heading)
            if chunk is not None and len(chunk.text) >= min_chars:
                chunks.append(chunk)
            part_start = part_end
    return chunks


def sentence_pack(
    doc: Document,
    max_chars: int = 360,
    overlap_sentences: int = 1,
    min_chars: int = 10,
    strategy_name: str = "sentence_pack",
) -> List[Chunk]:
    """先分句，再贪心打包成不超过 max_chars 的块，块间可重叠若干句。"""
    if max_chars <= 0:
        raise ValueError("max_chars 必须为正整数")
    if overlap_sentences < 0:
        raise ValueError("overlap_sentences 不能为负数")
    text = doc.text
    spans = split_sentences(text)
    if not spans:
        return []
    chunks: List[Chunk] = []
    cursor = 0
    while cursor < len(spans):
        first = cursor
        length = 0
        while cursor < len(spans):
            sentence_len = spans[cursor][1] - spans[cursor][0]
            if cursor > first and length + sentence_len > max_chars:
                break
            length += sentence_len
            cursor += 1
        chunk = _make_chunk(doc, strategy_name, len(chunks), spans[first][0], spans[cursor - 1][1])
        if chunk is not None and len(chunk.text) >= min_chars:
            chunks.append(chunk)
        cursor = max(first + 1, cursor - overlap_sentences)
    return chunks


def chunk_document(doc: Document, strategy: str, **options) -> List[Chunk]:
    """对单篇文档应用指定分块策略。"""
    if strategy not in STRATEGIES:
        raise ValueError("未知分块策略: {}，可选: {}".format(strategy, ", ".join(STRATEGIES)))
    merged = dict(DEFAULT_OPTIONS[strategy])
    merged.update(options)
    if strategy == "fixed_size_with_overlap":
        return fixed_size_with_overlap(doc, **merged)
    if strategy == "heading_aware":
        return heading_aware(doc, **merged)
    return sentence_pack(doc, **merged)


def chunk_corpus(docs: Sequence[Document], strategy: str, **options) -> List[Chunk]:
    """对语料整体分块，并按 文档→块 的顺序生成稳定 chunk_id。"""
    if strategy not in STRATEGIES:
        raise ValueError("未知分块策略: {}，可选: {}".format(strategy, ", ".join(STRATEGIES)))
    all_chunks: List[Chunk] = []
    for doc in docs:
        chunks = chunk_document(doc, strategy, **options)
        for local_index, chunk in enumerate(chunks):
            chunk.chunk_id = "{}::{}::{:03d}".format(doc.doc_id, strategy, local_index)
        all_chunks.extend(chunks)
    if not all_chunks:
        raise ValueError("分块结果为空，请检查语料与分块参数")
    return all_chunks


def chunk_stats(chunks: Sequence[Chunk]) -> Dict[str, float]:
    """分块统计信息，用于评测报告。"""
    lengths = [len(chunk.text) for chunk in chunks]
    return {
        "num_chunks": len(chunks),
        "num_docs": len({chunk.doc_id for chunk in chunks}),
        "avg_chars": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
        "min_chars": min(lengths) if lengths else 0,
        "max_chars": max(lengths) if lengths else 0,
        "median_chars": sorted(lengths)[len(lengths) // 2] if lengths else 0,
        "std_chars": round(float(_std(lengths)), 1),
    }


def _std(values: Sequence[float]) -> float:
    if len(values) <= 1:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
