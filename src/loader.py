"""文档加载与 Markdown 结构解析。

只依赖标准库。支持 .md / .txt 文件：
- .md 按标题层级解析出标题与章节（H2/H3），保留字符级偏移量；
- .txt 整体当作一篇文档，可选从首行推断标题。

字符偏移量 start/end 均相对于规范化后的 doc.text，chunker 依赖该约定。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*$")
MARKDOWN_SUFFIXES = {".md", ".markdown"}
TEXT_SUFFIXES = {".txt"}


@dataclass
class Section:
    """文档中的一个章节（标题 + 正文），start/end 为 doc.text 偏移。"""

    heading: str
    level: int
    start: int
    end: int
    text: str

    def to_dict(self) -> Dict:
        return {
            "heading": self.heading,
            "level": self.level,
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }


@dataclass
class Document:
    """一篇知识库文档。"""

    doc_id: str
    title: str
    path: str
    text: str
    sections: List[Section] = field(default_factory=list)

    @property
    def char_len(self) -> int:
        return len(self.text)


def normalize_text(raw: str) -> str:
    """统一换行、去掉 BOM 与行尾空白，压缩多余空行。"""
    text = raw.replace("\ufeff", "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _iter_lines(text: str) -> Iterable[Tuple[int, int, str]]:
    """逐行返回 (行首偏移, 行尾偏移, 行内容)。"""
    pos = 0
    for line in text.split("\n"):
        start = pos
        end = pos + len(line)
        yield start, end, line
        pos = end + 1


def _trim_offsets(text: str, start: int, end: int) -> Tuple[int, int]:
    """把区间两端空白裁掉，保证 text[start:end] 无首尾空白。"""
    start = max(0, start)
    end = min(len(text), end)
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _make_section(text: str, start: int, end: int, heading: str, level: int) -> Optional[Section]:
    s, e = _trim_offsets(text, start, end)
    if e <= s:
        return None
    return Section(heading=heading, level=level, start=s, end=e, text=text[s:e])


def parse_markdown(path: Path, doc_id: Optional[str] = None) -> Document:
    """解析 Markdown 文件为 Document（按 H2 章节切分，H3 归入父章节）。"""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    text = normalize_text(raw)
    doc_id = doc_id or path.stem

    headings: List[Dict] = []
    for line_index, (line_start, line_end, line) in enumerate(_iter_lines(text)):
        match = HEADING_RE.match(line)
        if match:
            headings.append(
                {
                    "line_index": line_index,
                    "level": len(match.group(1)),
                    "title": match.group(2).strip(),
                    "start": line_start,
                    "end": line_end,
                }
            )

    h1 = headings[0] if headings and headings[0]["level"] == 1 else None
    title = h1["title"] if h1 else path.stem
    body_start = (h1["end"] + 1) if h1 else 0
    body_start = min(body_start, len(text))

    section_headings = [h for h in headings if h["level"] >= 2]
    sections: List[Section] = []

    if not section_headings:
        section = _make_section(text, body_start, len(text), title, 1)
        if section is None:
            section = _make_section(text, 0, len(text), title, 1)
        if section is not None:
            sections.append(section)
    else:
        section_level = min(h["level"] for h in section_headings)
        first_section_start = min(h["start"] for h in section_headings)
        preamble_text = text[body_start:first_section_start].strip()
        include_preamble = len(preamble_text) >= 20
        first_level_heading = None
        for heading in section_headings:
            if heading["level"] == section_level:
                first_level_heading = heading
                break

        for index, heading in enumerate(section_headings):
            if heading["level"] != section_level:
                continue
            section_end = len(text)
            for later in section_headings[index + 1 :]:
                if later["level"] <= heading["level"]:
                    section_end = later["start"]
                    break
            # 文档开头的导读内容并入第一章，避免单独形成一个“什么都能匹配”的短块。
            section_start = heading["start"]
            if include_preamble and heading is first_level_heading:
                section_start = body_start
            section = _make_section(text, section_start, section_end, heading["title"], heading["level"])
            if section is not None:
                sections.append(section)

    return Document(doc_id=doc_id, title=title, path=str(path), text=text, sections=sections)


def parse_text(path: Path, doc_id: Optional[str] = None) -> Document:
    """解析纯文本文件：整篇作为一节，首行较短时作为标题。"""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    text = normalize_text(raw)
    doc_id = doc_id or path.stem
    first_line = text.split("\n", 1)[0].strip()
    title = first_line if 0 < len(first_line) <= 60 else path.stem
    section = _make_section(text, 0, len(text), title, 1)
    sections = [section] if section is not None else []
    return Document(doc_id=doc_id, title=title, path=str(path), text=text, sections=sections)


def load_document(path: Path) -> Document:
    """按后缀选择解析器加载单个文档。"""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in MARKDOWN_SUFFIXES:
        return parse_markdown(path)
    if suffix in TEXT_SUFFIXES:
        return parse_text(path)
    raise ValueError("不支持的文档类型: {} (仅支持 .md/.txt)".format(path))


def load_corpus(corpus_dir: Path) -> List[Document]:
    """加载目录下所有 .md/.txt 文档，按文件名排序保证确定性。"""
    corpus_dir = Path(corpus_dir)
    if not corpus_dir.exists():
        raise FileNotFoundError("语料目录不存在: {}".format(corpus_dir))
    paths = sorted(
        p for p in corpus_dir.iterdir() if p.is_file() and p.suffix.lower() in (MARKDOWN_SUFFIXES | TEXT_SUFFIXES)
    )
    if not paths:
        raise ValueError("语料目录为空: {}".format(corpus_dir))
    docs = [load_document(p) for p in paths]
    return docs
