"""pytest 公共配置：把项目根目录加入 sys.path，并提供小型测试语料。"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.chunker import Chunk  # noqa: E402
from src.loader import load_corpus, parse_markdown  # noqa: E402

SMALL_DOC_A = """# KV Cache 基础

> 测试用文档 A。

## 一、KV Cache 原理

- 自回归解码时历史 token 的 K、V 不变，可以缓存复用。
- KV Cache 的显存占用随序列长度线性增长。

## 二、显存优化

- GQA 通过分组共享 K、V 降低缓存大小。
"""

SMALL_DOC_B = """# RAG 检索基础

> 测试用文档 B。

## 一、BM25 检索

- BM25 使用词频与逆文档频率计算相关性。
- 混合检索用 RRF 融合 BM25 与向量两路排名。

## 二、向量检索

- 向量检索使用余弦相似度衡量语义相似度。
"""


@pytest.fixture
def small_corpus_dir(tmp_path: Path) -> Path:
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "a_kv.md").write_text(SMALL_DOC_A, encoding="utf-8")
    (corpus / "b_rag.md").write_text(SMALL_DOC_B, encoding="utf-8")
    return corpus


@pytest.fixture
def small_docs(small_corpus_dir: Path):
    return load_corpus(small_corpus_dir)


@pytest.fixture
def sample_markdown(tmp_path: Path) -> Path:
    path = tmp_path / "sample.md"
    path.write_text(SMALL_DOC_A, encoding="utf-8")
    return path


@pytest.fixture
def sample_doc(sample_markdown: Path):
    return parse_markdown(sample_markdown)


def make_chunk(chunk_id: str, text: str, doc_id: str = "d1", title: str = "测试文档", section: str = "测试章节") -> Chunk:
    """构造一个最简单的 Chunk（供检索/指标测试使用）。"""
    return Chunk(
        chunk_id=chunk_id,
        doc_id=doc_id,
        title=title,
        section=section,
        start=0,
        end=len(text),
        text=text,
    )
