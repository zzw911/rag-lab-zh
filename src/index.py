"""纯 numpy 向量索引：余弦相似度 top-k，支持 npz + json 持久化。

存储格式（prefix 为基础路径，不含后缀）：
- <prefix>.npz : vectors (N, d) float32，行已 L2 归一化
- <prefix>.json: 向量维度、chunk 元数据列表

加载后索引行为与保存前完全一致（单测覆盖）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .chunker import Chunk


@dataclass
class SearchHit:
    """一次向量检索结果。"""

    chunk: Chunk
    score: float


class VectorIndex:
    """稠密向量余弦相似度索引（暴力检索，适合十万级以内）。"""

    def __init__(self, chunks: Sequence[Chunk], vectors: np.ndarray) -> None:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("vectors 必须是二维矩阵")
        if len(chunks) != vectors.shape[0]:
            raise ValueError("chunks 数量与向量行数不一致: {} vs {}".format(len(chunks), vectors.shape[0]))
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.chunks: List[Chunk] = list(chunks)
        self.vectors: np.ndarray = vectors / norms
        self.dim: int = int(self.vectors.shape[1])

    def __len__(self) -> int:
        return len(self.chunks)

    def search(self, query_vector: np.ndarray, k: int = 5) -> List[SearchHit]:
        """返回与查询向量余弦相似度最高的 k 个块（按分数降序）。"""
        if len(self.chunks) == 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
        if query.shape[0] != self.dim:
            raise ValueError("查询向量维度不匹配: {} vs {}".format(query.shape[0], self.dim))
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        scores = self.vectors @ (query / norm)
        top_k = max(1, min(int(k), len(self.chunks)))
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [SearchHit(chunk=self.chunks[int(index)], score=float(scores[int(index)])) for index in order]

    # --------------------------------------------------------- persistence
    def save(self, prefix: Path) -> None:
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(prefix) + ".npz", vectors=self.vectors)
        meta: Dict = {
            "num_chunks": len(self.chunks),
            "dim": self.dim,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
        }
        Path(str(prefix) + ".json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, prefix: Path) -> "VectorIndex":
        prefix = Path(prefix)
        npz_path = Path(str(prefix) + ".npz")
        json_path = Path(str(prefix) + ".json")
        if not npz_path.exists() or not json_path.exists():
            raise FileNotFoundError("找不到索引文件: {} / {}".format(npz_path, json_path))
        with np.load(str(npz_path), allow_pickle=False) as data:
            vectors = np.asarray(data["vectors"], dtype=np.float32)
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        chunks = [Chunk.from_dict(item) for item in meta["chunks"]]
        index = cls(chunks, vectors)
        if index.dim != int(meta.get("dim", index.dim)):
            raise ValueError("索引文件损坏：维度与元数据不一致")
        return index
