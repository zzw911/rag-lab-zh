"""离线向量化：字符 n-gram TF-IDF，可选 LSA/SVD 降维成稠密向量。

设计要点：
- 中文按“字符 unigram + bigram”建模，英文/数字按整词建模，避免依赖外部分词器；
- IDF 使用平滑公式 log((1+N)/(1+df)) + 1；
- 若启用 LSA，用纯 numpy 的 SVD 把稀疏 TF-IDF 降到 64 维左右的稠密向量，
  再 L2 归一化，索引与查询都用同一套 components（不依赖 sklearn）；
- 模型可保存为 json（词表/配置）+ npz（idf/components），加载后行为完全一致；
- 额外提供 OpenAI 兼容 Embedding 接口（需配置 API Key，默认离线不启用）。

本模块不访问网络（OpenAICompatibleEmbedding 除外，且只有显式实例化才会发请求）。
"""

from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
ASCII_WORD_RE = re.compile(r"[a-zA-Z0-9_]+")

# 查询侧停用词：疑问/功能/模板化 bigram。检索时过滤这些词，避免
# “什么/如何/问题/做法”等泛词主导 BM25 与向量相似度，让术语与专名起作用。
QUERY_STOPWORDS = {
    "什么",
    "么是",
    "是什",
    "为什",
    "为何",
    "如何",
    "何为",
    "怎么",
    "怎样",
    "哪些",
    "哪个",
    "哪几",
    "多少",
    "是否",
    "以及",
    "可以",
    "需要",
    "应该",
    "一般",
    "主要",
    "分别",
    "二者",
    "两者",
    "区别",
    "作用",
    "是什么",
    "解决",
    "问题",
    "做法",
    "核心",
    "包含",
    "步骤",
    "过程",
    "一个",
    "一种",
    "能够",
    "可能",
    "通常",
    "常见",
    "我们",
    "这个",
    "那个",
}


@lru_cache(maxsize=16384)
def _tokenize_cached(text: str) -> tuple:
    lowered = text.lower()
    tokens: List[str] = []
    for match in ASCII_WORD_RE.finditer(lowered):
        tokens.append(match.group())
    for match in CJK_RE.finditer(lowered):
        run = match.group()
        tokens.extend(run)
        if len(run) > 1:
            tokens.extend(run[i : i + 2] for i in range(len(run) - 1))
    return tuple(tokens)


def tokenize(text: str) -> List[str]:
    """中英混合的字符 n-gram 分词。

    中文：字符 unigram + bigram；英文/数字/下划线：整词。
    该分词器同时服务于 TF-IDF 向量化、BM25 检索与 MockLLM，保证口径一致。
    结果带缓存：同一段 chunk/查询文本在多路检索与生成中只分词一次。
    """
    if not text:
        return []
    return list(_tokenize_cached(text))


# 查询侧过滤的“功能字”：包含这些字的 bigram 多半是跨词边界的噪声
# （如“的主”“在训”“势是”），过滤后让实义词主导检索与抽取式生成。
FUNCTION_CHARS = set("的是在和与了为对从到而就也都着过及或此这那些把被吗呢吧")


@lru_cache(maxsize=16384)
def _tokenize_query_cached(text: str, drop_stopwords: bool) -> tuple:
    tokens: List[str] = []
    for token in tokenize(text):
        if len(token) < 2:
            continue
        if drop_stopwords and token in QUERY_STOPWORDS:
            continue
        if len(token) == 2 and all("\u4e00" <= char <= "\u9fff" for char in token):
            if any(char in FUNCTION_CHARS for char in token):
                continue
        tokens.append(token)
    return tuple(tokens)


def tokenize_query(text: str, drop_stopwords: bool = True) -> List[str]:
    """查询侧分词：去掉单字、疑问/功能 bigram 与跨词边界噪声 bigram。"""
    if not text:
        return []
    return list(_tokenize_query_cached(text, drop_stopwords))


class TfidfEmbedder:
    """字符 n-gram TF-IDF（可选 LSA 降维）向量化器。"""

    def __init__(
        self,
        use_lsa: bool = True,
        lsa_dim: int = 64,
        random_state: int = 42,
        min_df: int = 1,
        max_features: Optional[int] = None,
    ) -> None:
        self.use_lsa = use_lsa
        self.lsa_dim = lsa_dim
        self.random_state = random_state
        self.min_df = min_df
        self.max_features = max_features
        self.vocab: List[str] = []
        self.token_to_index: Dict[str, int] = {}
        self.idf: Optional[np.ndarray] = None
        self.components: Optional[np.ndarray] = None
        self.n_docs = 0
        self._fitted = False

    # ------------------------------------------------------------------ fit
    def fit(self, texts: Sequence[str]) -> "TfidfEmbedder":
        if not texts:
            raise ValueError("fit 需要至少一条文本")
        token_lists = [tokenize(text) for text in texts]
        document_freq: Counter = Counter()
        for tokens in token_lists:
            document_freq.update(set(tokens))

        vocab = [token for token, freq in document_freq.items() if freq >= self.min_df]
        if self.max_features is not None and len(vocab) > self.max_features:
            vocab = sorted(vocab, key=lambda token: (-document_freq[token], token))[: self.max_features]
        vocab = sorted(vocab)
        if not vocab:
            raise ValueError("词表为空，请检查输入文本")
        self.vocab = vocab
        self.token_to_index = {token: index for index, token in enumerate(vocab)}
        self.n_docs = len(texts)
        self.idf = np.array(
            [math.log((1.0 + self.n_docs) / (1.0 + document_freq[token])) + 1.0 for token in vocab],
            dtype=np.float32,
        )

        matrix = np.zeros((len(texts), len(vocab)), dtype=np.float32)
        for row, tokens in enumerate(token_lists):
            counts = Counter(tokens)
            for token, count in counts.items():
                column = self.token_to_index.get(token)
                if column is None:
                    continue
                matrix[row, column] = (1.0 + math.log(count)) * self.idf[column]
            norm = float(np.linalg.norm(matrix[row]))
            if norm > 0:
                matrix[row] /= norm

        if self.use_lsa and len(texts) >= 3 and len(vocab) >= 3:
            # 纯 numpy SVD 实现 LSA：小语料矩阵很矮（N 篇 chunk），
            # full SVD 只需几十毫秒，且不引入 sklearn 依赖与导入开销。
            n_components = max(2, min(self.lsa_dim, len(texts) - 1, len(vocab) - 1))
            _, _, vt = np.linalg.svd(matrix, full_matrices=False)
            self.components = np.asarray(vt[:n_components], dtype=np.float32)
        else:
            self.components = None
        self._fitted = True
        return self

    # -------------------------------------------------------------- encode
    def _tfidf_vector(self, text: str, query: bool = False) -> np.ndarray:
        if self.idf is None:
            raise RuntimeError("Embedding 模型尚未 fit/load")
        vector = np.zeros(len(self.vocab), dtype=np.float32)
        tokens = tokenize_query(text) if query else tokenize(text)
        counts = Counter(tokens)
        for token, count in counts.items():
            column = self.token_to_index.get(token)
            if column is None:
                continue
            vector[column] = (1.0 + math.log(count)) * self.idf[column]
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector

    @property
    def dim(self) -> int:
        if self.components is not None:
            return int(self.components.shape[0])
        return len(self.vocab)

    def _encode(self, texts: Sequence[str], query: bool = False) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("Embedding 模型尚未 fit/load")
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            vector = self._tfidf_vector(text, query=query)
            if self.components is not None:
                vector = vector @ self.components.T
            norm = float(np.linalg.norm(vector))
            if norm > 0:
                vector = vector / norm
            vectors[row] = vector.astype(np.float32)
        return vectors

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """把文档文本编码为 L2 归一化的稠密向量矩阵 (n, dim)。"""
        return self._encode(texts, query=False)

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def encode_query(self, text: str) -> np.ndarray:
        """把查询编码为向量；查询侧会过滤疑问/功能词，让术语主导相似度。"""
        return self._encode([text], query=True)[0]

    # --------------------------------------------------------- persistence
    def save(self, prefix: Path) -> None:
        if not self._fitted:
            raise RuntimeError("Embedding 模型尚未 fit，无法保存")
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "model": "char_ngram_tfidf" + ("_lsa" if self.components is not None else ""),
            "use_lsa": self.use_lsa,
            "lsa_dim": self.lsa_dim,
            "random_state": self.random_state,
            "min_df": self.min_df,
            "max_features": self.max_features,
            "n_docs": self.n_docs,
            "dim": self.dim,
            "vocab": self.vocab,
        }
        json_path = Path(str(prefix) + ".json")
        json_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        payload = {"idf": self.idf}
        if self.components is not None:
            payload["components"] = self.components
        np.savez_compressed(str(prefix) + ".npz", **payload)

    @classmethod
    def load(cls, prefix: Path) -> "TfidfEmbedder":
        prefix = Path(prefix)
        json_path = Path(str(prefix) + ".json")
        npz_path = Path(str(prefix) + ".npz")
        if not json_path.exists() or not npz_path.exists():
            raise FileNotFoundError("找不到 Embedding 模型文件: {} / {}".format(json_path, npz_path))
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        with np.load(str(npz_path), allow_pickle=False) as data:
            idf = np.asarray(data["idf"], dtype=np.float32)
            components = np.asarray(data["components"], dtype=np.float32) if "components" in data.files else None
        model = cls(
            use_lsa=bool(meta.get("use_lsa", True)),
            lsa_dim=int(meta.get("lsa_dim", 64)),
            random_state=int(meta.get("random_state", 42)),
            min_df=int(meta.get("min_df", 1)),
            max_features=meta.get("max_features"),
        )
        model.vocab = list(meta["vocab"])
        model.token_to_index = {token: index for index, token in enumerate(model.vocab)}
        model.idf = idf
        model.components = components
        model.n_docs = int(meta.get("n_docs", 0))
        if len(model.vocab) != len(idf):
            raise ValueError("Embedding 模型文件损坏：词表与 idf 长度不一致")
        model._fitted = True
        return model


class OpenAICompatibleEmbedding:
    """OpenAI 兼容 /embeddings 接口（可选，需网络与 API Key）。

    使用方式：
        emb = OpenAICompatibleEmbedding()   # 读取 RAG_EMBEDDING_API_KEY / RAG_EMBEDDING_BASE_URL / RAG_EMBEDDING_MODEL
        vectors = emb.encode(["你好", "世界"])   # 返回 L2 归一化后的 numpy 矩阵

    默认离线流程不会实例化该类，因此 demo 与测试不访问网络。
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 60,
        batch_size: int = 32,
    ) -> None:
        self.api_key = (api_key or os.environ.get("RAG_EMBEDDING_API_KEY") or "").strip()
        self.base_url = (base_url or os.environ.get("RAG_EMBEDDING_BASE_URL") or "").rstrip("/")
        self.model = model or os.environ.get("RAG_EMBEDDING_MODEL")
        if not (self.api_key and self.base_url and self.model):
            raise RuntimeError(
                "请显式配置 RAG_EMBEDDING_API_KEY、RAG_EMBEDDING_BASE_URL 和 RAG_EMBEDDING_MODEL。"
            )
        self.timeout = timeout
        self.batch_size = batch_size
        self._dim: Optional[int] = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            raise RuntimeError("维度未知，请先调用 encode")
        return self._dim

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        rows: List[List[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            payload = json.dumps({"model": self.model, "input": batch}).encode("utf-8")
            request = urllib.request.Request(
                self.base_url + "/embeddings",
                data=payload,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": "Bearer {}".format(self.api_key),
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as error:
                detail = error.read().decode("utf-8", errors="replace")[:500]
                raise RuntimeError("Embedding 接口返回 HTTP {}: {}".format(error.code, detail)) from error
            except urllib.error.URLError as error:
                raise RuntimeError("Embedding 接口网络错误: {}".format(error.reason)) from error
            items = sorted(data["data"], key=lambda item: item.get("index", 0))
            rows.extend(item["embedding"] for item in items)
        matrix = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        matrix = matrix / norms
        self._dim = int(matrix.shape[1])
        return matrix
