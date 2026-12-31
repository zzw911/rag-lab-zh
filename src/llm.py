"""LLM Provider 抽象。

- MockLLM：完全离线、确定性。从检索到的 top chunks 中抽取与问题最相关的句子，
  拼成带 [1][2] 编号引用的答案，引用编号与 context 顺序严格对应。
- OpenAICompatibleLLM：OpenAI 兼容协议（DeepSeek / Ollama / vLLM / OpenAI 均可），
  通过环境变量配置，缺 Key 时给出友好错误；支持非流式与可选流式输出。

环境变量（只有显式选择真实 LLM 时才需要）：
  RAG_LLM_API_KEY   API Key（不硬编码）
  RAG_LLM_BASE_URL                     例如 https://api.deepseek.com/v1
  RAG_LLM_MODEL                           例如 deepseek-chat / qwen2.5:7b
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence

from .chunker import Chunk, split_sentences
from .embedding import tokenize, tokenize_query

REFUSAL_ANSWER = "根据现有资料，无法回答该问题。"

# 疑问/功能词 bigram 停用词：避免“什么/如何/为什么”等泛词主导匹配。
QUESTION_STOPWORDS = {
    "什么",
    "么是",
    "为什",
    "什么",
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
    "哪些",
    "为何",
    "是什么",
}

_MARKDOWN_PREFIX = re.compile(r"^\s*(?:[-*+]\s+|#{1,6}\s+|>\s*|\d+[.、)]\s*)+")
_MARKDOWN_BOLD = re.compile(r"\*\*|__|`")


@dataclass
class LLMResponse:
    """统一的 LLM 输出。"""

    text: str
    provider: str = "mock"
    duration_ms: float = 0.0


def _clean_sentence(raw: str) -> str:
    sentence = raw.replace("\n", " ").strip()
    sentence = _MARKDOWN_PREFIX.sub("", sentence)
    sentence = _MARKDOWN_BOLD.sub("", sentence)
    return re.sub(r"\s{2,}", " ", sentence).strip()


def _last_user_content(messages: Sequence[dict]) -> str:
    for message in reversed(list(messages)):
        if message.get("role") == "user":
            return str(message.get("content", ""))
    return ""


class BaseLLM(ABC):
    """所有 LLM Provider 的基类。"""

    name = "base"

    @abstractmethod
    def generate(
        self,
        messages: Sequence[dict],
        question: Optional[str] = None,
        contexts: Optional[Sequence[Chunk]] = None,
    ) -> LLMResponse:
        raise NotImplementedError


class MockLLM(BaseLLM):
    """离线确定性 Mock LLM：抽取式生成 + 引用编号。

    生成策略：
    1. 对每个候选 chunk 的每个句子，计算问题词项覆盖率与该 chunk 的主题匹配度；
    2. 全局排序后最多选 max_sentences 句，每个 chunk 最多 max_per_chunk 句；
    3. 按 chunk 顺序拼接句子，并在每句末尾追加该 chunk 的引用编号 [i]；
    4. 只从主题匹配度接近最佳块的 chunk 中抽句，弱相关块不参与拼接；
    5. 若最佳匹配低于阈值，返回“无法回答”的拒答。
    """

    name = "mock"

    def __init__(
        self,
        chunks: Optional[Sequence[Chunk]] = None,
        max_sentences: int = 5,
        max_per_chunk: int = 2,
        min_coverage: float = 0.06,
        min_chunk_score: float = 0.01,
        relative_chunk_score: float = 0.65,
    ) -> None:
        self.max_sentences = max_sentences
        self.max_per_chunk = max_per_chunk
        self.min_coverage = min_coverage
        self.min_chunk_score = min_chunk_score
        self.relative_chunk_score = relative_chunk_score
        # 全库文档频率：让常见词权重低、领域术语权重高；未传 chunks 时退化为候选块级统计。
        self.document_freq: dict = {}
        self.num_chunks = 0
        if chunks:
            self.num_chunks = len(chunks)
            for chunk in chunks:
                for token in set(tokenize(chunk.search_text)):
                    self.document_freq[token] = self.document_freq.get(token, 0) + 1

    def _token_weights(self, tokens: Sequence[str], contexts: Sequence[Chunk]) -> dict:
        if self.num_chunks and self.document_freq:
            total = self.num_chunks
            freq = self.document_freq
        else:
            total = len(contexts)
            freq = {}
            for chunk in contexts:
                for token in set(tokenize(chunk.search_text)):
                    freq[token] = freq.get(token, 0) + 1
        # IDF 平方：强化专有名词/术语（如“低秩”“1/4”）的作用，弱化通用词。
        return {
            token: math.log(1.0 + total / (1.0 + freq.get(token, 0))) ** 2 for token in set(tokens)
        }

    def _select_sentences(self, question: str, contexts: Sequence[Chunk]):
        # 只保留有区分度的查询词项：过滤单字、疑问/功能词与模板化短语。
        query_tokens = [token for token in tokenize_query(question) if token not in QUESTION_STOPWORDS]
        if not query_tokens:
            return []
        query_set = set(query_tokens)
        chunk_token_sets = [set(tokenize(chunk.search_text)) for chunk in contexts]
        # 只在“语料中真实出现过的查询词”上归一化覆盖率：
        # 问句里大量未登录的虚词 bigram 不应稀释相关性分数；
        # 若所有实义词都未在候选资料中出现，则直接拒答。
        corpus_tokens: set = set()
        for token_set in chunk_token_sets:
            corpus_tokens |= token_set
        effective_tokens = query_set & corpus_tokens
        if not effective_tokens:
            return []
        weight = self._token_weights(sorted(effective_tokens), contexts)
        total_weight = sum(weight.values()) or 1.0

        chunk_scores = []
        for rank in range(len(contexts)):
            chunk_overlap = query_set & chunk_token_sets[rank]
            chunk_scores.append(sum(weight[token] for token in chunk_overlap) / total_weight)
        best_chunk_score = max(chunk_scores) if chunk_scores else 0.0
        # 主题相关度过滤：只从“主题匹配度接近最佳块”的 chunk 中抽句，
        # 避免把只碰巧命中一个词的其他文档句子拼进答案。
        chunk_floor = max(self.min_chunk_score, self.relative_chunk_score * best_chunk_score)

        candidates = []
        for rank, chunk in enumerate(contexts, start=1):
            chunk_score = chunk_scores[rank - 1]
            if chunk_score < chunk_floor:
                continue
            for sentence_index, (start, end) in enumerate(split_sentences(chunk.text)):
                raw_sentence = chunk.text[start:end].strip()
                # 跳过 Markdown 标题行、引用块（文档摘要/元信息）与分隔线。
                if raw_sentence.startswith(("#", ">")) or raw_sentence in ("---", "***"):
                    continue
                sentence = _clean_sentence(raw_sentence)
                if len(sentence) < 8 or sentence.startswith(("http://", "https://")):
                    continue
                sentence_tokens = set(tokenize(sentence))
                if not sentence_tokens:
                    continue
                overlap = query_set & sentence_tokens
                if not overlap:
                    continue
                coverage = sum(weight[token] for token in overlap) / total_weight
                focus = len(overlap) / max(1, min(len(sentence_tokens), 30))
                score = coverage + 0.15 * focus + 0.5 * chunk_score
                candidates.append(
                    {
                        "score": score,
                        "coverage": coverage,
                        "rank": rank,
                        "sentence_index": sentence_index,
                        "sentence": sentence,
                    }
                )
        if not candidates:
            return []
        candidates.sort(key=lambda item: (-item["score"], item["rank"], item["sentence_index"]))
        best_coverage = candidates[0]["coverage"]
        if best_coverage < self.min_coverage:
            return []
        # 只吸收与最佳句相关度接近的句子，避免把弱相关句子拼进答案。
        relative_floor = max(self.min_coverage, 0.35 * best_coverage)
        selected = []
        per_chunk = {}
        for candidate in candidates:
            if len(selected) >= self.max_sentences:
                break
            if candidate["coverage"] < relative_floor:
                continue
            rank = candidate["rank"]
            if per_chunk.get(rank, 0) >= self.max_per_chunk:
                continue
            per_chunk[rank] = per_chunk.get(rank, 0) + 1
            selected.append(candidate)
        selected.sort(key=lambda item: (item["rank"], item["sentence_index"]))
        return selected

    def generate(
        self,
        messages: Sequence[dict],
        question: Optional[str] = None,
        contexts: Optional[Sequence[Chunk]] = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        question = (question or _last_user_content(messages) or "").strip()
        chunks = list(contexts or [])
        if not chunks or not question:
            return LLMResponse(text=REFUSAL_ANSWER, provider=self.name, duration_ms=_elapsed_ms(started))
        selected = self._select_sentences(question, chunks)
        if not selected:
            return LLMResponse(text=REFUSAL_ANSWER, provider=self.name, duration_ms=_elapsed_ms(started))

        pieces: List[str] = []
        for item in selected:
            sentence = item["sentence"].strip()
            if not sentence.endswith(("。", "！", "？", "；", ".", "!", "?")):
                sentence += "。"
            pieces.append("{}[{}]".format(sentence, item["rank"]))
        answer = "".join(pieces)
        return LLMResponse(text=answer, provider=self.name, duration_ms=_elapsed_ms(started))


class OpenAICompatibleLLM(BaseLLM):
    """OpenAI 兼容 Chat Completions 客户端（urllib 实现，无第三方依赖）。"""

    name = "openai-compatible"

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: Optional[str] = None,
        timeout: int = 60,
        temperature: float = 0.2,
        max_tokens: int = 512,
        stream: bool = False,
    ) -> None:
        self.api_key = (api_key or os.environ.get("RAG_LLM_API_KEY") or "").strip()
        self.base_url = (base_url or os.environ.get("RAG_LLM_BASE_URL") or "").rstrip("/")
        self.model = model or os.environ.get("RAG_LLM_MODEL")
        if not (self.api_key and self.base_url and self.model):
            raise RuntimeError(
                "请显式配置 RAG_LLM_API_KEY、RAG_LLM_BASE_URL 和 RAG_LLM_MODEL。"
            )
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.stream = stream

    @property
    def provider_name(self) -> str:
        return "openai-compatible:{}".format(self.model)

    def _payload(self, messages: Sequence[dict], stream: bool) -> dict:
        return {
            "model": self.model,
            "messages": list(messages),
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": stream,
        }

    def _request(self, messages: Sequence[dict], stream: bool):
        payload = json.dumps(self._payload(messages, stream), ensure_ascii=False).encode("utf-8")
        return urllib.request.Request(
            self.base_url + "/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": "Bearer {}".format(self.api_key),
            },
            method="POST",
        )

    def generate(
        self,
        messages: Sequence[dict],
        question: Optional[str] = None,
        contexts: Optional[Sequence[Chunk]] = None,
    ) -> LLMResponse:
        started = time.perf_counter()
        request = self._request(messages, stream=False)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError("LLM 接口返回 HTTP {}: {}".format(error.code, detail)) from error
        except urllib.error.URLError as error:
            raise RuntimeError("LLM 接口网络错误: {}".format(error.reason)) from error
        try:
            text = data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("LLM 接口返回格式异常: {}".format(str(data)[:300])) from error
        return LLMResponse(text=text, provider=self.provider_name, duration_ms=_elapsed_ms(started))

    def stream_generate(
        self,
        messages: Sequence[dict],
        question: Optional[str] = None,
        contexts: Optional[Sequence[Chunk]] = None,
    ) -> Iterable[str]:
        """流式生成（SSE），逐段 yield 文本增量；不依赖第三方库。"""
        request = self._request(messages, stream=True)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[len("data:") :].strip()
                    if data == "[DONE]":
                        break
                    try:
                        payload = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    choices = payload.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        yield content
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:500]
            raise RuntimeError("LLM 流式接口返回 HTTP {}: {}".format(error.code, detail)) from error
        except urllib.error.URLError as error:
            raise RuntimeError("LLM 流式接口网络错误: {}".format(error.reason)) from error


def get_llm(mode: str = "mock", **kwargs) -> BaseLLM:
    """LLM 工厂：默认离线 mock；mode='openai' 时读取环境变量构造真实客户端。"""
    normalized = (mode or "mock").strip().lower()
    if normalized in ("mock", "offline", ""):
        return MockLLM()
    if normalized in ("openai", "api", "remote"):
        return OpenAICompatibleLLM(**kwargs)
    raise ValueError("未知 LLM 模式: {}，可选 mock/openai".format(mode))


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)
