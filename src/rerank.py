"""轻量重排。

默认使用启发式规则（零成本、可解释）：
- 融合分数归一化后的基础分；
- 查询词在标题/章节中的命中率；
- 查询词原文覆盖率；
- 查询词项在块内的邻近性（越集中越好）；
- 块长度惩罚（过短信息少、过长噪声多）。

另预留 LLMReranker 接入点：用任意 LLM 给「问题-资料」相关性打 0-10 分做精排，
离线 demo 默认不启用。
"""

from __future__ import annotations

import re
from typing import List, Sequence, Set

from .embedding import tokenize, tokenize_query
from .retriever import RetrievalResult


def _positions(text: str, tokens: Set[str], limit: int = 200) -> List[int]:
    """粗略统计查询词项在文本中出现的位置，用于邻近性打分。"""
    positions: List[int] = []
    for token in tokens:
        if not token or len(token) < 2:
            continue
        start = 0
        while len(positions) < limit:
            index = text.find(token, start)
            if index < 0:
                break
            positions.append(index)
            start = index + len(token)
    positions.sort()
    return positions


def _proximity_score(query_tokens: Set[str], text: str) -> float:
    # 英文 token 需要统一小写后再匹配（中文不受影响）。
    positions = _positions(text.lower(), query_tokens)
    if len(positions) < 2:
        return 0.0
    span = positions[-1] - positions[0]
    return 1.0 / (1.0 + span / 120.0)


def _length_factor(length: int, short: int = 100, long: int = 800) -> float:
    if length < short:
        return 0.85
    if length > long:
        return 0.9
    return 1.0


class HeuristicReranker:
    """可解释的启发式重排器。"""

    name = "heuristic"

    def __init__(
        self,
        base_weight: float = 0.5,
        title_weight: float = 0.2,
        coverage_weight: float = 0.2,
        proximity_weight: float = 0.1,
    ) -> None:
        total = base_weight + title_weight + coverage_weight + proximity_weight
        if abs(total - 1.0) > 1e-6:
            raise ValueError("重排权重之和必须为 1.0，当前为 {}".format(total))
        self.base_weight = base_weight
        self.title_weight = title_weight
        self.coverage_weight = coverage_weight
        self.proximity_weight = proximity_weight

    def rerank(self, query: str, results: Sequence[RetrievalResult], top_k: int = 5) -> List[RetrievalResult]:
        if not results:
            return []
        query_tokens = tokenize_query(query)
        query_set = set(query_tokens)
        if not query_set:
            return list(results)[:top_k]
        max_base = max(result.score for result in results) or 1.0

        ranked: List[RetrievalResult] = []
        for result in results:
            chunk = result.chunk
            base = result.score / max_base
            title_tokens = set(tokenize(chunk.title + " " + chunk.section))
            title_coverage = len(query_set & title_tokens) / len(query_set)
            body_tokens = set(tokenize(chunk.text))
            body_coverage = len(query_set & body_tokens) / len(query_set)
            proximity = _proximity_score(query_set, chunk.text)
            score = (
                self.base_weight * base
                + self.title_weight * title_coverage
                + self.coverage_weight * body_coverage
                + self.proximity_weight * proximity
            )
            result.rerank_score = score * _length_factor(len(chunk.text))
            ranked.append(result)

        ranked.sort(key=lambda item: (-item.rerank_score, item.idx))
        return ranked[: max(1, int(top_k))]


class LLMReranker:
    """LLM 重排接入点（可选，需要真实 LLM；离线 MockLLM 不具备可靠的打分能力）。"""

    name = "llm"

    PROMPT = (
        "请判断下面这段资料与问题的相关性，只输出 0 到 10 的一个数字，"
        "10 表示高度相关、能直接回答问题，0 表示完全无关。\n\n问题：{question}\n\n资料：{passage}\n\n分数："
    )

    def __init__(self, llm, max_chars: int = 800) -> None:
        self.llm = llm
        self.max_chars = max_chars

    def _score(self, question: str, passage: str) -> float:
        messages = [
            {"role": "system", "content": "你是一个严格的检索相关性评分器，只输出数字。"},
            {"role": "user", "content": self.PROMPT.format(question=question, passage=passage[: self.max_chars])},
        ]
        response = self.llm.generate(messages, question=question, contexts=None)
        match = re.search(r"\b(10|[0-9](?:\.[0-9])?)\b", response.text)
        if not match:
            return 0.0
        return max(0.0, min(10.0, float(match.group(1))))

    def rerank(self, query: str, results: Sequence[RetrievalResult], top_k: int = 5) -> List[RetrievalResult]:
        if not results:
            return []
        max_base = max(result.score for result in results) or 1.0
        for result in results:
            llm_score = self._score(query, result.chunk.text) / 10.0
            result.rerank_score = 0.3 * (result.score / max_base) + 0.7 * llm_score
        ranked = sorted(results, key=lambda item: (-item.rerank_score, item.idx))
        return ranked[: max(1, int(top_k))]
