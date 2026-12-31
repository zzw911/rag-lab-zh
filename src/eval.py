"""RAG 评测：检索指标 + 生成指标 + 分块策略对比表。

检索指标（文档级，按 doc_id 去重后计算）：
- Recall@k：前 k 个结果是否覆盖任一正确文档；
- MRR：第一个正确文档排名的倒数；
- nDCG@5：按位置折损的排序质量指标。

生成指标：
- 引用准确率 citation_accuracy：答案引用文档是否命中 gold_docs；
- 引用精确率 citation_precision：引用文档中属于 gold_docs 的比例；
- 关键词命中率 keyword_hit_rate / 全命中率 keyword_all_hit_rate；
- 标准答案覆盖率 gold_answer_coverage 与事实命中 fact_hit；
- 拒答率 refusal_rate、忠实度 faithfulness、幻觉率 hallucination_rate；
- 引用回退率 citation_fallback_rate 与平均延迟。

所有指标均为 0~1 的小数（延迟除外），便于横向比较。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

from .answer import RAGAnswer, RAGPipeline
from .embedding import tokenize
from .prompt import CITATION_PATTERN, is_refusal, remove_citation_ids
from .retriever import RetrievalResult

DEFAULT_MODES = ("bm25", "vector", "hybrid", "hybrid_rerank")
DEFAULT_RETRIEVAL_COLUMNS = ("recall@1", "recall@3", "recall@5", "mrr", "ndcg@5")
DEFAULT_GENERATION_COLUMNS = (
    "citation_accuracy",
    "keyword_hit_rate",
    "gold_answer_coverage",
    "refusal_rate",
    "hallucination_rate",
)
FACT_HIT_THRESHOLD = 0.6
FAITHFULNESS_THRESHOLD = 0.6


# --------------------------------------------------------------- QA 数据
def load_qa(path: Path) -> List[Dict]:
    """读取 jsonl 评测集并做字段校验。"""
    path = Path(path)
    items: List[Dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError("qa.jsonl 第 {} 行不是合法 JSON: {}".format(line_number, error)) from error
            gold_docs = data.get("gold_docs") or ([data["gold_doc"]] if data.get("gold_doc") else [])
            if not data.get("question") or not gold_docs:
                raise ValueError("qa.jsonl 第 {} 行缺少 question 或 gold_doc".format(line_number))
            if not data.get("gold_answer"):
                raise ValueError("qa.jsonl 第 {} 行缺少 gold_answer".format(line_number))
            if not data.get("answer_keywords"):
                raise ValueError("qa.jsonl 第 {} 行缺少 answer_keywords".format(line_number))
            items.append(
                {
                    "id": data.get("id", "q{:03d}".format(line_number)),
                    "question": str(data["question"]).strip(),
                    "gold_answer": str(data["gold_answer"]).strip(),
                    "gold_docs": sorted({str(doc) for doc in gold_docs}),
                    "answer_keywords": [str(keyword) for keyword in data["answer_keywords"]],
                    "difficulty": data.get("difficulty", "medium"),
                }
            )
    if not items:
        raise ValueError("评测集为空: {}".format(path))
    return items


# ------------------------------------------------------------ 检索指标
def doc_ranking(results: Sequence[RetrievalResult]) -> List[str]:
    """把 chunk 级结果按 doc_id 去重成文档级排名。"""
    seen: Set[str] = set()
    ranking: List[str] = []
    for result in results:
        doc_id = result.chunk.doc_id
        if doc_id not in seen:
            seen.add(doc_id)
            ranking.append(doc_id)
    return ranking


def recall_at_k(ranking: Sequence[str], gold_docs: Set[str], k: int) -> float:
    if not gold_docs:
        return 0.0
    return 1.0 if any(doc in gold_docs for doc in ranking[:k]) else 0.0


def mrr(ranking: Sequence[str], gold_docs: Set[str]) -> float:
    for position, doc in enumerate(ranking, start=1):
        if doc in gold_docs:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranking: Sequence[str], gold_docs: Set[str], k: int = 5) -> float:
    """文档级二值相关的 nDCG@k。"""
    if not gold_docs:
        return 0.0
    dcg = 0.0
    for position, doc in enumerate(ranking[:k], start=1):
        if doc in gold_docs:
            dcg += 1.0 / math.log2(position + 1)
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, min(len(gold_docs), k) + 1))
    return dcg / ideal if ideal > 0 else 0.0


# ------------------------------------------------------------ 生成指标
def keyword_hits(answer: str, keywords: Sequence[str]) -> List[bool]:
    text = (answer or "").lower()
    return [keyword.lower() in text for keyword in keywords]


def citation_accuracy(cited_docs: Sequence[str], gold_docs: Set[str]) -> float:
    if not cited_docs:
        return 0.0
    return 1.0 if set(cited_docs) & gold_docs else 0.0


def citation_precision(cited_docs: Sequence[str], gold_docs: Set[str]) -> float:
    unique_cited = set(cited_docs)
    if not unique_cited:
        return 0.0
    return len(unique_cited & gold_docs) / len(unique_cited)


def token_coverage(source: str, target: str) -> float:
    """source 的字符 n-gram 词项有多大比例出现在 target 中（0~1）。"""
    source_tokens = set(tokenize(source or ""))
    if not source_tokens:
        return 1.0
    target_tokens = set(tokenize(target or ""))
    return len(source_tokens & target_tokens) / len(source_tokens)


def gold_answer_coverage(answer: str, gold_answer: str) -> float:
    return token_coverage(gold_answer, answer)


def faithfulness(answer: str, contexts: Sequence[RetrievalResult], threshold: float = FAITHFULNESS_THRESHOLD) -> float:
    """答案中每个“引用声明”能被对应资料支持的比例；拒答视为 1.0。

    以引用编号为锚点切分声明：两个 [n] 之间的文本视为该 [n] 支撑的声明。
    声明内容（去掉编号后）的字符 n-gram 有至少 threshold 比例出现在被引用资料中，
    才认为这条声明有依据（抽取式 MockLLM 应接近 1.0）。
    """
    if is_refusal(answer):
        return 1.0
    matches = list(CITATION_PATTERN.finditer(answer or ""))
    if not matches:
        return 0.0
    supported = 0
    total = 0
    previous_end = 0
    for match in matches:
        claim = answer[previous_end : match.start()].strip()
        previous_end = match.end()
        cited_index = int(match.group(1))
        if not claim:
            continue
        clean_claim = remove_citation_ids(claim).strip()
        if len(clean_claim) < 6:
            continue
        total += 1
        if not 1 <= cited_index <= len(contexts):
            continue
        context_text = contexts[cited_index - 1].chunk.text
        if token_coverage(clean_claim, context_text) >= threshold:
            supported += 1
    return supported / total if total else 1.0


# --------------------------------------------------------------- 评测器
def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate(rows: Sequence[Dict], keys: Sequence[str], prefix: str = "") -> Dict[str, float]:
    aggregate: Dict[str, float] = {}
    for key in keys:
        aggregate[prefix + key] = round(_mean([float(row[key]) for row in rows]), 4)
        aggregate["num_" + prefix + key] = len(rows)
    return aggregate


def evaluate_retrieval(
    system: RAGPipeline,
    qa_items: Sequence[Dict],
    mode: str = "hybrid_rerank",
    top_k: int = 5,
    k_values: Sequence[int] = (1, 3, 5),
) -> Dict:
    """评测一种检索方式：返回指标均值与逐题明细。"""
    per_question: List[Dict] = []
    for item in qa_items:
        results = system.retrieve(item["question"], top_k=top_k, mode=mode)
        ranking = doc_ranking(results)
        gold_docs = set(item["gold_docs"])
        row = {
            "id": item["id"],
            "question": item["question"],
            "gold_docs": sorted(gold_docs),
            "retrieved_docs": ranking,
            "retrieved": [
                {
                    "doc_id": result.chunk.doc_id,
                    "chunk_id": result.chunk.chunk_id,
                    "section": result.chunk.section,
                    "score": round(float(result.score), 6),
                    "ranks": dict(result.ranks),
                    "rerank_score": round(float(result.rerank_score), 6),
                }
                for result in results
            ],
            "mrr": mrr(ranking, gold_docs),
            "ndcg@5": ndcg_at_k(ranking, gold_docs, 5),
        }
        for k in k_values:
            row["recall@{}".format(k)] = recall_at_k(ranking, gold_docs, k)
        per_question.append(row)

    metric_keys = ["recall@{}".format(k) for k in k_values] + ["mrr", "ndcg@5"]
    metrics = {key: round(_mean([row[key] for row in per_question]), 4) for key in metric_keys}
    metrics["hit_rate"] = round(metrics.get("recall@{}".format(max(k_values)), 0.0), 4)
    return {"mode": mode, "top_k": top_k, "num_questions": len(per_question), "metrics": metrics, "per_question": per_question}


def evaluate_generation(
    system: RAGPipeline,
    qa_items: Sequence[Dict],
    top_k: int = 5,
    mode: str = "hybrid_rerank",
) -> Dict:
    """端到端生成评测：引用、关键词、事实、拒答与幻觉。"""
    per_question: List[Dict] = []
    for item in qa_items:
        answer: RAGAnswer = system.answer(item["question"], mode=mode, top_k=top_k)
        hits = keyword_hits(answer.answer, item["answer_keywords"])
        cited_docs = answer.cited_docs
        gold_docs = set(item["gold_docs"])
        coverage = gold_answer_coverage(answer.answer, item["gold_answer"])
        row = {
            "id": item["id"],
            "question": item["question"],
            "gold_docs": sorted(gold_docs),
            "gold_answer": item["gold_answer"],
            "answer": answer.answer,
            "cited_docs": cited_docs,
            "cited_sections": [citation.section for citation in answer.citations],
            "citation_accuracy": citation_accuracy(cited_docs, gold_docs),
            "citation_precision": round(citation_precision(cited_docs, gold_docs), 4),
            "keyword_hit_rate": round(_mean([1.0 if hit else 0.0 for hit in hits]), 4),
            "keyword_all_hit": 1.0 if all(hits) else 0.0,
            "gold_answer_coverage": round(coverage, 4),
            "fact_hit": 1.0 if coverage >= FACT_HIT_THRESHOLD else 0.0,
            "refused": 1.0 if is_refusal(answer.answer) else 0.0,
            "faithfulness": round(faithfulness(answer.answer, answer.contexts), 4),
            "hallucination_rate": round(1.0 - faithfulness(answer.answer, answer.contexts), 4),
            "answer_chars": len(answer.answer),
            "citation_fallback": 1.0 if answer.citation_fallback else 0.0,
            "latency_ms": round(answer.total_ms, 3),
            "provider": answer.provider,
        }
        per_question.append(row)

    keys = (
        "citation_accuracy",
        "citation_precision",
        "keyword_hit_rate",
        "keyword_all_hit",
        "gold_answer_coverage",
        "fact_hit",
        "refused",
        "faithfulness",
        "hallucination_rate",
        "citation_fallback",
        "answer_chars",
        "latency_ms",
    )
    metrics: Dict[str, float] = {
        "num_questions": len(per_question),
        "citation_accuracy": round(_mean([row["citation_accuracy"] for row in per_question]), 4),
        "citation_precision": round(_mean([row["citation_precision"] for row in per_question]), 4),
        "keyword_hit_rate": round(_mean([row["keyword_hit_rate"] for row in per_question]), 4),
        "keyword_all_hit_rate": round(_mean([row["keyword_all_hit"] for row in per_question]), 4),
        "gold_answer_coverage": round(_mean([row["gold_answer_coverage"] for row in per_question]), 4),
        "fact_hit_rate": round(_mean([row["fact_hit"] for row in per_question]), 4),
        "refusal_rate": round(_mean([row["refused"] for row in per_question]), 4),
        "faithfulness": round(_mean([row["faithfulness"] for row in per_question]), 4),
        "hallucination_rate": round(_mean([row["hallucination_rate"] for row in per_question]), 4),
        "citation_fallback_rate": round(_mean([row["citation_fallback"] for row in per_question]), 4),
        "avg_answer_chars": round(_mean([row["answer_chars"] for row in per_question]), 1),
        "avg_latency_ms": round(_mean([row["latency_ms"] for row in per_question]), 2),
    }
    return {"mode": mode, "top_k": top_k, "metrics": metrics, "per_question": per_question}


def evaluate_strategy(
    system: RAGPipeline,
    qa_items: Sequence[Dict],
    modes: Sequence[str] = DEFAULT_MODES,
    retrieval_mode: str = "hybrid_rerank",
    top_k: int = 5,
) -> Dict:
    """对单个分块策略做完整评测：多种检索方式 + 端到端生成。"""
    retrieval: Dict[str, Dict] = {}
    for mode in modes:
        retrieval[mode] = evaluate_retrieval(system, qa_items, mode=mode, top_k=top_k)
    generation = evaluate_generation(system, qa_items, top_k=top_k, mode=retrieval_mode)
    return {"retrieval": retrieval, "generation": generation}


# ------------------------------------------------------- Markdown 表格
def _format_value(value) -> str:
    if isinstance(value, float):
        return "{:.4f}".format(value)
    return str(value)


def format_strategy_table(
    strategy_results: Dict[str, Dict],
    metric_source: str = "retrieval",
    columns: Optional[Sequence[str]] = None,
    mode: str = "hybrid_rerank",
    strategy_labels: Optional[Dict[str, str]] = None,
) -> str:
    """生成分块策略对比 Markdown 表格。

    strategy_results: {strategy: {"retrieval": {mode: {...,"metrics":...}},
                                  "generation": {"metrics":...}, "chunk_stats": ...}}
    metric_source: "retrieval" 或 "generation"
    """
    if metric_source == "retrieval":
        columns = list(columns or DEFAULT_RETRIEVAL_COLUMNS)
        values = {
            strategy: data["retrieval"][mode]["metrics"]
            for strategy, data in strategy_results.items()
            if mode in data.get("retrieval", {})
        }
    elif metric_source == "generation":
        columns = list(columns or DEFAULT_GENERATION_COLUMNS)
        values = {strategy: data["generation"]["metrics"] for strategy, data in strategy_results.items()}
    else:
        raise ValueError("metric_source 只支持 retrieval/generation")

    labels = strategy_labels or {}
    header = "| 分块策略 | chunks | " + " | ".join(columns) + " |"
    separator = "|" + "---|" * (len(columns) + 2)
    lines = [header, separator]
    for strategy, metrics in values.items():
        chunk_count = strategy_results[strategy].get("chunk_stats", {}).get("num_chunks", "-")
        label = labels.get(strategy, strategy)
        cells = " | ".join(_format_value(metrics.get(column, "-")) for column in columns)
        lines.append("| {} | {} | {} |".format(label, chunk_count, cells))
    return "\n".join(lines)


def summarize_dataset(qa_items: Sequence[Dict], docs: Sequence) -> Dict:
    """评测集与语料概览。"""
    difficulties: Dict[str, int] = {}
    for item in qa_items:
        difficulties[item.get("difficulty", "medium")] = difficulties.get(item.get("difficulty", "medium"), 0) + 1
    return {
        "num_docs": len(docs),
        "num_questions": len(qa_items),
        "num_difficulties": difficulties,
        "doc_ids": [doc.doc_id for doc in docs],
        "total_doc_chars": sum(doc.char_len for doc in docs),
        "avg_question_chars": round(_mean([len(item["question"]) for item in qa_items]), 1),
    }
