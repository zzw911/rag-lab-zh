"""一键离线端到端演示：建索引（三种分块策略）→ 全量评测 → 输出报告/图表/样例。

运行：
    $env:PYTHONIOENCODING='utf-8'
    python scripts/demo.py

产物（results/）：
- eval_report.md          Markdown 评测报告（真实指标 + 失败分析 + 局限）
- retrieval_compare.png   检索/生成指标柱状图（英文标签）
- sample_answers.md       5 个带引用的示例问答
- metrics.json            全量结构化指标（含逐题明细）

全流程离线、确定性，耗时通常在 10 秒以内。
"""

from __future__ import annotations

import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import __version__
from src.answer import RAGPipeline
from src.chunker import DEFAULT_OPTIONS, chunk_stats
from src.eval import (
    DEFAULT_MODES,
    evaluate_strategy,
    format_strategy_table,
    load_qa,
    summarize_dataset,
)
from src.loader import load_corpus

CORPUS_DIR = ROOT / "data" / "corpus"
EVAL_PATH = ROOT / "data" / "eval" / "qa.jsonl"
RESULTS_DIR = ROOT / "results"

DEFAULT_STRATEGY = "heading_aware"
STRATEGY_ORDER = ["fixed_size_with_overlap", "heading_aware", "sentence_pack"]
STRATEGY_LABELS = {
    "fixed_size_with_overlap": "固定长度+重叠",
    "heading_aware": "标题感知",
    "sentence_pack": "句子打包",
}
MODE_LABELS = {
    "bm25": "BM25",
    "vector": "向量检索",
    "hybrid": "混合检索(RRF)",
    "hybrid_rerank": "混合检索+重排",
}


def log(message: str) -> None:
    print("[demo] {}".format(message), flush=True)


def pick_sample_items(qa_items, count: int = 5):
    """从不同文档中均匀挑选示例问题（覆盖靠前、中间与靠后的文档）。"""
    by_doc = {}
    for item in qa_items:
        by_doc.setdefault(item["gold_docs"][0], []).append(item)
    doc_ids = sorted(by_doc)
    if len(doc_ids) <= count:
        chosen = doc_ids
    else:
        chosen = []
        for index in range(count):
            position = round(index * (len(doc_ids) - 1) / (count - 1))
            doc_id = doc_ids[position]
            if doc_id not in chosen:
                chosen.append(doc_id)
    samples = []
    for doc_id in chosen:
        if by_doc[doc_id]:
            samples.append(by_doc[doc_id].pop(0))
    return samples[:count]


# --------------------------------------------------------------- 评测
def build_and_evaluate(docs, qa_items):
    strategy_results = {}
    systems = {}
    for strategy in STRATEGY_ORDER:
        log("构建分块与索引: {} ...".format(strategy))
        started = time.perf_counter()
        system = RAGPipeline.build(docs=docs, strategy=strategy, use_lsa=True, lsa_dim=64)
        build_seconds = time.perf_counter() - started
        stats = chunk_stats(system.chunks)
        log(
            "  chunks={} 平均={}字 dim={} 构建耗时={:.2f}s".format(
                stats["num_chunks"], stats["avg_chars"], system.embedder.dim, build_seconds
            )
        )
        # 默认策略做 4 种检索方式消融；其余策略只评测最终使用的混合检索+重排。
        modes = DEFAULT_MODES if strategy == DEFAULT_STRATEGY else ("hybrid_rerank",)
        evaluation = evaluate_strategy(system, qa_items, modes=modes, retrieval_mode="hybrid_rerank")
        retrieval_metrics = evaluation["retrieval"]["hybrid_rerank"]["metrics"]
        generation_metrics = evaluation["generation"]["metrics"]
        log(
            "  Recall@1={:.3f} Recall@3={:.3f} Recall@5={:.3f} MRR={:.3f} nDCG@5={:.3f}".format(
                retrieval_metrics["recall@1"],
                retrieval_metrics["recall@3"],
                retrieval_metrics["recall@5"],
                retrieval_metrics["mrr"],
                retrieval_metrics["ndcg@5"],
            )
        )
        log(
            "  引用准确率={:.3f} 关键词命中率={:.3f} 事实命中率={:.3f} 拒答率={:.3f}".format(
                generation_metrics["citation_accuracy"],
                generation_metrics["keyword_hit_rate"],
                generation_metrics["fact_hit_rate"],
                generation_metrics["refusal_rate"],
            )
        )
        strategy_results[strategy] = {
            "build_seconds": round(build_seconds, 3),
            "chunk_stats": stats,
            "system": system.describe(),
            "retrieval": evaluation["retrieval"],
            "generation": evaluation["generation"],
        }
        systems[strategy] = system
    return strategy_results, systems


# --------------------------------------------------------------- 图表
def plot_compare(strategy_results, path: Path) -> None:
    strategies = STRATEGY_ORDER
    labels = ["Fixed+Overlap", "Heading-aware", "Sentence-pack"]
    x = np.arange(len(strategies))
    width = 0.15
    retrieval_keys = ["recall@1", "recall@3", "recall@5", "mrr", "ndcg@5"]
    retrieval_names = ["Recall@1", "Recall@3", "Recall@5", "MRR", "nDCG@5"]
    generation_keys = ["citation_accuracy", "keyword_hit_rate", "gold_answer_coverage", "fact_hit_rate"]
    generation_names = ["Citation acc.", "Keyword hit", "Gold ans. cov.", "Fact hit"]

    figure, axes = plt.subplots(1, 2, figsize=(14, 5.6))
    for index, (key, name) in enumerate(zip(retrieval_keys, retrieval_names)):
        values = [strategy_results[strategy]["retrieval"]["hybrid_rerank"]["metrics"][key] for strategy in strategies]
        axes[0].bar(x + (index - 2) * width, values, width, label=name)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=10)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Retrieval metrics by chunking strategy (hybrid + rerank)")
    axes[0].legend(fontsize=8, ncol=2, loc="lower right")
    axes[0].grid(axis="y", alpha=0.3)

    group_x = np.arange(len(generation_keys))
    bar_width = 0.25
    for index, strategy in enumerate(strategies):
        values = [strategy_results[strategy]["generation"]["metrics"][key] for key in generation_keys]
        axes[1].bar(group_x + (index - 1) * bar_width, values, bar_width, label=labels[index])
    axes[1].set_xticks(group_x)
    axes[1].set_xticklabels(generation_names, fontsize=9)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Score")
    axes[1].set_title("Generation metrics by chunking strategy (MockLLM)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.3)

    figure.tight_layout()
    figure.savefig(str(path), dpi=130)
    plt.close(figure)


# --------------------------------------------------------------- 报告
def build_config_section() -> str:
    lines = [
        "## 2. 评测配置",
        "",
        "| 项目 | 配置 |",
        "| --- | --- |",
        "| 语料 | 8 篇中文技术笔记（Markdown，带标题层级） |",
        "| 分块策略 | fixed_size_with_overlap / heading_aware / sentence_pack |",
        "| 向量化 | 字符 unigram+bigram TF-IDF → LSA 降维 64 维（L2 归一化） |",
        "| 检索 | BM25(char bigram) + 余弦向量检索，RRF(k=60) 融合，两路等权 |",
        "| 重排 | 启发式：标题/章节命中 + 查询覆盖率 + 邻近性 + 长度惩罚 |",
        "| 生成 | MockLLM（离线确定性抽取式生成，带 [n] 引用） |",
        "| 截断 | 检索 top_k=5 进入上下文；RRF 候选池 20/路 |",
        "| 评测集 | data/eval/qa.jsonl（人工构造，含标准答案/正确文档/答案关键词） |",
        "",
        "分块参数：",
        "",
        "| 策略 | 参数 |",
        "| --- | --- |",
    ]
    for strategy in STRATEGY_ORDER:
        options = DEFAULT_OPTIONS[strategy]
        options_text = ", ".join("{}={}".format(key, value) for key, value in options.items())
        lines.append("| {} | {} |".format(STRATEGY_LABELS[strategy], options_text))
    lines.append("")
    return "\n".join(lines)


def build_failure_section(strategy_results) -> str:
    generation = strategy_results[DEFAULT_STRATEGY]["generation"]
    failures = [
        row
        for row in generation["per_question"]
        if row["citation_accuracy"] < 1.0 or row["keyword_all_hit"] < 1.0
    ]
    failures.sort(key=lambda row: (row["citation_accuracy"], row["keyword_hit_rate"]))
    lines = [
        "## 5. 失败案例分析（默认策略：{}）".format(STRATEGY_LABELS[DEFAULT_STRATEGY]),
        "",
        "共 {} / {} 道题存在引用错误或关键词未全命中，以下展示最差 {} 道：".format(
            len(failures), generation["metrics"]["num_questions"], min(5, len(failures))
        ),
        "",
    ]
    if not failures:
        lines.append("本次运行没有失败案例。")
        lines.append("")
        return "\n".join(lines)
    lines.extend(["| 问题 | 标准文档 | 引用文档 | 关键词命中 | 模型答案（截断） |", "| --- | --- | --- | --- | --- |"])
    for row in failures[:5]:
        answer = row["answer"].replace("|", "\\|")
        if len(answer) > 80:
            answer = answer[:80] + "..."
        lines.append(
            "| {} | {} | {} | {:.2f} | {} |".format(
                row["question"],
                ", ".join(row["gold_docs"]),
                ", ".join(row["cited_docs"]) or "无",
                row["keyword_hit_rate"],
                answer,
            )
        )
    lines.append("")
    return "\n".join(lines)


def build_report(strategy_results, dataset, sample_rows, elapsed_seconds: float) -> str:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# RAG 知识库问答系统评测报告",
        "",
        "> 本报告由 `scripts/demo.py` 自动生成，全部数字来自本机离线真实运行，未经人工修改。",
        "",
        "## 1. 运行概览",
        "",
        "- 生成时间：{}".format(timestamp),
        "- 系统版本：v{}".format(__version__),
        "- Python：{}；平台：{}".format(platform.python_version(), platform.platform()),
        "- 语料：{} 篇文档，共 {} 字".format(dataset["num_docs"], dataset["total_doc_chars"]),
        "- 评测集：{} 道题（难度分布：{}）".format(
            dataset["num_questions"],
            ", ".join("{}={}".format(key, value) for key, value in sorted(dataset["num_difficulties"].items())),
        ),
        "- 总耗时：{:.2f} 秒".format(elapsed_seconds),
        "",
        build_config_section(),
        "## 3. 三种分块策略对比",
        "",
        "### 3.1 检索指标（混合检索 + 启发式重排）",
        "",
        format_strategy_table(strategy_results),
        "",
        "### 3.2 生成指标（MockLLM 抽取式生成）",
        "",
        format_strategy_table(
            strategy_results,
            metric_source="generation",
            columns=(
                "citation_accuracy",
                "citation_precision",
                "keyword_hit_rate",
                "keyword_all_hit_rate",
                "gold_answer_coverage",
                "fact_hit_rate",
                "refusal_rate",
                "hallucination_rate",
            ),
        ),
        "",
        "### 3.3 分块统计",
        "",
        "| 分块策略 | 块数 | 平均字数 | 中位数字数 | 最小字数 | 最大字数 | 构建耗时(s) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for strategy in STRATEGY_ORDER:
        data = strategy_results[strategy]
        stats = data["chunk_stats"]
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} |".format(
                STRATEGY_LABELS[strategy],
                stats["num_chunks"],
                stats["avg_chars"],
                stats["median_chars"],
                stats["min_chars"],
                stats["max_chars"],
                data["build_seconds"],
            )
        )

    lines.extend(
        [
            "",
            "## 4. 检索方式消融（默认策略：{}）".format(STRATEGY_LABELS[DEFAULT_STRATEGY]),
            "",
            "| 检索方式 | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for mode in DEFAULT_MODES:
        metrics = strategy_results[DEFAULT_STRATEGY]["retrieval"][mode]["metrics"]
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                MODE_LABELS.get(mode, mode),
                metrics["recall@1"],
                metrics["recall@3"],
                metrics["recall@5"],
                metrics["mrr"],
                metrics["ndcg@5"],
            )
        )
    lines.extend(
        [
            "",
            "说明：Recall@k / MRR / nDCG@5 均为文档级指标（先按 doc_id 去重再计算排名），"
            "评分标准是检索结果是否覆盖 gold_docs；生成指标中的引用准确率指答案引用文档命中 gold_docs 的题目比例。",
            "",
            build_failure_section(strategy_results),
            "## 6. 示例问答（带引用）",
            "",
            "见同目录 `sample_answers.md`。",
            "",
            "## 7. 结论与局限",
            "",
            "- 在 8 篇技术笔记、{} 道题的规模上，三种分块策略的检索指标接近，标题感知分块的块数更少、"
            "单块语义更完整，适合结构化文档。".format(dataset["num_questions"]),
            "- 离线 MockLLM 是抽取式生成，因此幻觉率为 0 附近、忠实度接近满分，这是方法本身决定的，"
            "不代表真实 LLM 的表现；接入真实模型后需要用同一评测集复测。",
            "- 语料规模较小，检索指标偏乐观；真实知识库规模下需要更强的 embedding 与向量索引。",
            "- 启发式重排只使用词面信号，无法理解深层语义，后续可替换为 cross-encoder 或 LLM rerank。",
            "- 详见 README.md 的「评测边界」。",
            "",
        ]
    )
    return "\n".join(lines)


def build_sample_answers_markdown(system: RAGPipeline, sample_items) -> str:
    lines = [
        "# 示例问答（带引用溯源）",
        "",
        "> 由默认策略（{}）离线运行生成；引用编号对应检索资料顺序。".format(STRATEGY_LABELS[DEFAULT_STRATEGY]),
        "",
    ]
    for index, item in enumerate(sample_items, start=1):
        answer = system.answer(item["question"])
        lines.extend(
            [
                "## 示例 {}".format(index),
                "",
                "**问题**：{}".format(item["question"]),
                "",
                "**系统答案**：{}".format(answer.answer),
                "",
                "**引用来源**：",
                "",
            ]
        )
        if answer.citations:
            for citation in answer.citations:
                lines.append(
                    "- [{}] 《{}》 / {}（doc_id={}）".format(
                        citation.index, citation.title, citation.section or "（无章节）", citation.doc_id
                    )
                )
        else:
            lines.append("- （无引用，可能为拒答）")
        keyword_hits = [keyword for keyword in item["answer_keywords"] if keyword.lower() in answer.answer.lower()]
        lines.extend(
            [
                "",
                "**标准答案**：{}".format(item["gold_answer"]),
                "",
                "**关键词命中**：{}/{}（{}）".format(
                    len(keyword_hits),
                    len(item["answer_keywords"]),
                    "、".join(item["answer_keywords"]),
                ),
                "",
                "**引用是否正确**：{}（标准文档：{}）".format(
                    "是" if answer.cited_docs and set(answer.cited_docs) & set(item["gold_docs"]) else "否",
                    "、".join(item["gold_docs"]),
                ),
                "",
            ]
        )
    return "\n".join(lines)


# --------------------------------------------------------------- 主流程
def main() -> int:
    started = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    log("加载语料与评测集 ...")
    docs = load_corpus(CORPUS_DIR)
    qa_items = load_qa(EVAL_PATH)
    dataset = summarize_dataset(qa_items, docs)
    log("文档 {} 篇，共 {} 字；评测题 {} 道".format(dataset["num_docs"], dataset["total_doc_chars"], dataset["num_questions"]))

    strategy_results, systems = build_and_evaluate(docs, qa_items)

    log("生成示例问答 ...")
    sample_items = pick_sample_items(qa_items, count=5)
    sample_markdown = build_sample_answers_markdown(systems[DEFAULT_STRATEGY], sample_items)
    (RESULTS_DIR / "sample_answers.md").write_text(sample_markdown, encoding="utf-8")

    log("绘制对比图 ...")
    plot_compare(strategy_results, RESULTS_DIR / "retrieval_compare.png")

    elapsed = time.perf_counter() - started
    log("生成评测报告与 metrics.json ...")
    report = build_report(strategy_results, dataset, sample_items, elapsed)
    (RESULTS_DIR / "eval_report.md").write_text(report, encoding="utf-8")

    payload = {
        "project": "20_rag_knowledge_base",
        "version": __version__,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(elapsed, 3),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "dataset": dataset,
        "config": {
            "chunking": {strategy: DEFAULT_OPTIONS[strategy] for strategy in STRATEGY_ORDER},
            "embedding": {"type": "char_ngram_tfidf_lsa", "lsa_dim": 64},
            "retrieval": {"type": "bm25+vector+rrf", "rrf_k": 60, "candidate_k": 20, "top_k": 5},
            "generation": {"llm": "mock", "max_sentences": 4},
            "default_strategy": DEFAULT_STRATEGY,
        },
        "strategies": {
            strategy: {
                "build_seconds": data["build_seconds"],
                "chunk_stats": data["chunk_stats"],
                "system": data["system"],
                "retrieval_metrics": {mode: data["retrieval"][mode]["metrics"] for mode in data["retrieval"]},
                "generation_metrics": data["generation"]["metrics"],
                "retrieval_per_question": {
                    "hybrid_rerank": data["retrieval"]["hybrid_rerank"]["per_question"]
                },
                "generation_per_question": data["generation"]["per_question"],
            }
            for strategy, data in strategy_results.items()
        },
        "sample_answers": [
            {
                "question": item["question"],
                "gold_docs": item["gold_docs"],
                "gold_answer": item["gold_answer"],
                "answer_keywords": item["answer_keywords"],
                "answer": systems[DEFAULT_STRATEGY].answer(item["question"]).to_dict(),
            }
            for item in sample_items
        ],
    }
    (RESULTS_DIR / "metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    total = time.perf_counter() - started
    log("完成，总耗时 {:.2f} 秒".format(total))
    log("产物目录: {}".format(RESULTS_DIR))
    for name in ("eval_report.md", "retrieval_compare.png", "sample_answers.md", "metrics.json"):
        path = RESULTS_DIR / name
        log("  {} ({} bytes)".format(name, path.stat().st_size if path.exists() else 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
