"""命令行问答：单次提问或交互式 REPL。

用法：
    python scripts/ask.py "KV Cache 为什么能加速推理？"
    python scripts/ask.py          # 进入 REPL
    python scripts/ask.py --strategy sentence_pack "RRF 是什么？"

说明：默认离线运行 MockLLM（抽取式、带引用），不会访问网络。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.answer import RAGPipeline, RAGAnswer
from src.chunker import STRATEGIES

CORPUS_DIR = ROOT / "data" / "corpus"

HELP_TEXT = """\
命令：
  /help      显示帮助
  /sources   显示上一条答案的检索上下文与引用详情
  /quit      退出 REPL
提示：默认使用 heading_aware 分块 + 混合检索 + 启发式重排 + 离线 MockLLM。
"""


def configure_stdout() -> None:
    """尽量让 Windows 控制台按 UTF-8 输出中文。"""
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


def format_citations(answer: RAGAnswer) -> str:
    if not answer.citations:
        return "（无引用：可能是拒答，或引用校验后回退失败）"
    lines = []
    for citation in answer.citations:
        lines.append(
            "  [{}] 《{}》 / {}（doc_id={}）".format(
                citation.index,
                citation.title,
                citation.section or "无章节",
                citation.doc_id,
            )
        )
    return "\n".join(lines)


def format_contexts(answer: RAGAnswer) -> str:
    lines = ["检索上下文（top {}）:".format(len(answer.contexts))]
    for rank, result in enumerate(answer.contexts, start=1):
        chunk = result.chunk
        lines.append(
            "  {}. {} / {} | score={:.4f} rerank={:.4f} ranks={}".format(
                rank,
                chunk.doc_id,
                chunk.section or "-",
                result.score,
                result.rerank_score,
                result.ranks,
            )
        )
    return "\n".join(lines)


def print_answer(system: RAGPipeline, question: str, show_retrieval: bool = False) -> RAGAnswer:
    answer = system.answer(question)
    print("\n回答：{}".format(answer.answer))
    print("\n引用来源：\n{}".format(format_citations(answer)))
    print(
        "\n耗时：检索 {:.1f} ms / 生成 {:.1f} ms / 总计 {:.1f} ms".format(
            answer.retrieval_ms, answer.generation_ms, answer.total_ms
        )
    )
    if answer.citation_fallback:
        print("提示：答案没有有效引用，已自动回退到最相关资料 [1]。")
    if show_retrieval:
        print("\n{}".format(format_contexts(answer)))
    return answer


def main(argv=None) -> int:
    configure_stdout()
    parser = argparse.ArgumentParser(description="RAG 知识库问答 CLI（离线可运行）")
    parser.add_argument("question", nargs="*", help="要提问的问题；不传则进入交互式 REPL")
    parser.add_argument(
        "--strategy",
        default="heading_aware",
        choices=list(STRATEGIES),
        help="分块策略（默认 heading_aware）",
    )
    parser.add_argument("--no-rerank", action="store_true", help="关闭启发式重排，仅用 RRF 混合检索")
    parser.add_argument("--show-retrieval", action="store_true", help="打印检索上下文详情")
    parser.add_argument(
        "--llm",
        default="mock",
        choices=["mock", "openai"],
        help="生成器：mock=离线抽取式（默认）；openai=OpenAI 兼容接口（需环境变量配置）",
    )
    args = parser.parse_args(argv)

    print("正在构建知识库索引 ...", flush=True)
    system = RAGPipeline.build(
        corpus_dir=CORPUS_DIR,
        strategy=args.strategy,
        use_lsa=True,
        use_rerank=not args.no_rerank,
    )
    if args.llm == "openai":
        from src.llm import get_llm

        try:
            system.llm = get_llm("openai")
            print("已接入真实 LLM：{}".format(system.llm.provider_name))
        except RuntimeError as error:
            print("真实 LLM 不可用（{}），已回退离线 MockLLM。".format(error))
    print(
        "知识库就绪：{} 篇文档 / {} 个块 / 向量维度 {} / 生成器 {}".format(
            len({chunk.doc_id for chunk in system.chunks}),
            len(system.chunks),
            system.embedder.dim,
            system.llm.name,
        )
    )

    if args.question:
        print_answer(system, " ".join(args.question), show_retrieval=args.show_retrieval)
        return 0

    print("\n输入问题后回车提问。" + HELP_TEXT)
    last_answer = None
    while True:
        try:
            line = input("\n问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return 0
        if not line:
            continue
        if line in ("/quit", "/exit", "/q", "quit", "exit"):
            print("再见。")
            return 0
        if line == "/help":
            print(HELP_TEXT)
            continue
        if line == "/sources":
            if last_answer is None:
                print("还没有提问过。")
            else:
                print(format_contexts(last_answer))
                print(format_citations(last_answer))
            continue
        last_answer = print_answer(system, line, show_retrieval=args.show_retrieval)


if __name__ == "__main__":
    sys.exit(main())
