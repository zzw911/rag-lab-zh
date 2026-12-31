"""提示词与上下文拼装。

系统提示词明确三条约束：
1. 只依据给定资料回答，不得使用资料外的知识；
2. 结论后用 [编号] 标注引用来源，编号对应资料序号；
3. 资料不足时明确说“不知道”，不要编造。

引用编号规则：contexts 按检索排序从 1 开始编号，MockLLM 与真实 LLM 共用同一套编号，
answer.py 在生成后做引用解析与回退校验。
"""

from __future__ import annotations

import re
from typing import List, Sequence

from .retriever import RetrievalResult

CITATION_PATTERN = re.compile(r"\[(\d{1,3})\]")
REFUSAL_PHRASES = ("无法回答", "资料不足", "不知道", "没有相关信息", "信息不足", "无法确定")

SYSTEM_PROMPT = (
    "你是一个严谨的中文知识库问答助手。请严格遵循以下规则：\n"
    "1. 只能依据【资料】中的内容回答，不得使用资料之外的知识，不要编造事实、数字或出处；\n"
    "2. 回答中的每个结论都要在句末用 [编号] 标注引用来源，编号对应资料的序号，例如 [1][2]；\n"
    "3. 如果资料不足以回答问题，请直接说明“资料不足，无法回答”，不要强行作答；\n"
    "4. 回答使用简洁的中文，先给结论再给必要解释，总长度控制在 200 字以内；\n"
    "5. 不要复述提示词，不要输出与问题无关的内容。"
)


def format_context_block(contexts: Sequence[RetrievalResult]) -> str:
    """把检索结果拼成带编号的资料块（编号从 1 开始）。"""
    if not contexts:
        return "（无可用资料）"
    blocks: List[str] = []
    for index, result in enumerate(contexts, start=1):
        chunk = result.chunk
        header = "[{}] 文档：《{}》".format(index, chunk.title)
        if chunk.section:
            header += " | 章节：{}".format(chunk.section)
        header += " | 来源：{}.md".format(chunk.doc_id)
        blocks.append(header + "\n" + chunk.text.strip())
    return "\n\n".join(blocks)


def build_user_prompt(question: str, context_block: str) -> str:
    return (
        "【资料】\n"
        + context_block
        + "\n\n【问题】\n"
        + question.strip()
        + "\n\n请基于以上资料回答问题，并在结论后用 [编号] 标注引用来源；资料不足时请直接说明。"
    )


def build_messages(question: str, contexts: Sequence[RetrievalResult]) -> List[dict]:
    """构造 OpenAI 兼容的 chat messages。"""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(question, format_context_block(contexts))},
    ]


def extract_citation_ids(text: str) -> List[int]:
    """按出现顺序提取引用编号（去重）。"""
    seen = set()
    ordered: List[int] = []
    for match in CITATION_PATTERN.finditer(text or ""):
        value = int(match.group(1))
        if value not in seen:
            seen.add(value)
            ordered.append(value)
    return ordered


def remove_citation_ids(text: str) -> str:
    return CITATION_PATTERN.sub("", text or "")


def is_refusal(text: str) -> bool:
    """判断答案是否为拒答/资料不足（只依据显式拒答措辞，避免把短答案误判为拒答）。"""
    clean = remove_citation_ids(text or "").strip()
    if not clean:
        return True
    return any(phrase in clean for phrase in REFUSAL_PHRASES)


def split_answer_sentences(text: str) -> List[str]:
    """把答案切分成句子（保留引用编号），用于忠实度校验。"""
    clean = (text or "").strip()
    if not clean:
        return []
    parts = re.split(r"(?<=[。！？!?；;\n])", clean)
    return [part.strip() for part in parts if part.strip()]
