"""Compare heading-aware retrieval against (document, section) labels."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.answer import RAGPipeline

DATA = ROOT / "data" / "eval"
MODES = ("hybrid", "hybrid_rerank")


def section_key(chunk):
    return f"{chunk.doc_id}:{chunk.section}"


def score(keys, targets):
    docs = {target.split(":", 1)[0] for target in targets}
    return {
        "doc1": bool(keys and keys[0].split(":", 1)[0] in docs),
        "section1": bool(keys and keys[0] in targets),
        "section3": bool(targets.intersection(keys[:3])),
        "all5": targets.issubset(keys[:5]),
        "rank": next((i for i, key in enumerate(keys[:5], 1) if key in targets), None),
    }


def evaluate():
    pipe = RAGPipeline.build(corpus_dir=ROOT / "data" / "corpus", strategy="heading_aware")
    rows = [json.loads(line) for line in (DATA / "qa.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    labels = json.loads((DATA / "sections.json").read_text(encoding="utf-8"))
    if len(rows) != len(labels) or {row["id"] for row in rows} != set(labels):
        raise ValueError("Question IDs and section labels must match one-to-one")
    known = {section_key(chunk) for chunk in pipe.chunks}
    for row in rows:
        targets = set(labels[row["id"]])
        docs = set(row.get("gold_docs") or [row["gold_doc"]])
        if not targets <= known or {key.split(":", 1)[0] for key in targets} != docs:
            raise ValueError(f"Missing or inconsistent section label for {row['id']}")
        for mode in MODES:
            hits = pipe.retrieve(row["question"], top_k=5, mode=mode)
            row[mode] = score([section_key(hit.chunk) for hit in hits], targets)
    return rows


def report(rows):
    lines = [
        "# 章节检索逐题对照", "",
        "运行 python scripts/eval_sections.py 重新生成。前三条按命中任一标注章节计，前五条要求覆盖所有标注章节。", "",
        "| 方式 | 文档首位 | 章节首位 | 前三条任一章节 | 前五条全部章节 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for mode, title in zip(MODES, ("RRF", "RRF + 重排")):
        counts = [sum(row[mode][key] for row in rows) for key in ("doc1", "section1", "section3", "all5")]
        lines.append(f"| {title} | " + " | ".join(f"{n}/{len(rows)}" for n in counts) + " |")
    lines += ["", "下表记录首个匹配章节在前五条结果中的位置。横线表示未进入前五。", "",
              "| 编号 | 问题 | RRF | 重排后 |", "| --- | --- | ---: | ---: |"]
    for row in rows:
        ranks = [row[m]["rank"] or "—" for m in MODES]
        question = row["question"].replace("|", r"\|")
        lines.append(f"| {row['id']} | {question} | {ranks[0]} | {ranks[1]} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    result = report(evaluate())
    dest = ROOT / "results" / "sections.md"
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(result.encode("utf-8"))
    print("\n".join(result.splitlines()[:8]))
