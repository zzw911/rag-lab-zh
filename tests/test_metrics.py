"""评测指标测试：全部用手算结果校验。"""

from __future__ import annotations

import math

import pytest

from src.eval import (
    citation_accuracy,
    citation_precision,
    doc_ranking,
    faithfulness,
    gold_answer_coverage,
    keyword_hits,
    mrr,
    ndcg_at_k,
    recall_at_k,
    token_coverage,
)
from src.retriever import RetrievalResult
from tests.conftest import make_chunk


def _results(*doc_ids):
    return [
        RetrievalResult(chunk=make_chunk("c{}".format(index), "文本", doc_id=doc_id), idx=index, score=1.0 - index * 0.1)
        for index, doc_id in enumerate(doc_ids)
    ]


def test_doc_ranking_deduplicates_by_doc():
    hits = _results("a", "a", "b", "c", "b")
    assert doc_ranking(hits) == ["a", "b", "c"]


def test_recall_hand_computed():
    ranking = ["a", "b", "c"]
    gold = {"b"}
    assert recall_at_k(ranking, gold, 1) == 0.0
    assert recall_at_k(ranking, gold, 2) == 1.0
    assert recall_at_k(ranking, gold, 5) == 1.0
    assert recall_at_k([], gold, 3) == 0.0


def test_mrr_hand_computed():
    gold = {"b"}
    assert mrr(["a", "b", "c"], gold) == pytest.approx(0.5)
    assert mrr(["b", "a"], gold) == pytest.approx(1.0)
    assert mrr(["a", "c"], gold) == 0.0


def test_ndcg_single_gold_hand_computed():
    gold = {"b"}
    expected = 1.0 / math.log2(3)  # 命中位置为第 2 名
    assert ndcg_at_k(["a", "b", "c"], gold, 5) == pytest.approx(expected)
    assert ndcg_at_k(["b", "a"], gold, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["a", "c"], gold, 5) == 0.0


def test_ndcg_two_gold_hand_computed():
    gold = {"a", "b"}
    ranking = ["a", "x", "b"]
    dcg = 1.0 / math.log2(2) + 1.0 / math.log2(4)
    ideal = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(ranking, gold, 5) == pytest.approx(dcg / ideal)


def test_keyword_hits_and_rates():
    answer = "RAG 使用 BM25 做关键词检索。"
    hits = keyword_hits(answer, ["BM25", "向量", "RAG"])
    assert hits == [True, False, True]
    assert keyword_hits("", ["x"]) == [False]


def test_citation_metrics_hand_computed():
    cited = ["d1", "d2"]
    gold = {"d1"}
    assert citation_accuracy(cited, gold) == 1.0
    assert citation_accuracy(["d3"], gold) == 0.0
    assert citation_accuracy([], gold) == 0.0
    assert citation_precision(cited, gold) == pytest.approx(0.5)
    assert citation_precision(["d1", "d1"], gold) == pytest.approx(1.0)


def test_token_coverage_and_gold_answer_coverage():
    assert token_coverage("低秩分解", "使用低秩分解减少参数") == pytest.approx(1.0)
    assert token_coverage("低秩分解", "完全无关的文本") < 0.2
    # 标准答案覆盖：生成答案里包含标准答案的关键词
    coverage = gold_answer_coverage("权重分解为 BA，参数量下降。", "权重分解为 BA，参数量从 d×k 降到 r×(d+k)。")
    assert 0.0 < coverage < 1.0


def test_faithfulness_supported_and_unsupported():
    supported_chunk = make_chunk("c1", "BM25 使用词频与逆文档频率计算相关性。", doc_id="d1")
    unrelated_chunk = make_chunk("c2", "LoRA 使用低秩分解减少可训练参数。", doc_id="d2")
    contexts = [
        RetrievalResult(chunk=supported_chunk, idx=0, score=1.0),
        RetrievalResult(chunk=unrelated_chunk, idx=1, score=0.5),
    ]
    good = "BM25 使用词频与逆文档频率计算相关性。[1]"
    assert faithfulness(good, contexts) == pytest.approx(1.0)
    bad = "BM25 使用词频与逆文档频率计算相关性。[2]"
    assert faithfulness(bad, contexts) == pytest.approx(0.0)
    # 拒答不产生事实声明，视为 1.0；无引用则视为不可信
    assert faithfulness("资料不足，无法回答。", contexts) == pytest.approx(1.0)
    assert faithfulness("这是一个没有引用的答案。", contexts) == pytest.approx(0.0)
