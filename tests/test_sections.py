from scripts.eval_sections import evaluate, report, score


def test_same_document_can_have_wrong_section():
    metrics = score(["d:other", "e:target", "d:target"], {"d:target"})
    assert metrics == dict(doc1=True, section1=False, section3=True, all5=True, rank=3)


def test_all_sections_must_fit_inside_cutoff():
    hits = ["a:x", "a:x", "b:z", "c:z", "d:z", "e:y"]
    assert not score(hits, {"a:x", "e:y"})["all5"]
    assert score(hits, {"e:y"})["rank"] is None
    assert score([], {"a:x"})["rank"] is None


def test_labels_align_with_live_corpus():
    rows = evaluate()
    assert len(rows) == 42
    assert all(row["hybrid_rerank"]["section1"] <= row["hybrid_rerank"]["doc1"] for row in rows)
    assert "| q42 |" in report(rows)
