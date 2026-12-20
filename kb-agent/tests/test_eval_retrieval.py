import pytest

from eval.eval_retrieval import calibrate, calibration_markdown, errors_at, evaluate
from kb.indexer import index_vault
from kb.store import Hit


class FakeStore:
    def __init__(self, results):
        self.results = results

    def search(self, query, k=4, tag=None):
        return [Hit(path=p, title=p, heading="h", text="", distance=d) for p, d in self.results[query]]


def test_mrr_for_ranks_one_three_and_none():
    store = FakeStore({
        "q1": [("a", 0.1), ("x", 0.2)],
        "q2": [("x", 0.1), ("y", 0.2), ("b", 0.3)],
        "q3": [("x", 0.1), ("y", 0.2)],
    })
    cases = [{"query": "q1", "expected": ["a"]}, {"query": "q2", "expected": ["b"]},
             {"query": "q3", "expected": ["c"]}]
    report = evaluate(store, cases, k=4, max_distance=0.5)
    assert report["mrr"] == pytest.approx(0.444, abs=0.001)
    assert report["hit_at_k"] == pytest.approx(0.667, abs=0.001)
    assert [r["rank"] for r in report["rows"]] == [1, 3, None]
    assert report["rows"][1]["correct_distance"] == 0.3


def test_any_of_several_expected_notes_counts():
    store = FakeStore({"q": [("x", 0.1), ("b", 0.2)]})
    report = evaluate(store, [{"query": "q", "expected": ["a", "b"]}], 4, 0.5)
    assert report["rows"][0]["rank"] == 2


def test_out_of_scope_queries_are_excluded_from_metrics_and_counted_as_false_accepts():
    store = FakeStore({"in": [("a", 0.1)], "out1": [("z", 0.3)], "out2": [("z", 0.8)]})
    cases = [{"query": "in", "expected": ["a"]}, {"query": "out1", "expected": []},
             {"query": "out2", "expected": []}]
    report = evaluate(store, cases, 4, max_distance=0.5)
    assert report["mrr"] == 1.0 and report["hit_at_k"] == 1.0
    assert report["out_of_scope_accepted"] == 1
    assert [r["kind"] for r in report["rows"]] == ["in", "out", "out"]


def rows(inside, outside, missed=0):
    data = [{"kind": "in", "correct_distance": d} for d in inside]
    data += [{"kind": "in", "correct_distance": None} for _ in range(missed)]
    data += [{"kind": "out", "best_distance": d} for d in outside]
    return data


def test_calibration_with_separable_ranges_picks_the_midpoint():
    result = calibrate(rows([0.2, 0.3, 0.35], [0.55, 0.7]))
    assert result["separable"] and result["in_max"] == 0.35 and result["out_min"] == 0.55
    assert result["gap"] == pytest.approx(0.2) and result["recommended"] == 0.45


def test_calibration_with_overlap_minimizes_total_errors():
    result = calibrate(rows([0.2, 0.3, 0.5], [0.4, 0.6, 0.7]))
    assert not result["separable"]
    best = min(s["errors"] for s in result["sweep"])
    chosen = [s for s in result["sweep"] if s["threshold"] == result["recommended"]]
    assert chosen and chosen[0]["errors"] == best == 1


def test_calibration_counts_missed_results_as_false_rejects():
    result = calibrate(rows([0.2], [0.6], missed=2))
    assert all(s["false_rejects"] >= 2 for s in result["sweep"])


def test_calibration_without_data_is_empty():
    result = calibrate(rows([0.2], []))
    assert result["recommended"] is None and result["sweep"] == []


def test_errors_at_threshold():
    data = rows([0.2, 0.5], [0.4, 0.8], missed=1)
    assert errors_at(data, 0.45) == {"threshold": 0.45, "false_rejects": 2, "false_accepts": 1}


def test_markdown_lists_every_query_and_the_threshold():
    store = FakeStore({"in": [("a", 0.1)], "out": [("z", 0.7)]})
    report = evaluate(store, [{"query": "in", "expected": ["a"]}, {"query": "out", "expected": []}], 4, 0.45)
    text = calibration_markdown(report, calibrate(report["rows"]))
    assert "| in | у базі | 1 | 0.1 | так |" in text and "| out | поза базою" in text
    assert "рекомендований поріг" in text


def test_retrieval_set_has_required_size_and_the_evaluator_runs_on_a_store(vault, store):
    import json
    from pathlib import Path

    cases = json.loads(Path("eval/retrieval_set.json").read_text(encoding="utf-8"))
    assert sum(1 for c in cases if c["expected"]) >= 10 and sum(1 for c in cases if not c["expected"]) >= 2
    index_vault(vault, store)
    report = evaluate(store, [{"query": "кава еспресо", "expected": ["Теми/Кава.md"]}], 4, 2.0)
    assert report["hit_at_k"] == 1.0
