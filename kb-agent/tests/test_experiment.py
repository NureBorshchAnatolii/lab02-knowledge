import pytest

from experiment import run_experiment
from experiment.queries import QUERIES
from experiment.run_experiment import analyze, normalize, run_mode

QUERY = {"id": "A", "type": "факт", "goal": "Яка валідність?",
         "expected_notes": ["Оцінювання/Валідність.md", "Оцінювання/Інше.md"],
         "reference": "0,63", "keywords": ["0.63", "Taylor"]}

OBS = ['<fragment source="[[Валідність#Результат]]" path="Оцінювання/Валідність.md" distance="0.2">x</fragment>']


def test_queries_cover_the_five_types():
    assert [q["id"] for q in QUERIES] == list("ABCDE")
    assert all(q["goal"] and q["type"] and "reference" in q for q in QUERIES)
    assert QUERIES[3]["expected_notes"] == []


def test_decimal_comma_is_normalized():
    assert normalize("Валідність 0,63 і 12,5%") == "валідність 0.63 і 12.5%"


def test_analyze_counts_notes_keywords_and_citations():
    result = analyze(QUERY, "Taylor: 0,63 [[Валідність#Результат]]", OBS)
    assert result["expected_seen"] == ["Оцінювання/Валідність.md"] and result["expected_total"] == 2
    assert result["keywords_found"] == ["0.63", "Taylor"] and result["keywords_total"] == 2
    assert result["citations"]["grounded"] is True


def test_analyze_detects_missing_facts_and_invented_sources():
    result = analyze(QUERY, "Валідність висока [[Вигадана#Х]]", OBS)
    assert result["keywords_found"] == [] and result["citations"]["grounded"] is False


def test_analyze_without_observations_has_no_notes():
    assert analyze(QUERY, "відповідь", [])["notes_seen"] == []


class FakeEmbedder:
    calls = 0
    name = "fake"


class FakeStore:
    embedder = FakeEmbedder()


class FakeTools:
    store = FakeStore()


@pytest.fixture
def fake_pipeline(monkeypatch):
    import agent.loop
    import baseline

    def rag(goal, tools):
        tools.store.embedder.calls += 1
        return "Taylor 0,63 [[Валідність#Результат]]", OBS[0]

    monkeypatch.setattr(baseline, "one_shot_answer", lambda goal: "Taylor 0,63")
    monkeypatch.setattr(baseline, "rag_run", rag)

    class State:
        final_answer = "Taylor 0,63 [[Валідність#Результат]]"
        observations = OBS
        llm_calls, actions, step, stop_reason = 3, 2, 3, "finish"

    monkeypatch.setattr(agent.loop, "run_agent", lambda goal, tools: State())
    FakeTools.store.embedder.calls = 0


def test_run_mode_oneshot(fake_pipeline):
    row = run_mode("oneshot", QUERY, FakeTools())
    assert row["llm_calls"] == 1 and row["embedding_calls"] == 0 and row["notes_seen"] == []
    assert row["keywords_found"] == ["0.63", "Taylor"] and row["error"] is None


def test_run_mode_rag_counts_embedding_calls(fake_pipeline):
    row = run_mode("rag", QUERY, FakeTools())
    assert row["llm_calls"] == 1 and row["embedding_calls"] == 1
    assert row["expected_seen"] == ["Оцінювання/Валідність.md"]


def test_run_mode_agent_records_steps_and_stop_reason(fake_pipeline):
    row = run_mode("agent", QUERY, FakeTools())
    assert (row["llm_calls"], row["actions"], row["steps"], row["stop_reason"]) == (3, 2, 3, "finish")
    assert row["citations"]["grounded"] is True


def test_run_mode_survives_an_exception(monkeypatch):
    import baseline

    def boom(goal):
        raise ConnectionError("мережа")

    monkeypatch.setattr(baseline, "one_shot_answer", boom)
    row = run_mode("oneshot", QUERY, FakeTools())
    assert row["error"] == "ConnectionError: мережа" and row["answer"] == "" and row["llm_calls"] == 0


def test_groundedness_values():
    cited = {"cited": 4, "valid": 3, "sources_received": 2}
    assert run_experiment.groundedness({"mode": "oneshot", "citations": cited}) == "0"
    assert run_experiment.groundedness({"mode": "rag", "citations": cited}) == "0.75"
    assert run_experiment.groundedness({"mode": "agent", "citations": {"cited": 0, "sources_received": 2}}) == "0"
    assert run_experiment.groundedness({"mode": "agent", "citations": {"cited": 0, "sources_received": 0}}) == "—"


def test_markdown_table_has_a_row_per_run_and_empty_manual_columns(fake_pipeline):
    rows = [run_mode(mode, QUERY, FakeTools()) for mode in ("oneshot", "rag", "agent")]
    lines = run_experiment.markdown_table(rows).strip().splitlines()
    assert len(lines) == 2 + 3
    assert lines[2].startswith("| A | факт | oneshot |  | 0 |  | 1 | 0 |")
    assert "| agent |  | 1.00 |  | 3 |" in lines[4]
