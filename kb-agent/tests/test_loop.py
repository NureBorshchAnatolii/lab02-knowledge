import pytest

from agent.errors import DecisionError
from agent.loop import MAX_OBSERVATION_CHARS, run_agent
from kb.indexer import index_vault
from kb.tools import KnowledgeTools


@pytest.fixture
def tools(vault, store):
    index_vault(vault, store)
    return KnowledgeTools(store, vault, top_k=3, max_distance=2.0)


def scripted(items):
    queue = list(items)
    seen = []

    def decide(goal, observations, step, max_steps, **kwargs):
        seen.append({"observations": list(observations), "step": step, "kwargs": kwargs})
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    decide.seen = seen
    return decide


def search(query="кава"):
    return {"action": "search_knowledge", "arguments": {"query": query}, "decision_summary": "пошук"}


def finish(answer="готово"):
    return {"action": "finish", "arguments": {"answer": answer}, "decision_summary": "кінець"}


def test_finish_on_first_step(tools):
    state = run_agent("привіт", tools, decide=scripted([finish("привіт")]))
    assert state.final_answer == "привіт" and state.stop_reason == "finish"
    assert (state.step, state.llm_calls, state.actions) == (1, 1, 0)
    assert state.trace[0]["observation"] is None


def test_search_then_finish_passes_observation_to_next_decision(tools):
    decide = scripted([search("еспресо"), finish()])
    state = run_agent("Як готують еспресо?", tools, decide=decide)
    assert state.actions == 1 and state.llm_calls == 2
    assert decide.seen[1]["observations"][0].startswith("<fragment")
    assert state.trace[0]["action"] == "search_knowledge"


def test_read_note_action_is_executed(tools):
    state = run_agent("q", tools, decide=scripted([
        {"action": "read_note", "arguments": {"path": "Теми/Чай.md"}}, finish()]))
    assert state.trace[0]["observation"].startswith("<note")


def test_not_found_is_an_observation_not_a_failure(tools):
    strict = KnowledgeTools(tools.store, tools.vault, top_k=3, max_distance=0.0)
    state = run_agent("q", strict, decide=scripted([search(), finish("у базі немає")]))
    assert state.observations[0].startswith("NOT_FOUND") and state.stop_reason == "finish"


def test_invalid_decision_becomes_error_observation_and_loop_continues(tools):
    state = run_agent("q", tools, decide=scripted([
        {"action": "format_disk", "arguments": {}}, finish()]))
    assert state.trace[0]["action"] == "rejected"
    assert state.observations[0].startswith("ERROR:") and state.stop_reason == "finish"
    assert state.actions == 0


def test_decision_error_from_model_is_recoverable(tools):
    state = run_agent("q", tools, decide=scripted([DecisionError("invalid JSON"), finish()]))
    assert state.stop_reason == "finish" and "invalid JSON" in state.observations[0]


def test_path_traversal_through_the_loop_is_blocked(tools):
    state = run_agent("q", tools, decide=scripted([
        {"action": "read_note", "arguments": {"path": "../../etc/passwd"}}, finish()]))
    assert state.observations[0].startswith("ERROR:")


def test_max_steps_stops_the_loop(tools):
    state = run_agent("q", tools, decide=scripted([search(f"к{i}") for i in range(10)]),
                      max_steps=3, max_actions=10, max_llm_calls=10)
    assert state.stop_reason == "max_steps" and state.step == 3
    assert "ліміт кроків" in state.final_answer


def test_max_actions_blocks_the_next_tool_call(tools):
    state = run_agent("q", tools, decide=scripted([search(f"к{i}") for i in range(10)]),
                      max_steps=10, max_actions=2, max_llm_calls=10)
    assert state.stop_reason == "max_actions" and state.actions == 2
    assert state.trace[-1]["action"] == "blocked"


def test_finish_is_still_allowed_after_actions_are_exhausted(tools):
    state = run_agent("q", tools, decide=scripted([search("а"), search("б"), finish("ок")]),
                      max_actions=2)
    assert state.stop_reason == "finish" and state.final_answer == "ок"


def test_max_llm_calls_stops_the_loop(tools):
    state = run_agent("q", tools, decide=scripted([{"action": "x", "arguments": {}}] * 10),
                      max_steps=10, max_llm_calls=2)
    assert state.stop_reason == "max_llm_calls" and state.llm_calls == 2


def test_unexpected_exception_is_a_critical_error(tools):
    state = run_agent("q", tools, decide=scripted([ConnectionError("мережа")]))
    assert state.stop_reason == "critical_error"
    assert state.trace[0]["action"] == "critical_error"
    assert "ConnectionError" in state.final_answer and state.finished


def test_tool_exception_is_a_critical_error(tools, monkeypatch):
    monkeypatch.setattr(tools, "search_knowledge", lambda *a, **k: 1 / 0)
    state = run_agent("q", tools, decide=scripted([search(), finish()]))
    assert state.stop_reason == "critical_error"


def test_long_observation_is_truncated(tools, monkeypatch):
    monkeypatch.setattr(tools, "search_knowledge", lambda *a, **k: "x" * (MAX_OBSERVATION_CHARS + 500))
    state = run_agent("q", tools, decide=scripted([search(), finish()]))
    assert len(state.observations[0]) < MAX_OBSERVATION_CHARS + 50
    assert state.observations[0].endswith("[...truncated]")


def test_write_note_flows_through_loop_only_when_allowed(vault, store):
    write = {"action": "write_note", "arguments": {"title": "Ідея", "body": "текст"}}
    gated = KnowledgeTools(store, vault, confirm=lambda p: True)
    denied = run_agent("q", gated, decide=scripted([write, finish()]))
    assert denied.trace[0]["action"] == "rejected" and not (vault / "Inbox/Ідея.md").exists()
    decide = scripted([write, finish()])
    allowed = run_agent("q", gated, decide=decide, allow_write=True)
    assert allowed.observations[0].startswith("OK") and (vault / "Inbox/Ідея.md").exists()
    assert decide.seen[0]["kwargs"] == {"allow_write": True}


def test_trace_records_have_timing_and_summary(tools):
    state = run_agent("q", tools, decide=scripted([search(), finish()]))
    record = state.trace[0]
    assert record["decision_summary"] == "пошук" and record["seconds"] >= 0 and record["step"] == 1
