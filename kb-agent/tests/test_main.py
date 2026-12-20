import json
import sys
from types import SimpleNamespace

import pytest

import main
from agent.state import AgentState


def test_save_trace_writes_all_fields(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    state = AgentState(goal="мета", step=2, llm_calls=2, actions=1, final_answer="відповідь",
                       stop_reason="finish", trace=[{"step": 1, "action": "finish"}])
    path = main.save_trace(state, embed_calls=3, meta={"top_k": 4})
    data = json.loads(path.read_text(encoding="utf-8"))
    assert path.parent.name == "traces" and path.suffix == ".json"
    assert data["goal"] == "мета" and data["embedding_calls"] == 3 and data["settings"] == {"top_k": 4}
    assert data["final_answer"] == "відповідь" and data["trace"][0]["action"] == "finish"


def test_agent_mode_prints_answer_and_saves_trace(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    tools = SimpleNamespace(top_k=4, max_distance=0.45, store=SimpleNamespace(
        embedder=SimpleNamespace(calls=5, name="e"), name="c"))
    state = AgentState(goal="q", step=1, llm_calls=1, final_answer="готово", stop_reason="finish")
    monkeypatch.setattr(main, "build_tools", lambda confirm=None: tools)
    monkeypatch.setattr(main, "run_agent", lambda *a, **k: state)
    monkeypatch.setattr(sys, "argv", ["main.py", "питання"])
    main.main()
    out = capsys.readouterr().out
    assert "FINAL ANSWER" in out and "готово" in out and "embedding calls: 5" in out
    assert list((tmp_path / "traces").glob("trace_*.json"))


def test_limits_are_passed_to_the_loop(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    seen = {}
    tools = SimpleNamespace(top_k=4, max_distance=0.45, store=SimpleNamespace(
        embedder=SimpleNamespace(calls=0, name="e"), name="c"))
    monkeypatch.setattr(main, "build_tools", lambda confirm=None: tools)
    monkeypatch.setattr(main, "run_agent", lambda goal, t, **k: seen.update(k) or AgentState(goal=goal))
    monkeypatch.setattr(sys, "argv", ["main.py", "q", "--max-steps", "3", "--max-actions", "2",
                                      "--max-llm-calls", "4", "--allow-write"])
    main.main()
    assert seen == {"max_steps": 3, "max_actions": 2, "max_llm_calls": 4, "allow_write": True}


def test_oneshot_mode_does_not_touch_the_knowledge_base(monkeypatch, capsys):
    monkeypatch.setattr(main, "one_shot_answer", lambda goal: "відповідь моделі")
    monkeypatch.setattr(main, "build_tools", lambda confirm=None: pytest.fail("no tools expected"))
    monkeypatch.setattr(sys, "argv", ["main.py", "q", "--mode", "oneshot"])
    main.main()
    assert "відповідь моделі" in capsys.readouterr().out


def test_rag_mode(monkeypatch, capsys):
    tools = SimpleNamespace(store=SimpleNamespace(embedder=SimpleNamespace(calls=1)))
    monkeypatch.setattr(main, "build_tools", lambda confirm=None: tools)
    monkeypatch.setattr(main, "rag_answer", lambda goal, t: "відповідь rag")
    monkeypatch.setattr(sys, "argv", ["main.py", "q", "--mode", "rag"])
    main.main()
    assert "відповідь rag" in capsys.readouterr().out


def test_configuration_error_exits_with_message(monkeypatch, capsys):
    def broken(confirm=None):
        raise RuntimeError("Задайте OBSIDIAN_VAULT у файлі .env")

    monkeypatch.setattr(main, "build_tools", broken)
    monkeypatch.setattr(sys, "argv", ["main.py", "q"])
    with pytest.raises(SystemExit) as info:
        main.main()
    assert info.value.code == 1 and "OBSIDIAN_VAULT" in capsys.readouterr().err
