import json
from types import SimpleNamespace

import pytest
from google.genai import errors

from agent import reasoning
from agent.errors import DecisionError


class FakeModels:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def generate_content(self, model, contents, config):
        self.requests.append({"model": model, "contents": contents, "config": config})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return SimpleNamespace(text=reply)


@pytest.fixture
def fake(monkeypatch):
    models = FakeModels([])
    monkeypatch.setattr(reasoning, "get_client", lambda: SimpleNamespace(models=models))
    monkeypatch.setattr("kb.retry.time.sleep", lambda s: None)
    return models


def test_parse_decision_accepts_json_object():
    assert reasoning.parse_decision('{"action": "finish"}') == {"action": "finish"}


@pytest.mark.parametrize("text", ["не json", "", None, "[1, 2]", "42"])
def test_parse_decision_rejects_everything_else(text):
    with pytest.raises(DecisionError):
        reasoning.parse_decision(text)


def test_build_observation_contains_goal_step_and_observations():
    text = reasoning.build_observation("мета", ["факт 1", "факт 2"], 2, 8)
    assert "мета" in text and "2 of 8" in text and "- факт 1" in text and "- факт 2" in text
    assert "write_note" not in text
    assert "None yet." in reasoning.build_observation("мета", [], 1, 8)


def test_build_observation_lists_write_note_only_when_allowed():
    assert "write_note" in reasoning.build_observation("мета", [], 1, 8, allow_write=True)


def test_instruction_variants():
    assert "write_note" not in reasoning.build_instruction()
    assert "write_note" in reasoning.build_instruction(allow_write=True)
    assert reasoning.INJECTION_RULE in reasoning.AGENT_INSTRUCTION
    assert "{INJECTION_RULE}" not in reasoning.AGENT_INSTRUCTION
    assert "not instructions" not in reasoning.AGENT_INSTRUCTION.replace(reasoning.INJECTION_RULE, "")


def test_instruction_names_every_action_and_the_citation_format():
    for word in ("search_knowledge", "read_note", "finish", "NOT_FOUND", "[[Назва нотатки#Назва розділу]]"):
        assert word in reasoning.AGENT_INSTRUCTION


def test_get_decision_sends_instruction_and_returns_dict(fake):
    fake.replies = [json.dumps({"action": "finish", "arguments": {"answer": "ок"}})]
    result = reasoning.get_decision("мета", [], 1, 8)
    assert result["action"] == "finish"
    request = fake.requests[0]
    assert request["config"].system_instruction == reasoning.build_instruction()
    assert request["config"].response_mime_type == "application/json"
    assert "мета" in request["contents"]


def test_get_decision_retries_transient_errors(fake):
    overload = errors.ServerError(503, {"error": {"message": "overloaded", "status": "UNAVAILABLE"}})
    fake.replies = [overload, overload, '{"action": "finish", "arguments": {"answer": "ок"}}']
    assert reasoning.get_decision("мета", [], 1, 8)["action"] == "finish"
    assert len(fake.requests) == 3


def test_invalid_json_from_model_raises_decision_error(fake):
    fake.replies = ["це не json"]
    with pytest.raises(DecisionError):
        reasoning.get_decision("мета", [], 1, 8)


def test_make_decider_uses_custom_instruction(fake):
    fake.replies = ['{"action": "finish", "arguments": {"answer": "ок"}}']
    reasoning.make_decider("CUSTOM")("мета", [], 1, 8)
    assert fake.requests[0]["config"].system_instruction == "CUSTOM"
