import pytest

from agent.errors import DecisionError
from agent.validator import validate_decision


def decision(action, **arguments):
    return {"action": action, "arguments": arguments}


def test_valid_search_with_and_without_tag():
    validate_decision(decision("search_knowledge", query="метод STAR"))
    validate_decision(decision("search_knowledge", query="метод STAR", tag="каркас"))
    validate_decision(decision("search_knowledge", query="метод STAR", tag=None))


def test_valid_read_and_finish():
    validate_decision(decision("read_note", path="Теми/Кава.md"))
    validate_decision(decision("finish", answer="відповідь"))


@pytest.mark.parametrize("bad", [None, [], "text", 5])
def test_decision_must_be_an_object(bad):
    with pytest.raises(DecisionError):
        validate_decision(bad)


def test_unknown_action_is_rejected():
    with pytest.raises(DecisionError, match="unknown action"):
        validate_decision(decision("delete_note", path="x"))


def test_missing_and_extra_arguments_are_rejected():
    with pytest.raises(DecisionError, match="missing"):
        validate_decision(decision("search_knowledge"))
    with pytest.raises(DecisionError, match="unexpected"):
        validate_decision(decision("search_knowledge", query="q", limit=5))
    with pytest.raises(DecisionError, match="unexpected"):
        validate_decision(decision("read_note", path="x", extra="y"))


def test_arguments_must_be_an_object():
    with pytest.raises(DecisionError, match="arguments"):
        validate_decision({"action": "finish", "arguments": "text"})


@pytest.mark.parametrize("value", ["", "   ", 5, ["a"], None])
def test_required_arguments_must_be_non_empty_strings(value):
    with pytest.raises(DecisionError):
        validate_decision(decision("search_knowledge", query=value))


def test_length_caps():
    with pytest.raises(DecisionError, match="longer"):
        validate_decision(decision("search_knowledge", query="а" * 501))
    with pytest.raises(DecisionError, match="longer"):
        validate_decision(decision("read_note", path="а" * 257))
    validate_decision(decision("finish", answer="а" * 8000))


def test_write_note_is_rejected_unless_allowed():
    write = decision("write_note", title="Назва", body="Текст")
    with pytest.raises(DecisionError, match="unknown action"):
        validate_decision(write)
    validate_decision(write, allow_write=True)


def test_write_note_arguments_are_validated_when_allowed():
    with pytest.raises(DecisionError, match="missing"):
        validate_decision(decision("write_note", title="Назва"), allow_write=True)
    with pytest.raises(DecisionError, match="longer"):
        validate_decision(decision("write_note", title="а" * 81, body="x"), allow_write=True)
