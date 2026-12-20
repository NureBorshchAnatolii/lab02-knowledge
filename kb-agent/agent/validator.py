from .errors import DecisionError

ALLOWED_ACTIONS: dict[str, dict[str, set[str]]] = {
    "search_knowledge": {"required": {"query"}, "optional": {"tag"}},
    "read_note": {"required": {"path"}, "optional": set()},
    "finish": {"required": {"answer"}, "optional": set()},
}

WRITE_ACTIONS: dict[str, dict[str, set[str]]] = {
    "write_note": {"required": {"title", "body"}, "optional": set()},
}

MAX_LENGTHS = {"query": 500, "tag": 64, "path": 256, "title": 80, "body": 4000, "answer": 8000}


def action_space(allow_write: bool = False) -> dict[str, dict[str, set[str]]]:
    return {**ALLOWED_ACTIONS, **WRITE_ACTIONS} if allow_write else ALLOWED_ACTIONS


def validate_decision(decision: dict, allow_write: bool = False) -> None:
    if not isinstance(decision, dict):
        raise DecisionError("decision must be a JSON object")

    space = action_space(allow_write)
    action = decision.get("action")
    if action not in space:
        raise DecisionError(f"unknown action: {action!r}")

    arguments = decision.get("arguments")
    if not isinstance(arguments, dict):
        raise DecisionError("arguments must be a JSON object")

    spec = space[action]
    missing = spec["required"] - arguments.keys()
    if missing:
        raise DecisionError(f"missing arguments for {action}: {sorted(missing)}")
    extra = arguments.keys() - spec["required"] - spec["optional"]
    if extra:
        raise DecisionError(f"unexpected arguments for {action}: {sorted(extra)}")

    for key, value in arguments.items():
        if value is None and key in spec["optional"]:
            continue
        if not isinstance(value, str) or not value.strip():
            raise DecisionError(f"argument {key!r} must be a non-empty string")
        if len(value) > MAX_LENGTHS[key]:
            raise DecisionError(f"argument {key!r} is longer than {MAX_LENGTHS[key]} characters")
