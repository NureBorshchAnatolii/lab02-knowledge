import time
from collections.abc import Callable

from kb.tools import KnowledgeTools

from .errors import DecisionError
from .reasoning import get_decision
from .state import AgentState
from .validator import validate_decision

MAX_STEPS = 8
MAX_ACTIONS = 6
MAX_LLM_CALLS = 8
MAX_OBSERVATION_CHARS = 6000

DecideFn = Callable[..., dict]


def execute_action(decision: dict, state: AgentState, tools: KnowledgeTools) -> str | None:
    action, args = decision["action"], decision["arguments"]
    if action == "search_knowledge":
        state.actions += 1
        return tools.search_knowledge(args["query"], args.get("tag"))
    if action == "read_note":
        state.actions += 1
        return tools.read_note(args["path"])
    if action == "write_note":
        state.actions += 1
        return tools.write_note(args["title"], args["body"])
    if action == "finish":
        state.final_answer = args["answer"]
        state.finished = True
        state.stop_reason = "finish"
        return None
    raise DecisionError(f"no handler for action {action!r}")


def print_step(record: dict) -> None:
    print(f"\nSTEP {record['step']}")
    print(f"  ACTION:      {record['action']} {record['arguments'] or ''}")
    if record.get("decision_summary"):
        print(f"  DECISION:    {record['decision_summary']}")
    if record["observation"] is not None:
        first = record["observation"].splitlines()[0][:110]
        print(f"  OBSERVATION: {first} ... ({len(record['observation'])} chars)")


def _stop(state: AgentState, reason: str, message: str) -> None:
    state.finished = True
    state.stop_reason = reason
    state.final_answer = message


def run_agent(
    goal: str,
    tools: KnowledgeTools,
    decide: DecideFn = get_decision,
    max_steps: int = MAX_STEPS,
    max_actions: int = MAX_ACTIONS,
    max_llm_calls: int = MAX_LLM_CALLS,
    allow_write: bool = False,
) -> AgentState:
    state = AgentState(goal=goal)
    decide_args = {"allow_write": True} if allow_write else {}

    while not state.finished:
        if state.step >= max_steps:
            _stop(state, "max_steps",
                  f"Агент зупинився: вичерпано ліміт кроків ({max_steps}) "
                  "без фінальної відповіді.")
            break
        if state.llm_calls >= max_llm_calls:
            _stop(state, "max_llm_calls",
                  f"Агент зупинився: вичерпано ліміт викликів моделі ({max_llm_calls}) "
                  "без фінальної відповіді.")
            break

        state.step += 1
        record: dict = {"step": state.step}
        decision: dict | None = None
        started = time.perf_counter()
        try:
            state.llm_calls += 1
            decision = decide(state.goal, state.observations, state.step, max_steps,
                              **decide_args)
            validate_decision(decision, allow_write)
            if decision["action"] != "finish" and state.actions >= max_actions:
                _stop(state, "max_actions",
                      f"Агент зупинився: вичерпано ліміт дій над базою знань ({max_actions}) "
                      "без фінальної відповіді.")
                record.update(action="blocked", arguments=decision["arguments"],
                              decision_summary=decision.get("decision_summary", ""))
                observation = None
            else:
                observation = execute_action(decision, state, tools)
                record.update(action=decision["action"],
                              arguments=decision["arguments"],
                              decision_summary=decision.get("decision_summary", ""))
        except DecisionError as exc:
            observation = f"ERROR: {exc}"
            record.update(action="rejected", arguments=None,
                          decision_summary="", rejected=decision)
        except Exception as exc:
            observation = f"CRITICAL: {type(exc).__name__}: {exc}"
            record.update(action="critical_error", arguments=None, decision_summary="")
            _stop(state, "critical_error",
                  "Агент зупинився через критичну помилку "
                  f"({type(exc).__name__}). Перевірте ключ, мережу і квоту API.")

        if observation is not None and len(observation) > MAX_OBSERVATION_CHARS:
            observation = observation[:MAX_OBSERVATION_CHARS] + "\n[...truncated]"
        record["observation"] = observation
        record["seconds"] = round(time.perf_counter() - started, 2)
        state.trace.append(record)
        if observation is not None:
            state.observations.append(observation)
        print_step(record)

    return state
