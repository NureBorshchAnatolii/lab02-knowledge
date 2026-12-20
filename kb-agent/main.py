import argparse
import json
import sys
import time
from pathlib import Path

from agent.loop import MAX_ACTIONS, MAX_LLM_CALLS, MAX_STEPS, run_agent
from baseline import one_shot_answer, rag_answer
from kb.tools import build_tools, terminal_confirm


def save_trace(state, embed_calls: int, meta: dict | None = None) -> Path:
    Path("traces").mkdir(exist_ok=True)
    path = Path("traces") / f"trace_{time.strftime('%Y%m%d_%H%M%S')}.json"
    payload = {
        "goal": state.goal,
        "stop_reason": state.stop_reason,
        "steps": state.step,
        "llm_calls": state.llm_calls,
        "actions": state.actions,
        "embedding_calls": embed_calls,
        "settings": meta,
        "final_answer": state.final_answer,
        "trace": state.trace,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Агент з базою знань Obsidian + Chroma")
    parser.add_argument("goal", help="питання до бази знань у лапках")
    parser.add_argument("--mode", choices=["agent", "rag", "oneshot"], default="agent")
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--max-actions", type=int, default=MAX_ACTIONS)
    parser.add_argument("--max-llm-calls", type=int, default=MAX_LLM_CALLS)
    parser.add_argument("--allow-write", action="store_true",
                        help="дозволити дію write_note (лише Inbox/, з підтвердженням)")
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        if args.mode == "oneshot":
            print(one_shot_answer(args.goal))
            print(f"\n[one-shot] LLM calls: 1, time: {time.perf_counter() - started:.2f} s")
            return

        tools = build_tools(confirm=terminal_confirm if args.allow_write else None)
        if args.mode == "rag":
            print(rag_answer(args.goal, tools))
            print(f"\n[rag] LLM calls: 1, embedding calls: {tools.store.embedder.calls}, "
                  f"time: {time.perf_counter() - started:.2f} s")
            return

        state = run_agent(args.goal, tools, max_steps=args.max_steps,
                          max_actions=args.max_actions, max_llm_calls=args.max_llm_calls,
                          allow_write=args.allow_write)
    except Exception as exc:
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

    embed_calls = tools.store.embedder.calls
    meta = {"top_k": tools.top_k, "max_distance": tools.max_distance,
            "embedder": tools.store.embedder.name, "collection": tools.store.name,
            "max_steps": args.max_steps, "max_actions": args.max_actions,
            "max_llm_calls": args.max_llm_calls, "allow_write": args.allow_write}
    print("\nFINAL ANSWER:\n" + (state.final_answer or ""))
    print(f"\n[agent] steps: {state.step}, LLM calls: {state.llm_calls}, "
          f"actions: {state.actions}, embedding calls: {embed_calls}, "
          f"stop: {state.stop_reason}, time: {time.perf_counter() - started:.2f} s")
    print(f"trace saved: {save_trace(state, embed_calls, meta)}")


if __name__ == "__main__":
    main()
