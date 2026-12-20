import argparse
import json
import re
import time
from pathlib import Path

from eval.citations import check_citations
from experiment.queries import QUERIES

PATH_ATTR = re.compile(r'path="([^"]+)"')
DECIMAL_COMMA = re.compile(r"(\d),(\d)")
MODES = ("oneshot", "rag", "agent")
RESULTS_DIR = Path(__file__).with_name("results")


def normalize(text: str) -> str:
    return DECIMAL_COMMA.sub(r"\1.\2", text or "").lower()


def analyze(query: dict, answer: str, observations: list[str]) -> dict:
    seen = sorted({p for o in observations for p in PATH_ATTR.findall(o)})
    expected = query["expected_notes"]
    keywords = query["keywords"]
    text = normalize(answer)
    return {
        "notes_seen": seen,
        "expected_seen": [p for p in expected if p in seen],
        "expected_total": len(expected),
        "keywords_found": [k for k in keywords if normalize(k) in text],
        "keywords_total": len(keywords),
        "citations": check_citations(answer, observations),
    }


def run_mode(mode: str, query: dict, tools) -> dict:
    from agent.loop import run_agent
    from baseline import one_shot_answer, rag_run

    calls_before = tools.store.embedder.calls
    started = time.perf_counter()
    record: dict = {"id": query["id"], "type": query["type"], "mode": mode,
                    "goal": query["goal"], "error": None}
    try:
        if mode == "oneshot":
            answer, observations, llm_calls, actions, steps = one_shot_answer(query["goal"]), [], 1, 0, 1
        elif mode == "rag":
            answer, fragments = rag_run(query["goal"], tools)
            observations, llm_calls, actions, steps = [fragments], 1, 1, 1
        else:
            state = run_agent(query["goal"], tools)
            answer = state.final_answer or ""
            observations = list(state.observations)
            llm_calls, actions, steps = state.llm_calls, state.actions, state.step
            record["stop_reason"] = state.stop_reason
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        answer, observations, llm_calls, actions, steps = "", [], 0, 0, 0

    record.update(
        answer=answer,
        llm_calls=llm_calls,
        actions=actions,
        steps=steps,
        embedding_calls=tools.store.embedder.calls - calls_before,
        observation_chars=sum(len(o) for o in observations),
        seconds=round(time.perf_counter() - started, 2),
        **analyze(query, answer, observations),
    )
    return record


def groundedness(row: dict) -> str:
    if row["mode"] == "oneshot":
        return "0"
    cit = row.get("citations") or {}
    if not cit.get("cited"):
        return "0" if cit.get("sources_received") else "—"
    return f"{cit['valid'] / cit['cited']:.2f}"


def markdown_table(rows: list[dict]) -> str:
    header = (
        "| Запит | Тип | Режим | Правильність 0-2 (вручну) | Обґрунтованість | Галюцинація (вручну) | "
        "LLM-виклики | Embedding-виклики | Час, с | Очікувані нотатки знайдено | Ключові факти |"
    )
    lines = [header, "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        expected = f"{len(r['expected_seen'])}/{r['expected_total']}" if r["expected_total"] else "—"
        keywords = f"{len(r['keywords_found'])}/{r['keywords_total']}" if r["keywords_total"] else "—"
        status = f" (помилка: {r['error']})" if r["error"] else ""
        lines.append(
            f"| {r['id']} | {r['type']} | {r['mode']}{status} |  | {groundedness(r)} |  | "
            f"{r['llm_calls']} | {r['embedding_calls']} | {r['seconds']} | {expected} | {keywords} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from kb.tools import build_tools

    parser = argparse.ArgumentParser(description="Експеримент A-E у режимах oneshot, rag, agent")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--ids", nargs="+", choices=[q["id"] for q in QUERIES],
                        default=[q["id"] for q in QUERIES])
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = parser.parse_args()

    tools = build_tools()
    rows = []
    for query in QUERIES:
        if query["id"] not in args.ids:
            continue
        for mode in args.modes:
            print(f"\n=== {query['id']} / {mode}: {query['goal']}")
            row = run_mode(mode, query, tools)
            print(row["answer"] or f"[no answer] {row['error']}")
            rows.append(row)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "embedder": tools.store.embedder.name,
        "top_k": tools.top_k,
        "max_distance": tools.max_distance,
        "rows": rows,
    }
    (out_dir / "experiment.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    table = markdown_table(rows)
    (out_dir / "experiment.md").write_text(table, encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
