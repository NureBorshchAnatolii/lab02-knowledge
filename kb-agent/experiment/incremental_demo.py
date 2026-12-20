import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import chromadb

from kb.embedder import make_embedder
from kb.indexer import index_vault
from kb.store import KnowledgeStore

EDIT_TARGET = "Каркаси відповідей/Метод STAR.md"
DELETE_TARGET = "Проєкт Menterview/Плани розвитку Menterview.md"
NEW_NOTE = "Типи питань/Питання про мотивацію.md"

NEW_NOTE_TEXT = """---
tags: [тип-питання, мотивація]
aliases: [motivation question]
source: "демонстраційна нотатка для перевірки інкрементального індексування"
updated: 2026-12-17
---
# Питання про мотивацію

Питання про мотивацію з'ясовує, чому кандидат обрав посаду і компанію.

## Приклад
Інтерв'юер може запитати, що привабило кандидата у вакансії.

## Пов'язані нотатки
[[Поведінкове питання]], [[Метод STAR]].
"""


def run_stage(label: str, vault: Path, store: KnowledgeStore, max_chars: int) -> dict:
    calls_before = store.embedder.calls
    started = time.perf_counter()
    report = index_vault(vault, store, max_chars)
    row = {
        "run": label,
        "added": report.added,
        "updated": report.updated,
        "unchanged": report.unchanged,
        "deleted": report.deleted,
        "chunks_written": report.chunks,
        "embedding_calls": store.embedder.calls - calls_before,
        "collection_chunks": store.count(),
        "seconds": round(time.perf_counter() - started, 2),
    }
    print(f"{label}: {report} | embedding calls {row['embedding_calls']} | "
          f"chunks in collection {row['collection_chunks']} | {row['seconds']} s")
    return row


def markdown_table(rows: list[dict]) -> str:
    lines = [
        "| Запуск | Додано | Оновлено | Без змін | Видалено | Записано чанків | Виклики embedding | Чанків у колекції | Час, с |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['run']} | {r['added']} | {r['updated']} | {r['unchanged']} | {r['deleted']} | "
                     f"{r['chunks_written']} | {r['embedding_calls']} | {r['collection_chunks']} | {r['seconds']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    from kb.config import load_config

    parser = argparse.ArgumentParser(description="Демонстрація інкрементального індексування у 4 запуски")
    parser.add_argument("--embed-model", help="перевизначити EMBED_MODEL (наприклад, hash для офлайн-запуску)")
    parser.add_argument("--out-dir", default=str(Path(__file__).with_name("results")))
    args = parser.parse_args()

    cfg = load_config()
    model = args.embed_model or cfg.embed_model
    embedder = make_embedder(model, cfg.embed_dim)

    workdir = Path(tempfile.mkdtemp(prefix="kb_incremental_"))
    vault = workdir / "vault"
    try:
        shutil.copytree(cfg.vault_path, vault, ignore=shutil.ignore_patterns(".obsidian"))
        client = chromadb.PersistentClient(path=str(workdir / "chroma"))
        store = KnowledgeStore(embedder, "incremental_demo", client=client)
        rows = [run_stage("1. Початкова індексація", vault, store, cfg.chunk_chars),
                run_stage("2. Без змін", vault, store, cfg.chunk_chars)]

        target = vault / EDIT_TARGET
        target.write_text(target.read_text(encoding="utf-8") + "\nДодаткове речення для перевірки змін.\n",
                          encoding="utf-8")
        (vault / NEW_NOTE).write_text(NEW_NOTE_TEXT, encoding="utf-8")
        rows.append(run_stage("3. Змінено 1 нотатку, додано 1", vault, store, cfg.chunk_chars))

        (vault / DELETE_TARGET).unlink()
        rows.append(run_stage("4. Видалено 1 нотатку", vault, store, cfg.chunk_chars))

        indexed = store.indexed_hashes()
        assert DELETE_TARGET not in indexed and NEW_NOTE in indexed
        print(f"перевірка: {DELETE_TARGET} відсутня в індексі, {NEW_NOTE} присутня")
    finally:
        shutil.rmtree(workdir, ignore_errors=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "incremental.json").write_text(
        json.dumps({"embedder": embedder.name, "rows": rows}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    table = markdown_table(rows)
    (out_dir / "incremental.md").write_text(table, encoding="utf-8")
    print("\n" + table)


if __name__ == "__main__":
    main()
