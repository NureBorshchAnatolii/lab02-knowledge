from pathlib import Path

import chromadb
import pytest

from kb.embedder import HashEmbedder
from kb.store import KnowledgeStore

NOTES = {
    "Теми/Кава.md": """---
tags: [напої, кава]
aliases: [coffee]
source: "тестова нотатка"
updated: 2026-12-17
---
# Кава

Кава є напоєм з обсмажених зерен. Див. також [[Чай]].

## Приготування
Еспресо готують під тиском гарячої води через мелену каву. Для фільтра беруть грубіший помел.

## Історія
Кавові дерева вирощували в Ефіопії, а звідти напій потрапив до решти світу. [[Чай|чорний чай]] теж має довгу історію.
""",
    "Теми/Чай.md": """---
tags: [напої, чай]
aliases: [tea]
source: "тестова нотатка"
updated: 2026-12-17
---
# Чай

Чай заварюють з листя чайного куща. Порівняйте з [[Кава#Приготування]].

## Заварювання
Зелений чай заварюють водою близько вісімдесяти градусів, а чорний окропом.

## Види
Є зелений, чорний і білий чай.
""",
    "Теми/Довга.md": (
        "---\ntags: [довга]\nsource: \"тестова нотатка\"\nupdated: 2026-12-17\n---\n"
        "# Довга\n\n## Розділ\n"
        + "\n\n".join(f"Абзац номер {i} про довгу нотатку і її зміст, {'слово ' * 25}" for i in range(12))
        + "\n\n## Кінець\nЗавершення з посиланням [[Кава]].\n"
    ),
    "Inbox/Чернетка.md": "---\ntags: [inbox]\n---\n# Чернетка\n\nНеперевірений вміст про ракети.\n",
    "_templates/Шаблон.md": "---\ntags: []\nupdated: {{date}}\n---\n# {{title}}\n",
    ".obsidian/notes.md": "# service\n",
}


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    for relative, text in NOTES.items():
        file = root / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return root


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def store(tmp_path: Path, embedder: HashEmbedder) -> KnowledgeStore:
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma"))
    return KnowledgeStore(embedder, "test_kb", client=client)
