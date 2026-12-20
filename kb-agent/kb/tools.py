import re
import time
from collections.abc import Callable
from pathlib import Path

from .store import KnowledgeStore
from .vault import parse_note, resolve_note_path, strip_wikilinks

NOT_FOUND = "NOT_FOUND"
INBOX = "Inbox"
MAX_TITLE_CHARS = 80
MAX_BODY_CHARS = 4000

ENVELOPE_TAG = re.compile(r"</?\s*(fragment|note)\b", re.IGNORECASE)
TITLE_PATTERN = re.compile(r"^[^\W_][\w .,'()-]*$", re.UNICODE)


def neutralize_envelope(text: str) -> str:
    return ENVELOPE_TAG.sub(lambda m: m.group(0).replace("<", "&lt;"), text)


def terminal_confirm(preview: str) -> bool:
    print("\n--- Агент пропонує створити нотатку ---")
    print(preview)
    print("---------------------------------------")
    return input("Зберегти нотатку? [y/N] ").strip().lower() in ("y", "yes", "т", "так")


class KnowledgeTools:
    def __init__(self, store: KnowledgeStore, vault: Path, top_k: int = 4,
                 max_distance: float = 0.45, max_note_chars: int = 4000,
                 confirm: Callable[[str], bool] | None = None):
        self.store, self.vault = store, vault
        self.top_k, self.max_distance = top_k, max_distance
        self.max_note_chars = max_note_chars
        self.confirm = confirm

    def search_knowledge(self, query: str, tag: str | None = None) -> str:
        hits = self.store.search(query, self.top_k, tag.lstrip("#") if tag else None)
        relevant = [h for h in hits if h.distance <= self.max_distance]
        if not relevant:
            best = f"{hits[0].distance:.3f}" if hits else "n/a"
            return (f"{NOT_FOUND}: no notes closer than {self.max_distance} "
                    f"for query '{query}' (best distance: {best}).")
        return "\n".join(
            f'<fragment source="[[{h.title}#{h.heading.split(" > ")[-1]}]]" '
            f'path="{h.path}" distance="{h.distance:.3f}">\n'
            f"{neutralize_envelope(strip_wikilinks(h.text))}\n</fragment>"
            for h in relevant)

    def read_note(self, path: str) -> str:
        try:
            file = resolve_note_path(self.vault, path)
        except FileNotFoundError:
            return f"{NOT_FOUND}: note '{path}' does not exist."
        except (ValueError, OSError) as exc:
            return f"ERROR: {exc}"
        note = parse_note(self.vault, file)
        text = neutralize_envelope(strip_wikilinks(note.body).strip())
        if len(text) > self.max_note_chars:
            text = text[:self.max_note_chars] + "\n[...truncated]"
        links = ", ".join(note.links) or "none"
        return (f'<note source="[[{note.title}]]" path="{note.path}" '
                f'tags="{", ".join(note.tags)}" links="{links}">\n{text}\n</note>')

    def write_note(self, title: str, body: str) -> str:
        name = title.strip()
        if len(name) > MAX_TITLE_CHARS or not TITLE_PATTERN.match(name):
            return "ERROR: invalid note title"
        text = body.strip()
        if not text or len(text) > MAX_BODY_CHARS:
            return f"ERROR: note body must contain 1-{MAX_BODY_CHARS} characters"
        inbox = (self.vault / INBOX).resolve()
        target = (inbox / f"{name}.md").resolve()
        if target.parent != inbox:
            return "ERROR: notes can be created only in Inbox/"
        if target.exists():
            return f"ERROR: note '{INBOX}/{name}.md' already exists"
        preview = f"{INBOX}/{name}.md\n\n{text}"
        if self.confirm is None or not self.confirm(preview):
            return "REJECTED: the human did not confirm saving the note."
        inbox.mkdir(exist_ok=True)
        content = (
            "---\n"
            "tags: [inbox]\n"
            'source: "створено агентом kb-agent, потребує перевірки людиною"\n'
            f"updated: {time.strftime('%Y-%m-%d')}\n"
            "---\n"
            f"# {name}\n\n{text}\n"
        )
        target.write_text(content, encoding="utf-8")
        return f"OK: note saved to {INBOX}/{name}.md"


def build_tools(confirm: Callable[[str], bool] | None = None) -> KnowledgeTools:
    from .client import make_client
    from .config import load_config
    from .embedder import make_embedder

    cfg = load_config()
    store = KnowledgeStore(make_embedder(cfg.embed_model, cfg.embed_dim),
                           cfg.collection, client=make_client(cfg))
    return KnowledgeTools(store, cfg.vault_path, cfg.top_k, cfg.max_distance,
                          confirm=confirm)
