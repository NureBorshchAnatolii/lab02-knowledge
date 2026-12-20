import argparse
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

from .chunker import chunk_note, split_sections
from .vault import WIKILINK, Note, iter_notes

MIN_NOTES = 15
MIN_SECTIONS = 2
REQUIRED_PROPERTIES = ("tags", "source", "updated")

SECRET_PATTERNS = {
    "google api key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "openai-style key": re.compile(r"\bsk-[A-Za-z0-9_\-]{20,}"),
    "github token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "private key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "e-mail": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    "credential assignment": re.compile(
        r"(?i)\b(password|passwd|пароль|api[_-]?key|secret|token)\b\s*[:=]\s*\S+"),
}

H2 = re.compile(r"^##\s+\S", re.MULTILINE)
HEADING_LINE = re.compile(r"^#{1,6}\s+(.+?)\s*$", re.MULTILINE)


def _targets(vault: Path, notes: list[Note]) -> dict[str, str]:
    index: dict[str, str] = {}
    for note in notes:
        index[Path(note.path).stem.lower()] = note.path
        index[note.path.lower().removesuffix(".md")] = note.path
        for alias in note.aliases:
            index.setdefault(alias.lower(), note.path)
    return index


def check_vault(vault: Path, chunk_chars: int = 800) -> dict:
    notes = list(iter_notes(vault))
    by_path = {n.path: n for n in notes}
    index = _targets(vault, notes)
    issues: list[tuple[str, str]] = []
    outgoing: dict[str, set[str]] = {n.path: set() for n in notes}
    incoming: dict[str, set[str]] = {n.path: set() for n in notes}

    for note in notes:
        for prop in REQUIRED_PROPERTIES:
            if not note.properties.get(prop, "").strip() or note.properties.get(prop) == "[]":
                issues.append((note.path, f"missing property '{prop}'"))
        if len(H2.findall(note.body)) < MIN_SECTIONS:
            issues.append((note.path, f"fewer than {MIN_SECTIONS} second-level sections"))
        if not note.links:
            issues.append((note.path, "no wiki-links"))
        for match in WIKILINK.finditer(note.body):
            name = match.group(1).strip()
            section = (match.group(2) or "").strip()
            target = index.get(name.lower())
            if target is None:
                issues.append((note.path, f"broken link [[{name}]]"))
                continue
            if target != note.path:
                outgoing[note.path].add(target)
                incoming[target].add(note.path)
            if section:
                target_headings = {h.strip() for h in HEADING_LINE.findall(by_path[target].body)}
                if section not in target_headings:
                    issues.append((note.path, f"broken heading link [[{name}#{section}]]"))
        raw = (vault / note.path).read_text(encoding="utf-8")
        for label, pattern in SECRET_PATTERNS.items():
            if pattern.search(raw):
                issues.append((note.path, f"possible secret or personal data: {label}"))

    isolated = sorted(p for p in by_path if not outgoing[p] and not incoming[p])
    for path in isolated:
        issues.append((path, "isolated note: no links in either direction"))
    if len(notes) < MIN_NOTES:
        issues.append(("<vault>", f"only {len(notes)} notes, at least {MIN_NOTES} required"))

    parent = {p: p for p in by_path}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for source, targets in outgoing.items():
        for target in targets:
            parent[find(source)] = find(target)
    components = len({find(p) for p in by_path})

    folders = Counter(Path(n.path).parent.as_posix() for n in notes)
    tags = Counter(t for n in notes for t in n.tags)
    section_lengths = [len(text) for n in notes for _, text in split_sections(n.body)]
    chunks = sum(len(chunk_note(n, chunk_chars)) for n in notes)
    edges = sum(len(v) for v in outgoing.values())
    return {
        "notes": len(notes),
        "folders": dict(sorted(folders.items())),
        "tags": tags.most_common(),
        "chunks": chunks,
        "chunk_chars": chunk_chars,
        "edges": edges,
        "isolated": isolated,
        "components": components,
        "issues": issues,
        "sections": {
            "count": len(section_lengths),
            "min": min(section_lengths, default=0),
            "median": int(statistics.median(section_lengths)) if section_lengths else 0,
            "mean": round(statistics.mean(section_lengths)) if section_lengths else 0,
            "p90": sorted(section_lengths)[int(0.9 * (len(section_lengths) - 1))] if section_lengths else 0,
            "max": max(section_lengths, default=0),
        },
        "graph": {p: sorted(outgoing[p]) for p in sorted(outgoing)},
    }


def main() -> None:
    from .config import load_config

    parser = argparse.ArgumentParser(description="Перевірка сховища Obsidian")
    parser.add_argument("--vault")
    parser.add_argument("--chunk-chars", type=int)
    args = parser.parse_args()

    if args.vault:
        vault, chunk_chars = Path(args.vault).resolve(), args.chunk_chars or 800
    else:
        cfg = load_config()
        vault, chunk_chars = cfg.vault_path, args.chunk_chars or cfg.chunk_chars
    report = check_vault(vault, chunk_chars)

    print(f"vault: {vault}")
    print(f"notes: {report['notes']}, folders: {len(report['folders'])}, "
          f"links: {report['edges']}, chunks (chunk_chars={chunk_chars}): {report['chunks']}")
    for folder, count in report["folders"].items():
        print(f"  {folder}: {count}")
    print(f"sections: {report['sections']}")
    print(f"isolated notes: {len(report['isolated'])}, connected components: {report['components']}")
    if report["issues"]:
        print("\nISSUES:")
        for path, issue in report["issues"]:
            print(f"  {path}: {issue}")
        sys.exit(1)
    print("\nOK: all checks passed")


if __name__ == "__main__":
    main()
