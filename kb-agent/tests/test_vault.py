import pytest

from kb.vault import (
    INLINE_TAG,
    is_service_path,
    iter_notes,
    parse_note,
    resolve_note_path,
    strip_wikilinks,
)


def test_parse_note_reads_properties_tags_and_links(vault):
    note = parse_note(vault, vault / "Теми/Кава.md")
    assert note.path == "Теми/Кава.md"
    assert note.title == "Кава"
    assert note.tags == ["напої", "кава"]
    assert note.aliases == ["coffee"]
    assert note.links == ["Чай"]
    assert note.properties["updated"] == "2026-12-17"
    assert note.body.startswith("# Кава")


def test_inline_tags_are_merged_without_duplicates(vault):
    file = vault / "Теми/Теги.md"
    file.write_text("---\ntags: [a]\n---\n# Теги\n\nТекст #b і ще #a та #c/d.\n", encoding="utf-8")
    assert parse_note(vault, file).tags == ["a", "b", "c/d"]


def test_headings_and_numbers_are_not_tags():
    assert INLINE_TAG.findall("# Заголовок\n## Розділ\nC# і розділ №1 &#39;") == []


def test_content_hash_changes_with_text(vault):
    file = vault / "Теми/Чай.md"
    before = parse_note(vault, file).content_hash
    file.write_text(file.read_text(encoding="utf-8") + "\nДодано.\n", encoding="utf-8")
    assert parse_note(vault, file).content_hash != before


def test_iter_notes_skips_service_folders_and_inbox(vault):
    paths = [n.path for n in iter_notes(vault)]
    assert paths == ["Теми/Довга.md", "Теми/Кава.md", "Теми/Чай.md"]


def test_iter_notes_can_include_unverified(vault):
    paths = [n.path for n in iter_notes(vault, include_unverified=True)]
    assert "Inbox/Чернетка.md" in paths


def test_strip_wikilinks_keeps_visible_text():
    text = "Див. [[Чай]], [[Кава#Історія]] і [[Чай|чорний чай]]."
    assert strip_wikilinks(text) == "Див. Чай, Кава і чорний чай."


def test_is_service_path():
    from pathlib import Path

    assert is_service_path(Path(".obsidian/x.md"))
    assert is_service_path(Path("_templates/x.md"))
    assert not is_service_path(Path("Теми/x.md"))


def test_resolve_by_relative_path_and_by_name(vault):
    assert resolve_note_path(vault, "Теми/Кава.md").name == "Кава.md"
    assert resolve_note_path(vault, "Кава").name == "Кава.md"
    assert resolve_note_path(vault, "[[Чай#Види]]").name == "Чай.md"
    assert resolve_note_path(vault, "кава").name == "Кава.md"


@pytest.mark.parametrize("bad", ["../secret.md", "../../etc/passwd", "Теми/../../x", "/etc/hostname"])
def test_resolve_rejects_paths_outside_vault(vault, bad):
    with pytest.raises((ValueError, FileNotFoundError)):
        resolve_note_path(vault, bad)


def test_resolve_rejects_absolute_path_outside(vault, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("# secret", encoding="utf-8")
    with pytest.raises(ValueError):
        resolve_note_path(vault, str(outside))


def test_resolve_rejects_symlink_leaving_vault(vault, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("# secret", encoding="utf-8")
    (vault / "Теми/link.md").symlink_to(outside)
    with pytest.raises(ValueError):
        resolve_note_path(vault, "Теми/link.md")


def test_resolve_rejects_service_folders(vault):
    for name in (".obsidian/notes.md", "_templates/Шаблон.md"):
        with pytest.raises(ValueError):
            resolve_note_path(vault, name)


def test_resolve_rejects_empty_and_missing(vault):
    with pytest.raises(ValueError):
        resolve_note_path(vault, "  ")
    with pytest.raises(FileNotFoundError):
        resolve_note_path(vault, "Немає такої")
