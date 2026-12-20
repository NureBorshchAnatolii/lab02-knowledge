from kb.chunker import chunk_note, split_sections
from kb.vault import Note, parse_note


def test_split_sections_builds_heading_path():
    body = "# Т\nвступ\n## А\nтекст а\n### Б\nтекст б\n## В\nтекст в\n"
    assert split_sections(body) == [
        ("Т", "вступ"),
        ("Т > А", "текст а"),
        ("Т > А > Б", "текст б"),
        ("Т > В", "текст в"),
    ]


def test_hash_inside_code_fence_is_not_a_heading():
    body = "# Т\n```\n# коментар\n```\nтекст\n"
    sections = split_sections(body)
    assert len(sections) == 1 and "# коментар" in sections[0][1]


def test_trailing_hash_of_csharp_is_kept():
    assert split_sections("## C#\nтекст\n")[0][0] == "C#"


def test_closing_hashes_of_atx_heading_are_removed():
    assert split_sections("## Розділ ##\nтекст\n")[0][0] == "Розділ"


def test_chunk_note_sets_ids_headings_and_context(vault):
    note = parse_note(vault, vault / "Теми/Кава.md")
    chunks = chunk_note(note, 800)
    assert [c.heading for c in chunks] == ["Кава", "Кава > Приготування", "Кава > Історія"]
    assert [c.id for c in chunks] == [f"Теми/Кава.md::{i}" for i in range(3)]
    assert "Нотатка: Кава" in chunks[1].embed_text
    assert "Розділ: Кава > Приготування" in chunks[1].embed_text
    assert "Теги: напої, кава" in chunks[1].embed_text


def test_wikilinks_are_stripped_only_from_embed_text(vault):
    note = parse_note(vault, vault / "Теми/Кава.md")
    first = chunk_note(note, 800)[0]
    assert "[[Чай]]" in first.text
    assert "[[" not in first.embed_text and "Див. також Чай" in first.embed_text


def test_long_section_is_split_into_parts_within_limit(vault):
    note = parse_note(vault, vault / "Теми/Довга.md")
    chunks = chunk_note(note, 400)
    long_parts = [c for c in chunks if c.heading.endswith("Розділ")]
    assert len(long_parts) > 3
    assert all(len(c.text) <= 400 for c in chunks)
    joined = " ".join(c.text for c in long_parts)
    assert "Абзац номер 11" in joined and "Абзац номер 0" in joined


def test_oversized_paragraph_is_cut_on_spaces():
    note = Note(path="a.md", title="a", body="## Р\n" + "слово " * 300)
    chunks = chunk_note(note, 200)
    assert len(chunks) > 5 and all(len(c.text) <= 200 for c in chunks)


def test_empty_note_has_no_chunks():
    assert chunk_note(Note(path="a.md", title="a", body="\n\n")) == []


def test_note_without_headings_uses_title_as_heading():
    chunk = chunk_note(Note(path="a.md", title="Назва", body="просто текст"))[0]
    assert chunk.heading == "Назва"
