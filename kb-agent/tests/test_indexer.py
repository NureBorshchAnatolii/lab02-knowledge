from kb.indexer import index_vault


def test_first_run_adds_all_verified_notes(vault, store):
    report = index_vault(vault, store)
    assert (report.added, report.updated, report.unchanged, report.deleted) == (3, 0, 0, 0)
    assert report.chunks == store.count() > 3
    assert set(store.indexed_hashes()) == {"Теми/Довга.md", "Теми/Кава.md", "Теми/Чай.md"}


def test_inbox_and_service_notes_are_not_indexed(vault, store):
    index_vault(vault, store)
    paths = set(store.indexed_hashes())
    assert not any(p.startswith(("Inbox", "_templates", ".obsidian")) for p in paths)


def test_second_run_changes_nothing_and_embeds_nothing(vault, store, embedder):
    index_vault(vault, store)
    calls = embedder.calls
    report = index_vault(vault, store)
    assert (report.added, report.updated, report.unchanged, report.deleted, report.chunks) == (0, 0, 3, 0, 0)
    assert embedder.calls == calls


def test_edited_note_is_reindexed_alone(vault, store, embedder):
    index_vault(vault, store)
    calls = embedder.calls
    file = vault / "Теми/Чай.md"
    file.write_text(file.read_text(encoding="utf-8") + "\n## Новий\nДодатковий розділ про улун.\n", encoding="utf-8")
    report = index_vault(vault, store)
    assert (report.added, report.updated, report.unchanged) == (0, 1, 2)
    assert embedder.calls == calls + 1
    assert any("улун" in h.text for h in store.search("улун", k=3))


def test_deleted_note_is_removed_from_index(vault, store):
    index_vault(vault, store)
    (vault / "Теми/Кава.md").unlink()
    report = index_vault(vault, store)
    assert report.deleted == 1
    assert "Теми/Кава.md" not in store.indexed_hashes()
    assert all(h.path != "Теми/Кава.md" for h in store.search("еспресо", k=10))


def test_new_note_is_added(vault, store):
    index_vault(vault, store)
    (vault / "Теми/Нова.md").write_text("# Нова\n\n## Р\nтекст про молоко\n", encoding="utf-8")
    assert index_vault(vault, store).added == 1


def test_report_string_lists_all_counters(vault, store):
    text = str(index_vault(vault, store))
    for word in ("added", "updated", "unchanged", "deleted", "chunks"):
        assert word in text
