import chromadb
import pytest

from kb.chunker import chunk_note
from kb.embedder import HashEmbedder
from kb.indexer import index_vault
from kb.store import EmbedderMismatch, KnowledgeStore
from kb.vault import parse_note


def test_collection_uses_cosine_space(store):
    assert store.col.configuration["hnsw"]["space"] == "cosine"
    assert store.col.metadata["embedder"] == store.embedder.name


def test_search_finds_the_matching_section(vault, store):
    index_vault(vault, store)
    hits = store.search("еспресо тиск гаряча вода", k=3)
    assert hits[0].path == "Теми/Кава.md"
    assert hits[0].heading.endswith("Приготування")
    assert hits[0].distance <= hits[-1].distance


def test_search_on_empty_collection_returns_nothing(store):
    assert store.search("будь-що") == []


def test_k_larger_than_collection_is_clamped(vault, store):
    index_vault(vault, store)
    assert len(store.search("кава", k=1000)) == store.count()


def test_tag_filter_restricts_results(vault, store):
    index_vault(vault, store)
    hits = store.search("заварювання", k=10, tag="кава")
    assert hits and {h.path for h in hits} == {"Теми/Кава.md"}
    assert store.search("заварювання", k=10, tag="немає-такого") == []


def test_notes_without_tags_are_indexed(vault, store, tmp_path):
    (vault / "Теми/Без тегів.md").write_text("# Без тегів\n\n## Розділ\nтекст\n", encoding="utf-8")
    index_vault(vault, store)
    assert "Теми/Без тегів.md" in store.indexed_hashes()


def test_embedder_mismatch_is_detected(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "c"))
    KnowledgeStore(HashEmbedder(512), "same_name", client=client)
    with pytest.raises(EmbedderMismatch):
        KnowledgeStore(HashEmbedder(256), "same_name", client=client)


def test_reopening_with_same_embedder_works(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "c"))
    KnowledgeStore(HashEmbedder(), "same_name", client=client)
    KnowledgeStore(HashEmbedder(), "same_name", client=client)


def test_replace_note_removes_stale_chunks(vault, store):
    note = parse_note(vault, vault / "Теми/Кава.md")
    store.replace_note(chunk_note(note), note.content_hash, note.tags)
    first = store.count()
    shorter = parse_note(vault, vault / "Теми/Кава.md")
    shorter.body = "# Кава\n\nкоротко\n"
    store.replace_note(chunk_note(shorter), "новий-хеш", shorter.tags)
    assert first == 3 and store.count() == 1
    assert store.indexed_hashes() == {"Теми/Кава.md": "новий-хеш"}


def test_failed_embedding_keeps_old_chunks(vault, store):
    note = parse_note(vault, vault / "Теми/Кава.md")
    store.replace_note(chunk_note(note), note.content_hash, note.tags)

    def broken(texts):
        raise ConnectionError("мережа")

    store.embedder.embed_documents = broken
    with pytest.raises(ConnectionError):
        store.replace_note(chunk_note(note), "інший", note.tags)
    assert store.count() == 3 and store.indexed_hashes() == {"Теми/Кава.md": note.content_hash}


def test_reset_drops_collection(vault, store):
    index_vault(vault, store)
    store.reset()
    assert "test_kb" not in [c.name for c in store.client.list_collections()]
