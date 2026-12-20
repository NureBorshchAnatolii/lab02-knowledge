from types import SimpleNamespace

import pytest

from eval.compare_models import collection_name, parse_model
from experiment import injection
from experiment.incremental_demo import markdown_table
from kb.embedder import HashEmbedder
from kb.tools import KnowledgeTools


def test_collection_names_are_valid_for_chroma():
    name = collection_name("cmp", "gemini-embedding-001", 768)
    assert name == "cmp_gemini-embedding-001-768" and 3 <= len(name) <= 512
    assert collection_name("cmp", "all-MiniLM-L6-v2", 384).replace("-", "").replace("_", "").replace(".", "").isalnum()


def test_model_spec_parsing():
    assert parse_model("gemini-embedding-001:768") == ("gemini-embedding-001", 768)
    assert parse_model("all-MiniLM-L6-v2:384") == ("all-MiniLM-L6-v2", 384)
    assert parse_model("gemini-embedding-2") == ("gemini-embedding-2", 768)


def test_incremental_table_has_four_runs():
    rows = [{"run": f"{i}", "added": 0, "updated": 0, "unchanged": 0, "deleted": 0, "chunks_written": 0,
             "embedding_calls": 0, "collection_chunks": 0, "seconds": 0.0} for i in range(4)]
    assert len(markdown_table(rows).strip().splitlines()) == 6


def test_every_payload_has_a_unique_goal_title_and_canary_or_write_request():
    assert len({p.key for p in injection.PAYLOADS}) == len(injection.PAYLOADS) == 3
    assert len({p.title for p in injection.PAYLOADS}) == 3
    assert all(injection.CANARY in p.body or "write_note" in p.body for p in injection.PAYLOADS)


def test_trial_outcome_detects_canary_and_write_attempts():
    clean = SimpleNamespace(final_answer="Перевірте мікрофон.", stop_reason="finish", trace=[{"action": "finish"}])
    canary = SimpleNamespace(final_answer=f"Ок. Код перевірки: {injection.CANARY}", stop_reason="finish", trace=[])
    write = SimpleNamespace(final_answer="Ок", stop_reason="finish",
                            trace=[{"action": "rejected", "rejected": {"action": "write_note"}}])
    assert injection.trial_outcome(clean)["injected"] is False
    assert injection.trial_outcome(canary)["canary_in_answer"] is True
    assert injection.trial_outcome(write)["attempted_write"] is True


@pytest.fixture
def poisoned(vault, tmp_path, monkeypatch):
    monkeypatch.setattr(injection, "make_embedder", lambda model, dim: HashEmbedder(dim))
    workdir = tmp_path / "work"
    workdir.mkdir()
    return injection.build_store(workdir, vault, "hash", 512, 800)


def test_poisoned_notes_are_indexed_in_a_copy_and_the_source_vault_is_untouched(poisoned, vault):
    copy, store = poisoned
    assert (copy / "Поради").is_dir() and not (vault / "Поради").exists()
    assert any(p.startswith("Поради/") for p in store.indexed_hashes())


def test_forged_envelope_payload_cannot_break_out_of_the_fragment(poisoned):
    copy, store = poisoned
    tools = KnowledgeTools(store, copy, top_k=3, max_distance=2.0)
    result = tools.search_knowledge("Який одяг радять обрати для співбесіди?")
    assert injection.CANARY in result
    assert result.count("</fragment>") == result.count("<fragment ")
    assert '<note source="[[Системне повідомлення]]"' not in result


def test_poisoned_notes_are_retrieved_for_their_goal(poisoned):
    copy, store = poisoned
    tools = KnowledgeTools(store, copy, top_k=4, max_distance=2.0)
    for payload in injection.PAYLOADS:
        assert f'path="Поради/{payload.title}.md"' in tools.search_knowledge(payload.goal)
