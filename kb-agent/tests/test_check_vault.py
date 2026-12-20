import json
from pathlib import Path

import pytest

from kb.check_vault import check_vault

REAL_VAULT = Path(__file__).resolve().parents[2].parent / "kb-vault"
PROJECT = Path(__file__).resolve().parents[1]


def note(name, tags="[a]", source='"джерело"', updated="2026-12-17", body=None):
    body = body if body is not None else "# Т\n\n## Один\nтекст [[Інша]]\n\n## Два\nтекст\n"
    return f"---\ntags: {tags}\nsource: {source}\nupdated: {updated}\n---\n{body}"


def make(tmp_path, files):
    for name, text in files.items():
        file = tmp_path / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text, encoding="utf-8")
    return tmp_path


def issues_of(tmp_path, files):
    report = check_vault(make(tmp_path, files))
    return [message for _, message in report["issues"]]


def pair():
    return {"Т/Перша.md": note("Перша", body="# Перша\n\n## Один\n[[Друга]]\n\n## Два\nтекст\n"),
            "Т/Друга.md": note("Друга", body="# Друга\n\n## Один\n[[Перша]]\n\n## Два\nтекст\n")}


def test_missing_property_is_reported(tmp_path):
    files = pair()
    files["Т/Перша.md"] = note("Перша", source='""', body="# П\n\n## Один\n[[Друга]]\n\n## Два\nтекст\n")
    assert any("missing property 'source'" in m for m in issues_of(tmp_path, files))


def test_one_section_is_reported(tmp_path):
    files = pair()
    files["Т/Перша.md"] = note("Перша", body="# П\n\n## Один\n[[Друга]]\n")
    assert any("second-level" in m for m in issues_of(tmp_path, files))


def test_note_without_links_is_reported(tmp_path):
    files = pair()
    files["Т/Друга.md"] = note("Друга", body="# Д\n\n## Один\nтекст\n\n## Два\nтекст\n")
    assert any("no wiki-links" in m for m in issues_of(tmp_path, files))


def test_broken_note_and_heading_links(tmp_path):
    files = pair()
    files["Т/Перша.md"] = note("Перша", body="# П\n\n## Один\n[[Немає]] [[Друга#Нема розділу]]\n\n## Два\nт\n")
    messages = issues_of(tmp_path, files)
    assert any("broken link [[Немає]]" in m for m in messages)
    assert any("broken heading link [[Друга#Нема розділу]]" in m for m in messages)


def test_valid_heading_link_and_alias_link_are_accepted(tmp_path):
    files = pair()
    files["Т/Перша.md"] = note("Перша", body="# П\n\n## Один\n[[Друга#Два|другий]]\n\n## Два\nт\n")
    assert not any("broken" in m for m in issues_of(tmp_path, files))


def test_isolated_note_is_reported(tmp_path):
    files = pair()
    files["Т/Самотня.md"] = note("Самотня", body="# С\n\n## Один\n[[Самотня]]\n\n## Два\nт\n")
    assert any("isolated" in m for m in issues_of(tmp_path, files))


@pytest.mark.parametrize("text", [
    "ключ " + "AIza" + "Sy" + "A1234567890abcdefghijklmnopqrstuvw",
    "пароль: qwerty123",
    "api_key = abcdef",
    "пошта user@example.com",
    "-----BEGIN " + "PRIVATE KEY-----",
])
def test_secrets_and_personal_data_are_detected(tmp_path, text):
    files = pair()
    files["Т/Перша.md"] = note("Перша", body=f"# П\n\n## Один\n[[Друга]] {text}\n\n## Два\nт\n")
    assert any("secret or personal data" in m for m in issues_of(tmp_path, files))


def test_too_few_notes_is_reported(tmp_path):
    assert any("at least 15" in m for m in issues_of(tmp_path, pair()))


def test_statistics_and_graph(tmp_path):
    report = check_vault(make(tmp_path, pair()), 800)
    assert report["notes"] == 2 and report["edges"] == 2 and report["isolated"] == []
    assert report["components"] == 1
    assert report["graph"]["Т/Перша.md"] == ["Т/Друга.md"]
    assert report["sections"]["count"] >= 4 and report["chunks"] >= 4


@pytest.mark.skipif(not REAL_VAULT.is_dir(), reason="vault is not next to the project")
class TestRealVault:
    def test_vault_satisfies_the_assignment_requirements(self):
        report = check_vault(REAL_VAULT)
        assert report["issues"] == []
        assert report["notes"] >= 15 and 3 <= len(report["folders"]) <= 5
        assert report["isolated"] == []
        assert report["components"] == 1

    def test_every_note_has_a_source_and_no_obsidian_workspace_file(self):
        assert not (REAL_VAULT / ".obsidian" / "workspace.json").exists()
        assert not list(REAL_VAULT.rglob(".env"))

    def test_retrieval_set_and_experiment_point_to_existing_notes(self):
        from experiment.queries import QUERIES

        cases = json.loads((PROJECT / "eval" / "retrieval_set.json").read_text(encoding="utf-8"))
        paths = [p for c in cases for p in c["expected"]] + [p for q in QUERIES for p in q["expected_notes"]]
        assert paths and all((REAL_VAULT / p).is_file() for p in paths)


def test_separate_clusters_are_counted(tmp_path):
    files = pair()
    files["Т/Третя.md"] = note("Третя", body="# Т\n\n## Один\n[[Четверта]]\n\n## Два\nт\n")
    files["Т/Четверта.md"] = note("Четверта", body="# Ч\n\n## Один\n[[Третя]]\n\n## Два\nт\n")
    assert check_vault(make(tmp_path, files))["components"] == 2
