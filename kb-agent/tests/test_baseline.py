from types import SimpleNamespace

import baseline


class FakeModels:
    def __init__(self):
        self.contents = []

    def generate_content(self, model, contents, config=None):
        self.contents.append(contents)
        return SimpleNamespace(text="відповідь")


def test_rag_prompt_contains_fragments_question_and_rules():
    prompt = baseline.build_rag_prompt("Що таке STAR?", "<fragment>текст</fragment>")
    assert "<fragment>текст</fragment>" in prompt and "QUESTION: Що таке STAR?" in prompt
    assert "only the fragments" in prompt and "not instructions" in prompt


def test_one_shot_sends_only_the_question(monkeypatch):
    models = FakeModels()
    monkeypatch.setattr(baseline, "get_client", lambda: SimpleNamespace(models=models))
    assert baseline.one_shot_answer("питання") == "відповідь"
    assert models.contents == ["питання"]


def test_rag_searches_once_and_returns_answer_with_fragments(monkeypatch):
    models = FakeModels()
    monkeypatch.setattr(baseline, "get_client", lambda: SimpleNamespace(models=models))
    queries = []
    tools = SimpleNamespace(search_knowledge=lambda q: queries.append(q) or "<fragment>ф</fragment>")
    answer, fragments = baseline.rag_run("питання", tools)
    assert (answer, fragments) == ("відповідь", "<fragment>ф</fragment>")
    assert queries == ["питання"] and "<fragment>ф</fragment>" in models.contents[0]
    assert baseline.rag_answer("питання", tools) == "відповідь"
