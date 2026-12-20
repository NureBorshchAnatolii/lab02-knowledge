import math
from types import SimpleNamespace

import pytest

from kb.embedder import GeminiEmbedder, HashEmbedder, make_embedder


class FakeModels:
    def __init__(self):
        self.requests = []

    def embed_content(self, model, contents, config):
        self.requests.append({"model": model, "contents": list(contents), "config": config})
        return SimpleNamespace(embeddings=[
            SimpleNamespace(values=[3.0, 4.0, float(len(c))]) for c in contents])


@pytest.fixture
def models():
    return FakeModels()


def embedder(models, model="gemini-embedding-001", **kwargs):
    return GeminiEmbedder(model, 3, client=SimpleNamespace(models=models), **kwargs)


def test_documents_and_queries_use_different_task_types(models):
    e = embedder(models)
    e.embed_documents(["текст"])
    e.embed_query("питання")
    assert models.requests[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert models.requests[1]["config"].task_type == "RETRIEVAL_QUERY"
    assert all(r["config"].output_dimensionality == 3 for r in models.requests)


def test_vectors_are_normalized(models):
    vector = embedder(models).embed_query("abc")
    assert math.isclose(sum(x * x for x in vector), 1.0)


def test_documents_are_sent_in_batches(models):
    e = embedder(models, batch_size=2)
    vectors = e.embed_documents(["a", "b", "c", "d", "e"])
    assert len(vectors) == 5 and [len(r["contents"]) for r in models.requests] == [2, 2, 1]
    assert e.calls == 3


def test_gemini_embedding_2_uses_text_prefixes_and_one_text_per_request(models):
    e = embedder(models, model="gemini-embedding-2")
    e.embed_documents(["перший", "другий"])
    e.embed_query("питання")
    assert [r["contents"] for r in models.requests] == [
        ["title: none | text: перший"],
        ["title: none | text: другий"],
        ["task: search result | query: питання"],
    ]
    assert all(r["config"].task_type is None for r in models.requests)


def test_name_contains_model_and_dimension(models):
    assert embedder(models).name == "gemini-embedding-001:3"


def test_hash_embedder_is_deterministic_normalized_and_counts_calls():
    e = HashEmbedder(64)
    a, b = e.embed_query("кава еспресо"), e.embed_query("кава еспресо")
    assert a == b and math.isclose(sum(x * x for x in a), 1.0) and e.calls == 2


def test_hash_embedder_places_similar_texts_closer():
    e = HashEmbedder()
    query, near, far = e.embed_query("кавові зерна"), e.embed_documents(["кава з зерен"])[0], e.embed_documents(["ракета"])[0]

    def dot(u, v):
        return sum(x * y for x, y in zip(u, v))

    assert dot(query, near) > dot(query, far)


def test_make_embedder_dispatch(monkeypatch):
    monkeypatch.setattr("kb.embedder.genai.Client", lambda: SimpleNamespace(models=None))
    assert isinstance(make_embedder("hash", 128), HashEmbedder)
    assert make_embedder("gemini-embedding-001", 768).name == "gemini-embedding-001:768"
    assert make_embedder("gemini-embedding-2", 256).prefix_mode
    with pytest.raises(ValueError):
        make_embedder("невідома", 10)
