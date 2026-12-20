import hashlib
import math
import re
from typing import Protocol

from google import genai
from google.genai import types

from .retry import call_with_retry


class Embedder(Protocol):
    name: str
    calls: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / norm for x in vector]


class GeminiEmbedder:
    def __init__(self, model: str = "gemini-embedding-001", dim: int = 768,
                 batch_size: int = 50, client=None):
        self.model, self.dim, self.batch_size = model, dim, batch_size
        self.name = f"{model}:{dim}"
        self.calls = 0
        self.prefix_mode = model.startswith("gemini-embedding-2")
        self._client = client or genai.Client()

    def _request(self, texts: list[str], config: types.EmbedContentConfig) -> list[list[float]]:
        self.calls += 1
        response = call_with_retry(lambda: self._client.models.embed_content(
            model=self.model, contents=texts, config=config))
        return [_normalize(list(e.values)) for e in response.embeddings]

    def _embed(self, texts: list[str], task: str, prefix: str) -> list[list[float]]:
        if self.prefix_mode:
            config = types.EmbedContentConfig(output_dimensionality=self.dim)
            return [self._request([prefix.format(text=t)], config)[0] for t in texts]
        config = types.EmbedContentConfig(task_type=task, output_dimensionality=self.dim)
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            vectors += self._request(texts[i:i + self.batch_size], config)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._embed(texts, "RETRIEVAL_DOCUMENT", "title: none | text: {text}")

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], "RETRIEVAL_QUERY", "task: search result | query: {text}")[0]


class HashEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hash-trigram:{dim}"
        self.calls = 0

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for word in re.findall(r"\w+", text.lower()):
            padded = f"#{word}#"
            for i in range(len(padded) - 2):
                digest = hashlib.md5(padded[i:i + 3].encode()).digest()
                vector[int.from_bytes(digest[:4], "little") % self.dim] += 1.0
        return _normalize(vector)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vector(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls += 1
        return self._vector(text)


class ChromaDefaultEmbedder:
    def __init__(self):
        from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

        self._function = DefaultEmbeddingFunction()
        self.name = "all-MiniLM-L6-v2:384"
        self.calls = 0

    def _encode(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [_normalize([float(x) for x in v]) for v in self._function(texts)]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode([text])[0]


def make_embedder(model: str, dim: int) -> Embedder:
    if model == "hash":
        return HashEmbedder(dim)
    if model.startswith("gemini-embedding"):
        return GeminiEmbedder(model, dim)
    if model in ("all-MiniLM-L6-v2", "chroma-default"):
        return ChromaDefaultEmbedder()
    raise ValueError(f"unknown embedding model: {model!r}")
