from pathlib import Path

import pytest

from kb.client import make_client
from kb.config import KBConfig, load_config


def clear(monkeypatch):
    for name in ("OBSIDIAN_VAULT", "CHROMA_PATH", "KB_COLLECTION", "EMBED_MODEL", "EMBED_DIM",
                 "KB_CHUNK_CHARS", "KB_TOP_K", "KB_MAX_DISTANCE", "CHROMA_HOST", "CHROMA_PORT"):
        monkeypatch.delenv(name, raising=False)


def test_missing_vault_variable_is_reported(monkeypatch):
    clear(monkeypatch)
    with pytest.raises(RuntimeError, match="OBSIDIAN_VAULT"):
        load_config()


def test_nonexistent_vault_is_reported(monkeypatch, tmp_path):
    clear(monkeypatch)
    monkeypatch.setenv("OBSIDIAN_VAULT", str(tmp_path / "немає"))
    with pytest.raises(RuntimeError, match="не знайдено"):
        load_config()


def test_defaults(monkeypatch, tmp_path):
    clear(monkeypatch)
    monkeypatch.setenv("OBSIDIAN_VAULT", str(tmp_path))
    cfg = load_config()
    assert (cfg.collection, cfg.embed_model, cfg.embed_dim) == ("obsidian_kb", "gemini-embedding-001", 768)
    assert (cfg.chunk_chars, cfg.top_k, cfg.max_distance) == (800, 4, 0.45)
    assert cfg.chroma_host is None and cfg.vault_path == tmp_path.resolve()


def test_overrides(monkeypatch, tmp_path):
    clear(monkeypatch)
    monkeypatch.setenv("OBSIDIAN_VAULT", str(tmp_path))
    monkeypatch.setenv("KB_TOP_K", "7")
    monkeypatch.setenv("KB_MAX_DISTANCE", "0.3")
    monkeypatch.setenv("CHROMA_HOST", "localhost")
    monkeypatch.setenv("CHROMA_PORT", "9000")
    cfg = load_config()
    assert (cfg.top_k, cfg.max_distance, cfg.chroma_host, cfg.chroma_port) == (7, 0.3, "localhost", 9000)


def test_client_is_persistent_without_host(tmp_path):
    cfg = KBConfig(vault_path=tmp_path, chroma_path=tmp_path / "db")
    client = make_client(cfg)
    assert client.heartbeat() > 0
    assert (tmp_path / "db").exists()


def test_client_is_http_when_host_is_set(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr("kb.client.chromadb.HttpClient", lambda **kw: seen.update(kw) or "http")
    cfg = KBConfig(vault_path=Path("."), chroma_path=tmp_path, chroma_host="chroma.local", chroma_port=8123)
    assert make_client(cfg) == "http" and seen == {"host": "chroma.local", "port": 8123}
