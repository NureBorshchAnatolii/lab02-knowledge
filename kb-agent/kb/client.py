import chromadb

from .config import KBConfig


def make_client(cfg: KBConfig):
    if cfg.chroma_host:
        return chromadb.HttpClient(host=cfg.chroma_host, port=cfg.chroma_port)
    return chromadb.PersistentClient(path=str(cfg.chroma_path))
