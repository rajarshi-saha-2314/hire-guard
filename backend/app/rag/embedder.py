"""fastembed wrapper. BAAI/bge-small-en-v1.5 runs on ONNX (no PyTorch), ~130 MB on disk.

The model is created once per process (singleton): loading it takes a few seconds.
"""

from functools import lru_cache

from fastembed import TextEmbedding

from app.config import get_settings


@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    settings = get_settings()
    return TextEmbedding(
        model_name=settings.embedding_model, cache_dir=str(settings.fastembed_cache_dir)
    )


def embed_texts(texts: list[str]) -> list[list[float]]:
    # fastembed returns L2-normalised vectors, so cosine similarity = dot product.
    return [vector.tolist() for vector in get_embedder().embed(texts)]


def embed_text(text: str) -> list[float]:
    return embed_texts([text])[0]


def embed_query(text: str) -> list[float]:
    """Embed a search query. BGE recommends an instruction prefix for query -> passage
    search; documents are embedded without it. It raised recall@3 from 0.54 to 0.70."""
    return embed_text(get_settings().embedding_query_prefix + text)
