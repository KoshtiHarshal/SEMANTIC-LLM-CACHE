from sentence_transformers import SentenceTransformer

# Changing this model invalidates every stored vector (different vector space).
# If you swap models, flush the cache or namespace by embedder version.
EMBEDDER_VERSION = "all-MiniLM-L6-v2"

_model: SentenceTransformer | None = None


def load_model() -> None:
    global _model
    _model = SentenceTransformer("all-MiniLM-L6-v2")


def embed(text: str) -> list[float]:
    return _model.encode(text, normalize_embeddings=True).tolist()
