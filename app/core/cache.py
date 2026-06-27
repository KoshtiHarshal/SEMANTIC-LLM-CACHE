import re
from app.core import embedder
from app.core.vector_store import VectorStore
from app.config import settings

_TIME_WORDS = re.compile(
    r"\b(today|now|current|currently|latest|right now|this week|this month|"
    r"this year|yesterday|tomorrow|recent|recently|breaking|live|real.?time)\b",
    re.IGNORECASE,
)
_RANDOM_WORDS = re.compile(
    r"\b(random|randomize|surprise me|be creative|make something up|generate unique)\b",
    re.IGNORECASE,
)


def is_cacheable(messages: list[dict]) -> bool:
    text = " ".join(m["content"] for m in messages)
    return not (_TIME_WORDS.search(text) or _RANDOM_WORDS.search(text))


def _prompt_text(messages: list[dict]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in messages)


async def lookup(
    messages: list[dict],
    namespace: str,
    model: str,
    store: VectorStore,
) -> tuple[str, str, float] | None:
    """Return (entry_id, response_text, similarity) on hit, None on miss."""
    text = _prompt_text(messages)
    vec = embedder.embed(text)
    result = await store.search(vec, namespace, model)
    if result is None:
        return None
    entry_id, response_text, similarity = result
    if similarity >= settings.similarity_threshold:
        return entry_id, response_text, similarity
    return None


async def store(
    messages: list[dict],
    namespace: str,
    model: str,
    response_text: str,
    vector_store: VectorStore,
) -> None:
    text = _prompt_text(messages)
    vec = embedder.embed(text)
    await vector_store.insert(
        namespace=namespace,
        prompt_text=text,
        embedding=vec,
        response_text=response_text,
        model=model,
    )
