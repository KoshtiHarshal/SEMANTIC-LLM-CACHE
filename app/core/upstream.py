import httpx
import uuid
from app.config import settings


async def call_upstream(messages: list[dict], model: str) -> dict:
    if settings.upstream_mode == "stub":
        return _stub_response(model)
    return await _call_ollama(messages, model)


async def _call_ollama(messages: list[dict], model: str) -> dict:
    payload = {"model": model, "messages": messages, "stream": False}
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{settings.ollama_base_url}/api/chat", json=payload
        )
        resp.raise_for_status()
        data = resp.json()

    content = data.get("message", {}).get("content", "")
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
    }


def _stub_response(model: str) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "stub response"},
                "finish_reason": "stop",
            }
        ],
    }
