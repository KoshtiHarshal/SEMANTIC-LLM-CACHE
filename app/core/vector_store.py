import asyncio
from abc import ABC, abstractmethod
from datetime import datetime, timezone, timedelta
import psycopg
from app.config import settings


class VectorStore(ABC):
    @abstractmethod
    async def search(
        self, embedding: list[float], namespace: str, model: str
    ) -> tuple[str, str, float] | None:
        ...

    @abstractmethod
    async def insert(
        self,
        namespace: str,
        prompt_text: str,
        embedding: list[float],
        response_text: str,
        model: str,
    ) -> None:
        ...

    @abstractmethod
    async def bump_accessed(self, entry_id: str) -> None:
        ...

    @abstractmethod
    async def list_namespaces(self) -> list[str]:
        ...


class PgVectorStore(VectorStore):
    def __init__(self, db_url: str):
        self._db_url = db_url

    @staticmethod
    def _vec(embedding: list[float]) -> str:
        return "[" + ",".join(f"{x:.8f}" for x in embedding) + "]"

    def _sync_search(
        self, vec: str, namespace: str, model: str
    ) -> tuple[str, str, float] | None:
        with psycopg.connect(self._db_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, response_text, 1 - (embedding <=> %s::vector) AS similarity
                    FROM cache_entries
                    WHERE namespace = %s AND model = %s
                      AND (expires_at IS NULL OR expires_at > now())
                    ORDER BY embedding <=> %s::vector
                    LIMIT 1
                    """,
                    (vec, namespace, model, vec),
                )
                row = cur.fetchone()
        if row is None:
            return None
        entry_id, response_text, similarity = row
        return entry_id, response_text, float(similarity)

    def _sync_insert(
        self,
        namespace: str,
        prompt_text: str,
        vec: str,
        response_text: str,
        model: str,
    ) -> None:
        expires_at = datetime.now(timezone.utc) + timedelta(
            seconds=settings.cache_ttl_seconds
        )
        with psycopg.connect(self._db_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO cache_entries
                      (namespace, prompt_text, embedding, response_text, model, expires_at)
                    VALUES (%s, %s, %s::vector, %s, %s, %s)
                    """,
                    (namespace, prompt_text, vec, response_text, model, expires_at),
                )
                # LRU eviction: delete oldest entries if over capacity
                cur.execute("SELECT COUNT(*) FROM cache_entries")
                count = cur.fetchone()[0]
                if count > settings.cache_max_entries:
                    excess = count - settings.cache_max_entries
                    cur.execute(
                        """
                        DELETE FROM cache_entries
                        WHERE id IN (
                            SELECT id FROM cache_entries
                            ORDER BY last_accessed ASC
                            LIMIT %s
                        )
                        """,
                        (excess,),
                    )
            conn.commit()

    def _sync_bump(self, entry_id: str) -> None:
        with psycopg.connect(self._db_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    UPDATE cache_entries
                    SET last_accessed = now(), access_count = access_count + 1
                    WHERE id = %s
                    """,
                    (entry_id,),
                )
            conn.commit()

    async def search(
        self, embedding: list[float], namespace: str, model: str
    ) -> tuple[str, str, float] | None:
        vec = self._vec(embedding)
        return await asyncio.to_thread(self._sync_search, vec, namespace, model)

    async def insert(
        self,
        namespace: str,
        prompt_text: str,
        embedding: list[float],
        response_text: str,
        model: str,
    ) -> None:
        vec = self._vec(embedding)
        await asyncio.to_thread(
            self._sync_insert, namespace, prompt_text, vec, response_text, model
        )

    async def bump_accessed(self, entry_id: str) -> None:
        await asyncio.to_thread(self._sync_bump, entry_id)

    def _sync_list_namespaces(self) -> list[str]:
        with psycopg.connect(self._db_url) as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT DISTINCT namespace FROM cache_entries ORDER BY namespace")
                return [row[0] for row in cur.fetchall()]

    async def list_namespaces(self) -> list[str]:
        return await asyncio.to_thread(self._sync_list_namespaces)
