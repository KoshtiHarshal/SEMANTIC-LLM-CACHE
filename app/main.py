from contextlib import asynccontextmanager
from fastapi import FastAPI
from app.api.routes import router
from app.core import embedder
from app.core.vector_store import PgVectorStore
from app.config import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    embedder.load_model()
    app.state.store = PgVectorStore(settings.supabase_db_url)
    yield


app = FastAPI(title="Semantic LLM Cache", lifespan=lifespan)
app.include_router(router)
