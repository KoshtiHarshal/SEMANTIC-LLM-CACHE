from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    supabase_db_url: str = ""
    upstream_mode: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"
    similarity_threshold: float = 0.85
    cache_ttl_seconds: int = 86400
    cache_max_entries: int = 10000

    class Config:
        env_file = ".env"


settings = Settings()
