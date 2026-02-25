from __future__ import annotations

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Research Assistant"
    chroma_dir: str = "data/chroma"
    collection_name: str = "documents"
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    ollama_base_url: str = "http://192.168.1.72:11434"
    ollama_model: str = "phi3:mini"
    top_k: int = 4
    max_history: int = 4
    request_timeout: int = 60
    chunk_size: int = 800
    chunk_overlap: int = 100
    log_level: str = "INFO"
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
