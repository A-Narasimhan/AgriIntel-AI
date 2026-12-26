"""
Application configuration.

Centralizes environment variables and settings across AgriIntel AI.
No other file should directly call os.environ or hardcode configurations.
"""

from pathlib import Path
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    # General application metadata
    app_name: str = "AgriIntel AI"
    app_env: str = "development"
    app_version: str = "0.2.0"
    debug: bool = True

    # Storage paths
    data_dir: Path = BASE_DIR / "data"
    knowledge_base_dir: Path = BASE_DIR / "data" / "knowledge_base"
    chroma_db_dir: Path = BASE_DIR / "data" / "chroma"
    sqlite_db_path: Path = BASE_DIR / "data" / "interactions.db"
    sources_registry_path: Path = BASE_DIR / "data" / "knowledge_base" / "sources.json"
    evaluation_dir: Path = BASE_DIR / "data" / "evaluation"

    # Embedding and Vector Store
    embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    chroma_collection_name: str = "agri_knowledge"
    chunk_size: int = 300
    chunk_overlap: int = 50
    default_top_k: int = 4
    retrieval_mode: str = "enhanced"
    reranker_enabled: bool = False
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    reranker_candidate_k: int = 20

    # Hybrid Retrieval (BM25 + RRF)
    retrieval_mode: str = "hybrid"  # Options: semantic, bm25, hybrid
    rrf_k: int = 60
    hybrid_candidate_k: int = 20

    # Supported Crops
    supported_crops: List[str] = ["rice", "cotton", "maize", "groundnut", "soybean"]

    # Weather API (Open-Meteo)
    weather_timeout_seconds: float = 10.0
    weather_geocoding_url: str = "https://geocoding-api.open-meteo.com/v1/search"
    weather_forecast_url: str = "https://api.open-meteo.com/v1/forecast"

    # Farmer Authentication & Sessions
    auth_token_ttl_hours: int = 24
    password_min_length: int = 8
    pbkdf2_iterations: int = 260_000
    auth_rate_limit_window_seconds: int = 60
    auth_login_max_attempts: int = 10
    auth_login_cooldown_seconds: int = 60
    auth_register_max_attempts: int = 5
    auth_register_cooldown_seconds: int = 60

    # LLM Settings
    # Supported: mock, gemini, openai, groq, ollama
    llm_provider: str = "groq"
    gemini_api_key: Optional[str] = None
    gemini_model: str = "gemini-1.5-flash"
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    openai_model: str = "gpt-4o-mini"
    groq_api_key: Optional[str] = None
    groq_model: str = "openai/gpt-oss-120b"
    groq_timeout_seconds: float = 30.0
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.2"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
