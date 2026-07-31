from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILES = (
    PROJECT_ROOT / ".env",
    PROJECT_ROOT / "myenv" / ".env",
)


class Settings(BaseSettings):
    app_name: str = "GenAI_Chatbot"
    app_env: str = "dev"
    app_port: int = 8000
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    pgvector_user: str = ""
    pgvector_password: str = ""
    pgvector_host: str = ""
    pgvector_port: int = 3035
    pgvector_db: str = ""
    rag_pdf_dir: str = "raw_data_files"
    rag_chunk_size: int = 1000
    rag_chunk_overlap: int = 150
    rag_pgvector_collection: str = "pdf_chunks"
    rag_embedding_model: str = "text-embedding-3-small"
    rag_batch_size: int = 200
    rag_smoke_top_k: int = 3
    rag_recreate_collection: bool = False
    rag_query_top_k: int = 4
    rag_query_temperature: float = 0.0
    rag_max_context_chars: int = 7000
    rag_preload_on_startup: bool = True
    arize_tracing_enabled: bool = False
    SPACE_ID: str = ""
    ARIZE_API_KEY: str = ""
    ARIZE_TRACING_ENABLED: bool = True
    api_auth_required: bool = True
    api_auth_tokens: str = "dev-token:dev-user"
    chat_history_dir: str = str(PROJECT_ROOT / "data" / "chat_history")
    jwt_auth_enabled: bool = True
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    jwt_expiry_minutes: int = 2000
    jwt_issuer: str = "genai-chatbot"
    registered_users_file: str = str(PROJECT_ROOT / "data" / "registered_users" / "users.json")

    model_config = SettingsConfigDict(
        env_file=tuple(str(path) for path in ENV_FILES),
        env_file_encoding="utf-8",
    )


settings = Settings()
