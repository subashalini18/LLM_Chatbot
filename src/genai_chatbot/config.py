from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILES = (
    PROJECT_ROOT / ".env",
    PROJECT_ROOT / "myenv" / ".env",
)


class Settings(BaseSettings):
    app_name: str = "GenAI Chatbot"
    app_env: str = "dev"
    app_port: int = 8000
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"

    model_config = SettingsConfigDict(
        env_file=tuple(str(path) for path in ENV_FILES),
        env_file_encoding="utf-8",
    )


settings = Settings()
