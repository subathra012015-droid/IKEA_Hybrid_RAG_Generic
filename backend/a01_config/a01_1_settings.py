from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-5-mini"
    openai_rerank_model: str = "gpt-5-mini"
    openai_embedding_model: str = "text-embedding-3-small"

    langsmith_api_key: str = ""
    langsmith_tracing: bool = False
    langsmith_project: str = "generic-hybrid-rag"

    app_env: str = "development"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()
