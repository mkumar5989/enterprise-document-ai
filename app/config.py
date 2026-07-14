from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    app_name: str = "Enterprise Document AI"
    api_v1_prefix: str = "/api/v1"
    database_url: str = "postgresql+asyncpg://docai:docai@localhost:5432/docai"
    ai_provider: str = "local"
    openai_api_key: str = ""
    openai_model: str = "gpt-4.1-mini"
    upload_dir: str = "./uploads"
    max_upload_mb: int = 10
    chunk_size: int = 900
    chunk_overlap: int = 150
    embedding_dimension: int = 384
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

settings = Settings()
