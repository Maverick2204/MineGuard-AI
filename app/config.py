"""All runtime configuration, read from environment variables (or a local .env file)."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Typed settings. Every field maps to the upper-case env var of the same name."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Database: the owner role ingests and runs the app; the read-only role serves text-to-SQL.
    database_url: str = "postgresql://mineguard:mineguard@localhost:5433/mineguard"
    readonly_db_user: str = "mineguard_ro"
    readonly_db_password: str = "mineguard_ro"

    # LLM
    llm_provider: Literal["groq", "gemini", "ollama"] = "groq"
    llm_model: str = ""  # empty = provider default (see app.agent.llm.DEFAULT_MODELS)
    groq_api_key: str = ""
    google_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    llm_timeout_s: float = 120.0
    llm_max_retries: int = 3

    # Retrieval
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    collection_name: str = "regulations"
    retrieval_mode: Literal["hybrid", "vector"] = "hybrid"
    retrieval_top_k: int = 5
    chunk_tokens: int = 500
    chunk_overlap_tokens: int = 80

    # Agent
    grounding_check: bool = True
    agent_max_steps: int = 5

    # Text-to-SQL guard rails
    sql_row_limit: int = 200
    sql_timeout_ms: int = 5000

    # Paths
    data_dir: Path = ROOT / "data"
    docs_dir: Path = ROOT / "docs"
    thresholds_file: Path = ROOT / "config" / "thresholds.yaml"

    log_level: str = "INFO"

    @property
    def readonly_database_url(self) -> str:
        """Same server and database as ``database_url`` but logged in as the read-only role."""
        _, rest = self.database_url.split("@", 1)
        return f"postgresql://{self.readonly_db_user}:{self.readonly_db_password}@{rest}"

    @property
    def sqlalchemy_url(self) -> str:
        """``database_url`` in the psycopg3 dialect form SQLAlchemy / langchain-postgres expect."""
        return self.database_url.replace("postgresql://", "postgresql+psycopg://", 1)


@lru_cache
def get_settings() -> Settings:
    """Process-wide settings singleton."""
    return Settings()
