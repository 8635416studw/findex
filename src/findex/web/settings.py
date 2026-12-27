"""Configuration comes from the environment, never from the code (12-factor III).

    INDEX_PATH   index file made by `findex index` (required, no default); if
                 `findex embed` left vectors next to it, they are used too
    PORT         port for `findex serve` (hosting platforms set it themselves)
    LOG_LEVEL    DEBUG, INFO, WARNING or ERROR
    CORPUS_NAME  what the web page calls the documents, e.g. "Usenet posts"
    THREADS      how many threads run the `def` routes (default 2)
    MODEL_ROOT   folder of the embedding model (default data/models)

On a developer's machine the same names may stand in a .env file (see
.env.example). Real environment variables win over the file.
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from findex.semantic.model import MODEL_ROOT

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    index_path: Path
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: LogLevel = "INFO"
    corpus_name: str = "documents"
    # Most of a search holds the GIL, so threads only take turns (lab 05).
    # FastAPI would use up to 40 of them, and then the event loop has to fight 40
    # threads for its own turn. Two are enough to keep it answering (measured in
    # docs/lab-reports.md, lab 07).
    threads: int = Field(default=2, ge=1, le=64)
    # a name that starts with "model_" is reserved by pydantic unless told so
    model_root: Path = MODEL_ROOT

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper(cls, value: object) -> object:
        return value.upper() if isinstance(value, str) else value


@lru_cache
def get_settings() -> Settings:
    """Read once per process; raises ValidationError if something is wrong."""
    # type: ignore reason: index_path has no default on purpose, its value
    # comes from the environment and not from an argument
    return Settings()  # type: ignore[call-arg]
