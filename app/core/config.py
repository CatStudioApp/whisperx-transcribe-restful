"""Application configuration using Pydantic settings."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # API Settings
    api_title: str = "WhisperX Transcription API"
    api_version: str = "1.0.0"
    api_description: str = "RESTful API for word-level accurate audio transcription using WhisperX"
    log_level: str = "INFO"

    # WhisperX Model Settings
    whisper_model: str = "large-v2"
    compute_type: Literal["float16", "float32", "int8"] = "float16"
    batch_size: int = 16
    device: Literal["cuda", "cpu"] = "cuda"

    # HuggingFace token for speaker diarization (optional)
    hf_token: str | None = None

    # Feature flags
    enable_diarization: bool = False

    # File handling
    max_duration_audio_file_minutes: int = 10  # Max audio duration in minutes
    upload_dir: str = "/app/uploads"

    @property
    def max_audio_duration_seconds(self) -> int:
        """Get max audio duration in seconds."""
        return self.max_duration_audio_file_minutes * 60
    allowed_extensions: set[str] = {".mp3", ".wav", ".m4a", ".flac", ".ogg", ".webm", ".mp4"}

    # Model caching
    model_cache_dir: str = "/app/models"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
