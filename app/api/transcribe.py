"""Transcription API endpoints."""

import logging
import os
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.config import get_settings
from app.models.transcription import (
    ErrorResponse,
    TranscriptionRequest,
    TranscriptionResponse,
    TranscriptionStatus,
)
from app.services.transcription import get_whisperx_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["transcription"])

settings = get_settings()


def _validate_file_extension(filename: str) -> None:
    """Validate file extension."""
    ext = Path(filename).suffix.lower()
    if ext not in settings.allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "InvalidFileFormat",
                "message": f"Unsupported file format: {ext}",
                "detail": f"Supported formats: {', '.join(settings.allowed_extensions)}",
            },
        )


async def _save_upload(file: UploadFile, upload_dir: str) -> Path:
    """Save uploaded file and return path."""
    os.makedirs(upload_dir, exist_ok=True)

    # Generate unique filename
    ext = Path(file.filename or "audio.wav").suffix
    unique_name = f"{uuid.uuid4()}{ext}"
    file_path = Path(upload_dir) / unique_name

    # Save file
    content = await file.read()
    with open(file_path, "wb") as f:
        f.write(content)

    return file_path


async def _cleanup_file(file_path: Path) -> None:
    """Remove uploaded file after processing."""
    try:
        if file_path.exists():
            file_path.unlink()
    except Exception as e:
        logger.warning(f"Failed to cleanup file {file_path}: {e}")


@router.post(
    "/transcribe",
    response_model=TranscriptionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Transcription failed"},
    },
    summary="Transcribe audio with word-level accuracy",
    description="""
Upload an audio file for transcription using WhisperX with word-level timestamp accuracy.

Supported formats: MP3, WAV, M4A, FLAC, OGG, WebM, MP4

Features:
- **Word-level timestamps**: Precise start/end times for each word
- **Multiple languages**: Auto-detection or specify language code
- **Translation**: Translate to English with task='translate'
- **Speaker diarization**: Identify different speakers (requires HF_TOKEN)
    """,
)
async def transcribe_audio(
    file: Annotated[UploadFile, File(description="Audio file to transcribe")],
    language: Annotated[
        str | None,
        Form(description="Language code (e.g., 'en', 'de'). Auto-detected if not provided."),
    ] = None,
    task: Annotated[
        str,
        Form(description="Task: 'transcribe' or 'translate' (to English)"),
    ] = "transcribe",
    enable_diarization: Annotated[
        bool,
        Form(description="Enable speaker diarization"),
    ] = False,
    min_speakers: Annotated[
        int | None,
        Form(description="Minimum speakers for diarization", ge=1, le=20),
    ] = None,
    max_speakers: Annotated[
        int | None,
        Form(description="Maximum speakers for diarization", ge=1, le=20),
    ] = None,
    word_timestamps: Annotated[
        bool,
        Form(description="Include word-level timestamps"),
    ] = True,
) -> TranscriptionResponse:
    """
    Transcribe an uploaded audio file with word-level accuracy.

    Returns transcription with:
    - Full text
    - Segments with timestamps
    - Word-level timestamps with confidence scores
    - Optional speaker labels
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "InvalidRequest", "message": "No filename provided"},
        )

    _validate_file_extension(file.filename)

    # Validate task
    if task not in ("transcribe", "translate"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "InvalidTask",
                "message": f"Invalid task: {task}. Must be 'transcribe' or 'translate'",
            },
        )

    file_path: Path | None = None

    try:
        # Save uploaded file
        file_path = await _save_upload(file, settings.upload_dir)
        logger.info(f"Processing file: {file_path}")

        # Get transcription service
        service = get_whisperx_service()

        # Transcribe
        result = await service.transcribe(
            audio_path=file_path,
            language=language,
            task=task,
            enable_diarization=enable_diarization,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
            word_timestamps=word_timestamps,
        )

        return result

    except ValueError as e:
        logger.error(f"Validation error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "ValidationError", "message": str(e)},
        ) from e

    except Exception as e:
        logger.exception(f"Transcription failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "TranscriptionError", "message": str(e)},
        ) from e

    finally:
        # Cleanup uploaded file
        if file_path:
            await _cleanup_file(file_path)


@router.post(
    "/transcribe/json",
    response_model=TranscriptionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        500: {"model": ErrorResponse, "description": "Transcription failed"},
    },
    summary="Transcribe audio from URL (JSON body)",
    description="Transcribe audio from a file path accessible to the server.",
)
async def transcribe_audio_json(
    audio_path: Annotated[str, Form(description="Path to audio file on server")],
    request: TranscriptionRequest | None = None,
) -> TranscriptionResponse:
    """
    Transcribe audio from a server-accessible path.

    Useful for processing files already on the server or mounted volumes.
    """
    path = Path(audio_path)

    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "FileNotFound", "message": f"Audio file not found: {audio_path}"},
        )

    _validate_file_extension(path.name)

    req = request or TranscriptionRequest()

    try:
        service = get_whisperx_service()

        result = await service.transcribe(
            audio_path=path,
            language=req.language,
            task=req.task,
            enable_diarization=req.enable_diarization,
            min_speakers=req.min_speakers,
            max_speakers=req.max_speakers,
            word_timestamps=req.word_timestamps,
            return_char_alignments=req.return_char_alignments,
        )

        return result

    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "ValidationError", "message": str(e)},
        ) from e

    except Exception as e:
        logger.exception(f"Transcription failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "TranscriptionError", "message": str(e)},
        ) from e
