"""Transcription API endpoints with job queue support."""

import asyncio
import logging
import os
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.config import get_settings
from app.models.job import JobResponse
from app.models.transcription import (
    ErrorResponse,
    TranscriptionRequest,
    TranscriptionResponse,
)
from app.services.job_queue import get_job_queue
from app.services.transcription import get_whisperx_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["transcription"])

settings = get_settings()

# Semaphore for sync endpoint - ensures only 1 concurrent transcription
_transcription_semaphore = asyncio.Semaphore(1)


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


def _save_upload_sync(content: bytes, filename: str, upload_dir: str) -> Path:
    """Save file content synchronously (for async job processing)."""
    os.makedirs(upload_dir, exist_ok=True)

    ext = Path(filename).suffix
    unique_name = f"{uuid.uuid4()}{ext}"
    file_path = Path(upload_dir) / unique_name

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
        503: {"model": ErrorResponse, "description": "Service busy"},
    },
    summary="Transcribe audio with word-level accuracy (sync)",
    description="""
Upload an audio file for transcription using WhisperX with word-level timestamp accuracy.

**Note**: This is a synchronous endpoint that waits for completion. Requests are queued
and processed one at a time to prevent GPU memory issues. For long audio files or high
traffic, consider using the async endpoint `/api/v1/transcribe/async`.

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

    Requests are queued and processed sequentially to prevent GPU OOM.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "InvalidRequest", "message": "No filename provided"},
        )

    _validate_file_extension(file.filename)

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
        # Save uploaded file first (before acquiring semaphore)
        file_path = await _save_upload(file, settings.upload_dir)
        logger.info(f"File saved: {file_path}, waiting for GPU access...")

        # Acquire semaphore - queue here if GPU is busy
        async with _transcription_semaphore:
            logger.info(f"Processing file: {file_path}")

            service = get_whisperx_service()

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
        if file_path:
            await _cleanup_file(file_path)


@router.post(
    "/transcribe/async",
    response_model=JobResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        503: {"model": ErrorResponse, "description": "Queue is full"},
    },
    summary="Submit transcription job (async)",
    description="""
Submit an audio file for transcription and receive a job ID immediately.

Use this endpoint for:
- Long audio files
- High traffic scenarios
- When you don't want to wait for completion

Poll `/api/v1/jobs/{job_id}` to check status and retrieve results.
    """,
)
async def transcribe_audio_async(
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
) -> JobResponse:
    """
    Submit transcription job and return immediately with job ID.
    """
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "InvalidRequest", "message": "No filename provided"},
        )

    _validate_file_extension(file.filename)

    if task not in ("transcribe", "translate"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "error": "InvalidTask",
                "message": f"Invalid task: {task}. Must be 'transcribe' or 'translate'",
            },
        )

    # Read file content before submitting to queue
    content = await file.read()
    original_filename = file.filename

    # Save file for async processing
    file_path = _save_upload_sync(content, original_filename, settings.upload_dir)

    async def transcription_task() -> dict:
        """Task to run in job queue."""
        try:
            service = get_whisperx_service()
            result = await service.transcribe(
                audio_path=file_path,
                language=language,
                task=task,
                enable_diarization=enable_diarization,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                word_timestamps=word_timestamps,
            )
            return result.model_dump()
        finally:
            await _cleanup_file(file_path)

    try:
        queue = get_job_queue()
        job = await queue.submit(transcription_task, audio_filename=original_filename)

        return JobResponse(**job.to_dict())

    except ValueError as e:
        # Queue is full
        await _cleanup_file(file_path)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": "QueueFull", "message": str(e)},
        ) from e


@router.post(
    "/transcribe/path",
    response_model=TranscriptionResponse,
    responses={
        400: {"model": ErrorResponse, "description": "Invalid request"},
        404: {"model": ErrorResponse, "description": "File not found"},
        500: {"model": ErrorResponse, "description": "Transcription failed"},
    },
    summary="Transcribe audio from server path",
    description="Transcribe audio from a file path accessible to the server.",
)
async def transcribe_audio_path(
    audio_path: Annotated[str, Form(description="Path to audio file on server")],
    language: Annotated[str | None, Form(description="Language code")] = None,
    task: Annotated[str, Form(description="Task type")] = "transcribe",
    enable_diarization: Annotated[bool, Form(description="Enable diarization")] = False,
    min_speakers: Annotated[int | None, Form(ge=1, le=20)] = None,
    max_speakers: Annotated[int | None, Form(ge=1, le=20)] = None,
    word_timestamps: Annotated[bool, Form(description="Include word timestamps")] = True,
) -> TranscriptionResponse:
    """Transcribe audio from a server-accessible path."""
    path = Path(audio_path)

    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "FileNotFound", "message": f"Audio file not found: {audio_path}"},
        )

    _validate_file_extension(path.name)

    try:
        async with _transcription_semaphore:
            service = get_whisperx_service()

            result = await service.transcribe(
                audio_path=path,
                language=language,
                task=task,
                enable_diarization=enable_diarization,
                min_speakers=min_speakers,
                max_speakers=max_speakers,
                word_timestamps=word_timestamps,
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
