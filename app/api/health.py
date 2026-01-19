"""Health check endpoint."""

import logging

import torch
from fastapi import APIRouter

from app import __version__
from app.models.transcription import HealthResponse
from app.services.transcription import get_whisperx_service

logger = logging.getLogger(__name__)
router = APIRouter(tags=["health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check service health, model status, and GPU availability.",
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns:
        Service health status including model and GPU info.
    """
    service = get_whisperx_service()

    gpu_available = torch.cuda.is_available()
    device = "cuda" if gpu_available else "cpu"

    return HealthResponse(
        status="healthy",
        version=__version__,
        model_loaded=service.is_model_loaded,
        gpu_available=gpu_available,
        device=device,
    )


@router.get(
    "/",
    summary="Root endpoint",
    description="API welcome message.",
)
async def root() -> dict[str, str]:
    """Root endpoint with welcome message."""
    return {
        "service": "WhisperX Transcription API",
        "version": __version__,
        "docs": "/docs",
        "health": "/health",
    }
