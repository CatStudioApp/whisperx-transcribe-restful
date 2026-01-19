"""Job queue API endpoints."""

import logging
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status

from app.models.job import JobResponse, JobResultResponse, JobStatus, QueueStatsResponse
from app.services.job_queue import get_job_queue

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1/jobs", tags=["jobs"])


@router.get(
    "",
    response_model=list[JobResponse],
    summary="List jobs",
    description="List all jobs with optional status filter.",
)
async def list_jobs(
    status_filter: Annotated[
        JobStatus | None,
        Query(alias="status", description="Filter by job status"),
    ] = None,
    limit: Annotated[
        int,
        Query(ge=1, le=100, description="Maximum number of jobs to return"),
    ] = 50,
) -> list[JobResponse]:
    """List jobs with optional filtering."""
    queue = get_job_queue()

    # Convert string to enum if needed
    status_enum = None
    if status_filter:
        from app.services.job_queue import JobStatus as ServiceJobStatus

        status_enum = ServiceJobStatus(status_filter.value)

    jobs = queue.list_jobs(status=status_enum, limit=limit)

    return [JobResponse(**job.to_dict()) for job in jobs]


@router.get(
    "/stats",
    response_model=QueueStatsResponse,
    summary="Queue statistics",
    description="Get current queue statistics.",
)
async def queue_stats() -> QueueStatsResponse:
    """Get queue statistics."""
    queue = get_job_queue()
    return QueueStatsResponse(**queue.get_queue_stats())


@router.get(
    "/{job_id}",
    response_model=JobResultResponse,
    summary="Get job status and result",
    description="Get job status and result if completed.",
)
async def get_job(job_id: str) -> JobResultResponse:
    """Get job by ID with result if available."""
    queue = get_job_queue()
    job = queue.get_job(job_id)

    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "JobNotFound", "message": f"Job {job_id} not found"},
        )

    return JobResultResponse(
        job=JobResponse(**job.to_dict()),
        result=job.result,
    )
