"""Job queue service for managing transcription requests."""

import asyncio
import logging
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Callable, Coroutine

logger = logging.getLogger(__name__)


class JobStatus(str, Enum):
    """Job status enumeration."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class Job:
    """Represents a transcription job."""

    id: str
    created_at: datetime
    status: JobStatus = JobStatus.QUEUED
    queue_position: int = 0
    started_at: datetime | None = None
    completed_at: datetime | None = None
    result: dict | None = None
    error: str | None = None
    audio_filename: str = ""

    def to_dict(self) -> dict:
        """Convert job to dictionary."""
        return {
            "id": self.id,
            "status": self.status.value,
            "queue_position": self.queue_position if self.status == JobStatus.QUEUED else None,
            "created_at": self.created_at.isoformat(),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "completed_at": self.completed_at.isoformat() if self.completed_at else None,
            "audio_filename": self.audio_filename,
            "error": self.error,
            "wait_time_seconds": (
                (self.started_at - self.created_at).total_seconds()
                if self.started_at
                else (datetime.now() - self.created_at).total_seconds()
            ),
            "processing_time_seconds": (
                (self.completed_at - self.started_at).total_seconds()
                if self.completed_at and self.started_at
                else None
            ),
        }


class JobQueue:
    """
    Async job queue with semaphore-based concurrency control.

    Ensures only one transcription runs at a time to prevent GPU OOM.
    """

    def __init__(self, max_concurrent: int = 1, max_queue_size: int = 100) -> None:
        """
        Initialize job queue.

        Args:
            max_concurrent: Maximum concurrent jobs (default 1 for GPU safety)
            max_queue_size: Maximum jobs in queue before rejecting new ones
        """
        self._semaphore = asyncio.Semaphore(max_concurrent)
        self._max_queue_size = max_queue_size
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = asyncio.Lock()
        self._max_concurrent = max_concurrent

    @property
    def queue_length(self) -> int:
        """Get number of queued jobs."""
        return sum(1 for job in self._jobs.values() if job.status == JobStatus.QUEUED)

    @property
    def active_jobs(self) -> int:
        """Get number of currently processing jobs."""
        return sum(1 for job in self._jobs.values() if job.status == JobStatus.PROCESSING)

    async def submit(
        self,
        task: Callable[[], Coroutine],
        audio_filename: str = "",
    ) -> Job:
        """
        Submit a job to the queue.

        Args:
            task: Async function to execute
            audio_filename: Original filename for tracking

        Returns:
            Job object with ID for status tracking

        Raises:
            ValueError: If queue is full
        """
        async with self._lock:
            if self.queue_length >= self._max_queue_size:
                raise ValueError(
                    f"Queue is full ({self._max_queue_size} jobs). "
                    "Please try again later."
                )

            job_id = str(uuid.uuid4())
            job = Job(
                id=job_id,
                created_at=datetime.now(),
                queue_position=self.queue_length + 1,
                audio_filename=audio_filename,
            )
            self._jobs[job_id] = job

        # Start processing in background
        asyncio.create_task(self._process_job(job_id, task))

        logger.info(
            f"Job {job_id} submitted. Queue position: {job.queue_position}, "
            f"Total queued: {self.queue_length}"
        )

        return job

    async def _process_job(
        self,
        job_id: str,
        task: Callable[[], Coroutine],
    ) -> None:
        """Process a job with semaphore protection."""
        job = self._jobs.get(job_id)
        if not job:
            return

        try:
            # Wait for semaphore (queue here)
            logger.info(f"Job {job_id} waiting for GPU access...")
            async with self._semaphore:
                # Update status to processing
                async with self._lock:
                    job.status = JobStatus.PROCESSING
                    job.started_at = datetime.now()
                    job.queue_position = 0
                    self._update_queue_positions()

                logger.info(f"Job {job_id} started processing")

                # Execute the task
                result = await task()

                # Mark completed
                async with self._lock:
                    job.status = JobStatus.COMPLETED
                    job.completed_at = datetime.now()
                    job.result = result

                logger.info(
                    f"Job {job_id} completed in "
                    f"{(job.completed_at - job.started_at).total_seconds():.2f}s"
                )

        except Exception as e:
            logger.exception(f"Job {job_id} failed: {e}")
            async with self._lock:
                job.status = JobStatus.FAILED
                job.completed_at = datetime.now()
                job.error = str(e)
                self._update_queue_positions()

    def _update_queue_positions(self) -> None:
        """Update queue positions for all queued jobs."""
        position = 1
        for job in self._jobs.values():
            if job.status == JobStatus.QUEUED:
                job.queue_position = position
                position += 1

    def get_job(self, job_id: str) -> Job | None:
        """Get job by ID."""
        return self._jobs.get(job_id)

    def list_jobs(
        self,
        status: JobStatus | None = None,
        limit: int = 50,
    ) -> list[Job]:
        """
        List jobs with optional status filter.

        Args:
            status: Filter by status
            limit: Maximum number of jobs to return

        Returns:
            List of jobs (newest first)
        """
        jobs = list(reversed(self._jobs.values()))

        if status:
            jobs = [j for j in jobs if j.status == status]

        return jobs[:limit]

    def get_queue_stats(self) -> dict:
        """Get queue statistics."""
        return {
            "queued": self.queue_length,
            "processing": self.active_jobs,
            "max_concurrent": self._max_concurrent,
            "max_queue_size": self._max_queue_size,
            "total_jobs": len(self._jobs),
        }

    async def cleanup_old_jobs(self, max_age_hours: int = 24) -> int:
        """
        Remove completed/failed jobs older than max_age_hours.

        Returns:
            Number of jobs cleaned up
        """
        cutoff = datetime.now().timestamp() - (max_age_hours * 3600)
        to_remove = []

        async with self._lock:
            for job_id, job in self._jobs.items():
                if job.status in (JobStatus.COMPLETED, JobStatus.FAILED):
                    if job.completed_at and job.completed_at.timestamp() < cutoff:
                        to_remove.append(job_id)

            for job_id in to_remove:
                del self._jobs[job_id]

        if to_remove:
            logger.info(f"Cleaned up {len(to_remove)} old jobs")

        return len(to_remove)


# Global job queue instance
_job_queue: JobQueue | None = None


def get_job_queue() -> JobQueue:
    """Get or create the job queue singleton."""
    global _job_queue
    if _job_queue is None:
        _job_queue = JobQueue(max_concurrent=1, max_queue_size=100)
    return _job_queue
