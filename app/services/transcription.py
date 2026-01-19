"""WhisperX transcription service with word-level accuracy."""

import gc
import logging
import time
from pathlib import Path
from typing import TypedDict

import torch

from app.core.config import get_settings
from app.models.transcription import (
    SegmentInfo,
    TranscriptionResponse,
    TranscriptionStatus,
    WordInfo,
)

logger = logging.getLogger(__name__)


class AlignedSegment(TypedDict, total=False):
    """Type definition for aligned segment from WhisperX."""

    start: float
    end: float
    text: str
    words: list[dict[str, float | str]]
    speaker: str | None


class WhisperXService:
    """Service for WhisperX transcription with word-level timestamps."""

    def __init__(self) -> None:
        """Initialize the WhisperX service."""
        self.settings = get_settings()
        self._whisper_model = None
        self._align_model = None
        self._align_metadata = None
        self._diarize_model = None
        self._current_language: str | None = None
        self._model_loaded = False

    @property
    def is_model_loaded(self) -> bool:
        """Check if models are loaded."""
        return self._model_loaded

    @property
    def device(self) -> str:
        """Get current device."""
        return self.settings.device

    @property
    def gpu_available(self) -> bool:
        """Check if GPU is available."""
        return torch.cuda.is_available()

    def load_model(self) -> None:
        """Load the WhisperX model."""
        if self._model_loaded:
            logger.info("Model already loaded")
            return

        try:
            import whisperx

            logger.info(
                f"Loading WhisperX model: {self.settings.whisper_model} on {self.settings.device}"
            )

            self._whisper_model = whisperx.load_model(
                self.settings.whisper_model,
                self.settings.device,
                compute_type=self.settings.compute_type,
                download_root=self.settings.model_cache_dir,
            )

            self._model_loaded = True
            logger.info("WhisperX model loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load WhisperX model: {e}")
            raise RuntimeError(f"Failed to load model: {e}") from e

    def _load_align_model(self, language_code: str) -> None:
        """Load alignment model for specific language."""
        import whisperx

        if self._current_language == language_code and self._align_model is not None:
            return

        logger.info(f"Loading alignment model for language: {language_code}")

        # Unload previous alignment model to free memory
        if self._align_model is not None:
            del self._align_model
            del self._align_metadata
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        self._align_model, self._align_metadata = whisperx.load_align_model(
            language_code=language_code,
            device=self.settings.device,
        )
        self._current_language = language_code

    def _load_diarize_model(self) -> None:
        """Load speaker diarization model."""
        if self._diarize_model is not None:
            return

        if not self.settings.hf_token:
            raise ValueError(
                "HF_TOKEN environment variable required for speaker diarization. "
                "Get your token from https://huggingface.co/settings/tokens"
            )

        import whisperx

        logger.info("Loading diarization model")
        self._diarize_model = whisperx.DiarizationPipeline(
            use_auth_token=self.settings.hf_token,
            device=self.settings.device,
        )

    async def transcribe(
        self,
        audio_path: str | Path,
        language: str | None = None,
        task: str = "transcribe",
        enable_diarization: bool = False,
        min_speakers: int | None = None,
        max_speakers: int | None = None,
        word_timestamps: bool = True,
        return_char_alignments: bool = False,
    ) -> TranscriptionResponse:
        """
        Transcribe audio file with word-level accuracy.

        Args:
            audio_path: Path to the audio file
            language: Language code (auto-detected if None)
            task: 'transcribe' or 'translate'
            enable_diarization: Enable speaker diarization
            min_speakers: Minimum speakers for diarization
            max_speakers: Maximum speakers for diarization
            word_timestamps: Include word-level timestamps
            return_char_alignments: Include character alignments

        Returns:
            TranscriptionResponse with word-level timestamps
        """
        import whisperx

        if not self._model_loaded:
            self.load_model()

        start_time = time.time()
        audio_path = Path(audio_path)

        try:
            # Load audio
            logger.info(f"Loading audio: {audio_path}")
            audio = whisperx.load_audio(str(audio_path))
            duration = len(audio) / 16000  # WhisperX uses 16kHz

            # Check duration limit
            max_seconds = self.settings.max_audio_duration_seconds
            if duration > max_seconds:
                raise ValueError(
                    f"Audio duration ({duration:.1f}s) exceeds maximum "
                    f"({self.settings.max_duration_audio_file_minutes} minutes)"
                )

            # Transcribe
            logger.info("Starting transcription")
            transcribe_options: dict[str, str | int | None] = {"task": task}
            if language:
                transcribe_options["language"] = language

            result = self._whisper_model.transcribe(
                audio,
                batch_size=self.settings.batch_size,
                **transcribe_options,
            )

            detected_language = result.get("language", language or "en")
            language_prob = result.get("language_probability")

            # Align for word-level timestamps
            segments: list[SegmentInfo] = []

            if word_timestamps and result.get("segments"):
                logger.info("Aligning transcription for word-level timestamps")
                self._load_align_model(detected_language)

                aligned_result = whisperx.align(
                    result["segments"],
                    self._align_model,
                    self._align_metadata,
                    audio,
                    self.settings.device,
                    return_char_alignments=return_char_alignments,
                )

                # Apply speaker diarization if requested
                if enable_diarization:
                    logger.info("Applying speaker diarization")
                    self._load_diarize_model()

                    diarize_segments = self._diarize_model(
                        audio,
                        min_speakers=min_speakers,
                        max_speakers=max_speakers,
                    )

                    aligned_result = whisperx.assign_word_speakers(
                        diarize_segments, aligned_result
                    )

                # Build response segments
                for seg in aligned_result.get("segments", []):
                    words = []
                    for word_info in seg.get("words", []):
                        # Handle missing timestamps (can happen at segment boundaries)
                        if "start" not in word_info or "end" not in word_info:
                            continue

                        words.append(
                            WordInfo(
                                word=word_info.get("word", ""),
                                start=word_info.get("start", 0.0),
                                end=word_info.get("end", 0.0),
                                score=word_info.get("score", 0.0),
                            )
                        )

                    segments.append(
                        SegmentInfo(
                            start=seg.get("start", 0.0),
                            end=seg.get("end", 0.0),
                            text=seg.get("text", "").strip(),
                            words=words,
                            speaker=seg.get("speaker"),
                        )
                    )
            else:
                # Without word timestamps, just use segment-level
                for seg in result.get("segments", []):
                    segments.append(
                        SegmentInfo(
                            start=seg.get("start", 0.0),
                            end=seg.get("end", 0.0),
                            text=seg.get("text", "").strip(),
                            words=[],
                            speaker=None,
                        )
                    )

            # Build full text
            full_text = " ".join(seg.text for seg in segments)
            word_count = sum(len(seg.words) for seg in segments)

            processing_time = time.time() - start_time

            logger.info(
                f"Transcription completed: {word_count} words in {processing_time:.2f}s"
            )

            return TranscriptionResponse(
                status=TranscriptionStatus.COMPLETED,
                language=detected_language,
                language_probability=language_prob,
                duration=duration,
                text=full_text,
                segments=segments,
                word_count=word_count,
                processing_time=processing_time,
            )

        except Exception as e:
            logger.error(f"Transcription failed: {e}")
            raise

    def cleanup(self) -> None:
        """Clean up models and free GPU memory."""
        logger.info("Cleaning up WhisperX models")

        if self._whisper_model is not None:
            del self._whisper_model
            self._whisper_model = None

        if self._align_model is not None:
            del self._align_model
            del self._align_metadata
            self._align_model = None
            self._align_metadata = None

        if self._diarize_model is not None:
            del self._diarize_model
            self._diarize_model = None

        self._model_loaded = False
        self._current_language = None

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# Global service instance
_whisperx_service: WhisperXService | None = None


def get_whisperx_service() -> WhisperXService:
    """Get or create the WhisperX service singleton."""
    global _whisperx_service
    if _whisperx_service is None:
        _whisperx_service = WhisperXService()
    return _whisperx_service
