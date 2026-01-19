# WhisperX Transcription REST API

A production-ready RESTful API service for audio transcription with **word-level accuracy** using [WhisperX](https://github.com/m-bain/whisperx). Runs on NVIDIA GPU with Docker and includes optional Cloudflare tunnel support for external access.

## Features

- **Word-level timestamps**: Precise start/end times for each transcribed word
- **High accuracy**: WhisperX with wav2vec2 alignment for superior timestamp precision
- **GPU acceleration**: CUDA-optimized for fast transcription
- **Job queue**: Sequential processing prevents GPU OOM errors
- **Async API**: Submit jobs and poll for results
- **Speaker diarization**: Optional multi-speaker identification
- **Multiple languages**: Auto-detection or manual language specification
- **Translation**: Translate any language to English
- **RESTful API**: FastAPI with automatic OpenAPI documentation
- **Docker-ready**: Pre-built images with NVIDIA GPU support
- **Cloudflare tunnel**: Optional secure external access

## Quick Start

### Prerequisites

- Docker with NVIDIA Container Toolkit
- NVIDIA GPU with CUDA support
- `nvidia-smi` working on host

### 1. Clone and Configure

```bash
git clone https://github.com/catstudioapp/whisperx-transcribe-restful.git
cd whisperx-transcribe-restful

# Copy and configure environment
cp .env.example .env
```

### 2. Start the Service

```bash
# Production (uses prebuilt image)
docker compose up -d

# Development (builds locally)
docker compose -f docker-compose.dev.yml up --build
```

### 3. Verify

```bash
# Check health
curl http://localhost:8000/health

# View API docs
open http://localhost:8000/docs
```

## API Documentation

### Interactive Documentation

Once running, access the interactive API documentation:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc
- **OpenAPI JSON**: http://localhost:8000/openapi.json

### Endpoints

#### `POST /api/v1/transcribe` (Sync)

Upload an audio file for transcription with word-level timestamps.
Requests are queued and processed one at a time to prevent GPU OOM.

**Request**

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `file` | File | required | Audio file (MP3, WAV, M4A, FLAC, OGG, WebM, MP4) |
| `language` | string | auto | Language code (e.g., `en`, `de`, `fr`) |
| `task` | string | `transcribe` | `transcribe` or `translate` (to English) |
| `enable_diarization` | bool | false | Enable speaker identification |
| `min_speakers` | int | null | Minimum speakers (1-20) |
| `max_speakers` | int | null | Maximum speakers (1-20) |
| `word_timestamps` | bool | true | Include word-level timestamps |

**Example Request**

```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@audio.mp3" \
  -F "language=en" \
  -F "word_timestamps=true"
```

**Example Response**

```json
{
  "status": "completed",
  "language": "en",
  "language_probability": 0.98,
  "duration": 10.5,
  "text": "Hello world, this is a test transcription.",
  "segments": [
    {
      "start": 0.0,
      "end": 2.5,
      "text": "Hello world, this is a test transcription.",
      "words": [
        {
          "word": "Hello",
          "start": 0.0,
          "end": 0.35,
          "score": 0.95
        },
        {
          "word": "world,",
          "start": 0.4,
          "end": 0.75,
          "score": 0.92
        },
        {
          "word": "this",
          "start": 0.82,
          "end": 1.0,
          "score": 0.98
        },
        {
          "word": "is",
          "start": 1.05,
          "end": 1.15,
          "score": 0.97
        },
        {
          "word": "a",
          "start": 1.2,
          "end": 1.28,
          "score": 0.94
        },
        {
          "word": "test",
          "start": 1.35,
          "end": 1.65,
          "score": 0.96
        },
        {
          "word": "transcription.",
          "start": 1.72,
          "end": 2.45,
          "score": 0.91
        }
      ],
      "speaker": null
    }
  ],
  "word_count": 7,
  "processing_time": 1.234
}
```

#### `GET /health`

Health check endpoint.

**Response**

```json
{
  "status": "healthy",
  "version": "1.0.0",
  "model_loaded": true,
  "gpu_available": true,
  "device": "cuda"
}
```

#### `POST /api/v1/transcribe/async` (Async)

Submit a transcription job and get a job ID immediately. Use for long files or high traffic.

```bash
curl -X POST "http://localhost:8000/api/v1/transcribe/async" \
  -F "file=@long_audio.mp3"
```

**Response**

```json
{
  "id": "550e8400-e29b-41d4-a716-446655440000",
  "status": "queued",
  "queue_position": 2,
  "created_at": "2025-01-18T10:30:00",
  "audio_filename": "long_audio.mp3"
}
```

#### `GET /api/v1/jobs/{job_id}`

Poll for job status and retrieve results.

```bash
curl "http://localhost:8000/api/v1/jobs/550e8400-e29b-41d4-a716-446655440000"
```

#### `GET /api/v1/jobs/stats`

Get queue statistics.

```bash
curl "http://localhost:8000/api/v1/jobs/stats"
```

**Response**

```json
{
  "queued": 2,
  "processing": 1,
  "max_concurrent": 1,
  "max_queue_size": 100,
  "total_jobs": 15
}
```

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_PORT` | `8000` | API server port |
| `LOG_LEVEL` | `INFO` | Logging level |
| `WHISPER_MODEL` | `large-v2` | Model: tiny, base, small, medium, large-v2, large-v3 |
| `COMPUTE_TYPE` | `float16` | Compute type: float16, float32, int8 |
| `BATCH_SIZE` | `16` | Processing batch size (reduce if OOM) |
| `DEVICE` | `cuda` | Device: cuda or cpu |
| `MAX_DURATION_AUDIO_FILE_MINUTES` | `10` | Max audio duration in minutes |
| `ENABLE_DIARIZATION` | `false` | Enable speaker diarization by default |
| `HF_TOKEN` | - | HuggingFace token (required for diarization) |
| `CLOUDFLARE_TUNNEL_TOKEN` | - | Cloudflare tunnel token |

### Model Selection

| Model | Parameters | VRAM | Speed | Quality |
|-------|------------|------|-------|---------|
| `tiny` | 39M | ~1GB | Fastest | Low |
| `base` | 74M | ~1GB | Fast | Fair |
| `small` | 244M | ~2GB | Medium | Good |
| `medium` | 769M | ~5GB | Slow | Better |
| `large-v2` | 1550M | ~10GB | Slowest | Best |
| `large-v3` | 1550M | ~10GB | Slowest | Best |

## Speaker Diarization

To enable speaker identification:

1. Get a HuggingFace token from https://huggingface.co/settings/tokens
2. Accept the user agreement for [pyannote/speaker-diarization](https://huggingface.co/pyannote/speaker-diarization)
3. Set `HF_TOKEN` in your `.env` file

```bash
HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxxxx
```

```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -F "file=@meeting.mp3" \
  -F "enable_diarization=true" \
  -F "min_speakers=2" \
  -F "max_speakers=5"
```

## Cloudflare Tunnel

For secure external access without port forwarding:

1. Create a tunnel at https://one.dash.cloudflare.com/
2. Get your tunnel token
3. Add to `.env`:

```bash
CLOUDFLARE_TUNNEL_TOKEN=your-tunnel-token
```

4. Start with tunnel profile:

```bash
docker compose --profile tunnel up -d
```

## Development

### Build Locally

```bash
docker compose -f docker-compose.dev.yml up --build
```

### Project Structure

```
whisperx-transcribe-restful/
├── app/
│   ├── api/
│   │   ├── health.py       # Health check endpoint
│   │   └── transcribe.py   # Transcription endpoints
│   ├── core/
│   │   └── config.py       # Settings and configuration
│   ├── models/
│   │   └── transcription.py # Pydantic schemas
│   ├── services/
│   │   └── transcription.py # WhisperX service layer
│   └── main.py             # FastAPI application
├── .github/
│   └── workflows/
│       └── docker-build.yml # CI/CD pipeline
├── docker-compose.yml      # Production compose
├── docker-compose.dev.yml  # Development compose
├── Dockerfile
├── requirements.txt
└── README.md
```

## GPU Memory Optimization

If you encounter out-of-memory errors:

1. **Reduce batch size**: `BATCH_SIZE=4`
2. **Use int8 compute**: `COMPUTE_TYPE=int8`
3. **Use smaller model**: `WHISPER_MODEL=medium`
4. **Limit audio duration**: `MAX_AUDIO_DURATION=600`

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- [WhisperX](https://github.com/m-bain/whisperx) - Fast Whisper with word-level timestamps
- [OpenAI Whisper](https://github.com/openai/whisper) - Original speech recognition model
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) - CTranslate2 optimized Whisper
