# WhisperX Transcription API - Project Notes

## Architecture

- **FastAPI** REST API with Pydantic v2 models
- **WhisperX** for word-level accurate transcription
- **Docker** with NVIDIA CUDA runtime for GPU acceleration
- **GitHub Actions** CI/CD for building and pushing images to GHCR

## Key Files

- `app/main.py` - FastAPI entrypoint with lifespan management
- `app/services/transcription.py` - WhisperX service layer (model loading, transcription)
- `app/api/transcribe.py` - Transcription endpoints
- `app/models/transcription.py` - Pydantic schemas for request/response

## Running

```bash
# Production (prebuilt image)
docker compose up -d

# Development (local build)
docker compose -f docker-compose.dev.yml up --build

# With Cloudflare tunnel
docker compose --profile tunnel up -d
```

## API Docs

- Swagger: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc
- OpenAPI: http://localhost:8000/openapi.json

## GPU Memory Issues

Reduce `BATCH_SIZE` or use `COMPUTE_TYPE=int8` or smaller model.
