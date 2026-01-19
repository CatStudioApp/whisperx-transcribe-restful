# WhisperX Transcription Service
# Optimized for NVIDIA GPU with CUDA support
# Uses uv for fast Python package management

FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04

# Prevent interactive prompts during build
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Set working directory
WORKDIR /app

# Install system dependencies including ffmpeg
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-venv \
    ffmpeg \
    git \
    curl \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create symlinks for python
RUN ln -sf /usr/bin/python3.11 /usr/bin/python && \
    ln -sf /usr/bin/python3.11 /usr/bin/python3

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Set up uv environment
ENV UV_SYSTEM_PYTHON=1
ENV UV_COMPILE_BYTECODE=1

# Copy requirements and install Python dependencies
COPY requirements.txt .

# Install PyTorch with CUDA support first, then other dependencies
RUN uv pip install --no-cache \
    torch==2.1.2 \
    torchaudio==2.1.2 \
    --index-url https://download.pytorch.org/whl/cu121 \
    && uv pip install --no-cache -r requirements.txt

# Create directories for uploads and cache
RUN mkdir -p /app/uploads /app/cache /app/models

# Set HuggingFace cache directory
ENV HF_HOME=/app/models
ENV TORCH_HOME=/app/models

# Copy application code
COPY app/ /app/app/

# Create non-root user for security
RUN useradd -m -u 1000 whisperx && \
    chown -R whisperx:whisperx /app

USER whisperx

# Expose API port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the FastAPI application
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
