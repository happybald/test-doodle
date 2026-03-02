FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential curl && \
    rm -rf /var/lib/apt/lists/*

# Install uv for fast dependency resolution
RUN pip install uv

# Copy dependency spec first (layer caching)
COPY pyproject.toml .
RUN uv pip install --system -e .

# Copy source
COPY src/ ./src/
COPY scripts/ ./scripts/

# Create runtime dirs
RUN mkdir -p data/raw data/processed data/features models chroma_db mlruns

ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
