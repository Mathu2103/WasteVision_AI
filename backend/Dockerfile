FROM python:3.12-slim AS base

WORKDIR /app

# Install curl for container health checks
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY backend/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend application source
COPY backend/app ./app

# Copy trained production model checkpoint
COPY ml/artifacts/mobilenet_best.pth ./ml/artifacts/mobilenet_best.pth

# Create data directory for SQLite database persistence
RUN mkdir -p /app/data

# Environment configuration
ENV PYTHONUNBUFFERED=1 \
    MODEL_CHECKPOINT_PATH=/app/ml/artifacts/mobilenet_best.pth \
    DATABASE_PATH=/app/data/predictions.db

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
  CMD curl -f http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
