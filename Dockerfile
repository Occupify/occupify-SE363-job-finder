FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    CV_STORAGE_DIR=/app/data/cvs

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq5 \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY crawler/ ./crawler/
COPY services/ ./services/
COPY streaming/ ./streaming/
COPY producer/ ./producer/
COPY ml_training/data_preprocessing.py ml_training/inference.py ./ml_training/
COPY ml_training/graph/ ./ml_training/graph/
COPY ml_training/models/ ./ml_training/models/
COPY data/mappings/ ./data/mappings/
COPY data/sample_jobs.json ./data/sample_jobs.json

RUN useradd --create-home --shell /bin/bash occupify \
    && mkdir -p /app/logs/crawlers /app/data/raw /app/data/cvs /home/occupify/.cache/huggingface \
    && chown -R occupify:occupify /app /home/occupify/.cache

USER occupify

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -sf http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "services.api_serving:app", "--host", "0.0.0.0", "--port", "8000"]
