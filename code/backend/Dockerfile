FROM python:3.12.3-slim

WORKDIR /app

# System dependencies required by the ingestion pipeline (OCR) and by building some Python wheels.
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    libtesseract-dev \
    libleptonica-dev \
    pkg-config \
    tesseract-ocr-eng \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download the RAG embedding model during image build.
RUN python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("BAAI/bge-large-en-v1.5", local_dir="/opt/models/bge-large-en-v1.5")
PY

# Keep downloaded model assets readable for non-root runtime configurations.
RUN chmod -R a+rX /opt/models/bge-large-en-v1.5

ENV EMBEDDING_MODEL_PATH=/opt/models/bge-large-en-v1.5

# Install the official Nemotron package and pinned local weights during build.
COPY ingestion_pipeline/setup_nemotron.py /tmp/setup_nemotron.py
RUN python /tmp/setup_nemotron.py --source-dir /opt/models/nemotron-page-elements-v3 --install
ENV NEMOTRON_SOURCE_PATH=/opt/models/nemotron-page-elements-v3
ENV NEMOTRON_WEIGHTS_PATH=/opt/models/nemotron-page-elements-v3/nemotron_page_elements_v3/weights.pth

# Copy the research pipeline packages (ingestion_pipeline / rag_pipeline / agents / llms) AND the backend API.
COPY ingestion_pipeline ./ingestion_pipeline
COPY rag_pipeline ./rag_pipeline
COPY agents ./agents
COPY llms ./llms
COPY backend/app ./backend/app

ENV PYTHONPATH=/app
ENV REPO_ROOT=/app
ENV DATA_DIR=/data
ENV PYTHONUNBUFFERED=1

RUN mkdir -p /data

EXPOSE 8000

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
