FROM python:3.12.3

# Creates non-root user
RUN useradd -m appuser

WORKDIR /app

# Installs Tesseract OCR and dependencies
RUN apt-get update && apt-get install -y \
    tesseract-ocr \
    libtesseract-dev \
    libleptonica-dev \
    pkg-config \
    tesseract-ocr-eng \
    && rm -rf /var/lib/apt/lists/*

# Copies requirements and installs dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# Pre-download the RAG embedding model
RUN python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("BAAI/bge-large-en-v1.5", local_dir="/opt/models/bge-large-en-v1.5")
PY

# Build-time downloads may retain owner-only modes; runtime uses appuser.
RUN chmod -R a+rX /opt/models/bge-large-en-v1.5

ENV EMBEDDING_MODEL_PATH=/opt/models/bge-large-en-v1.5

# Install the official Nemotron package and pinned local weights during build.
COPY ingestion_pipeline/setup_nemotron.py /tmp/setup_nemotron.py
RUN python /tmp/setup_nemotron.py --source-dir /opt/models/nemotron-page-elements-v3 --install
ENV NEMOTRON_SOURCE_PATH=/opt/models/nemotron-page-elements-v3
ENV NEMOTRON_WEIGHTS_PATH=/opt/models/nemotron-page-elements-v3/nemotron_page_elements_v3/weights.pth

# Copies project files
COPY . .

# Switches to non-root user
USER appuser

# Starts bash by default
CMD ["bash"]
