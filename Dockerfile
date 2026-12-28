FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    HF_HOME=/tmp/huggingface \
    SENTENCE_TRANSFORMERS_HOME=/tmp/sentence_transformers

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY data/iso27001_controls.yaml ./data/iso27001_controls.yaml
COPY data/sample_policies/ ./data/sample_policies/
COPY demo/ ./demo/

# Ensure runtime directories are writable under non-root UID (e.g. HF Spaces UID 1000)
RUN mkdir -p /app/data/uploaded /app/vectorstore /tmp/huggingface /tmp/sentence_transformers \
    && chmod -R 777 /app/data/uploaded /app/vectorstore /tmp/huggingface /tmp/sentence_transformers

EXPOSE 7860

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
