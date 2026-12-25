# ---------------------------------------------------------------------------
# AI-Assisted Identity & Document Screening System (SIH26188) - API container
#
# Ships the Tesseract binary that pytesseract needs and the shared libraries
# opencv-python-headless links against, then bakes the YuNet + SFace weights
# into the image so the first request does not pay a download.
# ---------------------------------------------------------------------------
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_DIR=/app/ml_models

RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libglib2.0-0 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first so that code edits do not invalidate the pip layer.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Face models (~38 MB) are fetched at build time, not committed to git.
COPY download_models.py .
RUN python download_models.py

COPY identity_screening_backend.py .

# Run unprivileged, and give the app a writable home for the SQLite file.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app
USER appuser

ENV PORT=5000 \
    DATABASE_URL=sqlite:////app/data/identity_screening.db
EXPOSE 5000

HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD python -c "import os,urllib.request; \
urllib.request.urlopen(f'http://127.0.0.1:{os.environ[\"PORT\"]}/health', timeout=8)" || exit 1

# One sync worker: OpenCV DNN nets are not safe to call concurrently from
# several threads, and a second worker would mean a second ~50 MB copy of the
# SFace weights. Raise this only alongside more memory.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT} --workers 1 --timeout 120 --access-logfile - identity_screening_backend:app"]
