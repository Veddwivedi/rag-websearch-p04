FROM python:3.11-slim
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY data/ ./data/
COPY streamlit_app.py .

EXPOSE 8003 8501

# Healthcheck: FastAPI /health must return 200 before compose marks the container healthy.
# Uses Python stdlib — no curl needed in the slim image.
HEALTHCHECK --interval=15s --timeout=5s --start-period=45s --retries=4 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8003/health')" || exit 1

# Run ingestion only if ChromaDB doesn't exist, then always start FastAPI.
# `;` (not `&&`) before uvicorn so the server starts even if ingestion fails
# (e.g. Ollama temporarily unavailable — operator can re-run ingest manually).
CMD ["sh", "-c", \
  "[ -d 'chroma_db' ] && echo 'ChromaDB exists, skipping ingest' \
   || python -m app.ingest; \
   uvicorn app.api:app --host 0.0.0.0 --port 8003"]
