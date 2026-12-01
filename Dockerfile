FROM python:3.10-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
RUN pip install --no-cache-dir \
    pymupdf \
    pdfplumber \
    chromadb \
    rank-bm25 \
    sentence-transformers \
    groq \
    python-dotenv \
    fastapi \
    uvicorn \
    streamlit \
    requests

# Copy project code and indexes
COPY . .

# Pre-download Hugging Face embedding and reranker models into image cache
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
    SentenceTransformer('BAAI/bge-small-en-v1.5'); \
    CrossEncoder('BAAI/bge-reranker-base')"

ENV HF_HUB_OFFLINE=1
ENV API_URL=http://127.0.0.1:8000

# Render sets $PORT dynamically (defaults to 7860 for HF Spaces)
EXPOSE 7860

CMD ["sh", "-c", "uvicorn src.api:app --host 127.0.0.1 --port 8000 & streamlit run app.py --server.port=${PORT:-7860} --server.address=0.0.0.0 --server.headless=true"]
