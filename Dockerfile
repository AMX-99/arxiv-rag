FROM python:3.11-slim

# System libraries required by PyMuPDF
RUN apt-get update && apt-get install -y --no-install-recommends \
        libmupdf-dev \
        mupdf-tools \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python dependencies before copying source so Docker can cache the layer
COPY pyproject.toml ./
RUN pip install --no-cache-dir -e "."

COPY src/ ./src/
COPY scripts/ ./scripts/

# Pre-download NLTK punkt data
RUN python -c "import nltk; nltk.download('punkt', quiet=True); nltk.download('punkt_tab', quiet=True)"

EXPOSE 8000

CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
