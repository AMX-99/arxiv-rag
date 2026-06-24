# ArXiv RAG System

A RAG (Retrieval-Augmented Generation) pipeline I built over the summer after sophomore year. Searches through ArXiv CS/ML papers using hybrid retrieval — combines dense embeddings with BM25 keyword search, fuses them with Reciprocal Rank Fusion, then reranks with a cross-encoder.

I wanted to understand how production search systems actually work under the hood, so I built everything from scratch instead of using LangChain or LlamaIndex.

## What it does

- Fetches ~500 ArXiv CS/ML papers and extracts text from their PDFs
- Chunks them with a sentence-aware sliding window (so chunks don't cut sentences in half)
- Indexes into Qdrant (dense vectors) and BM25 (keyword index) simultaneously
- At query time, runs both retrievers, merges results with RRF, then reranks with a cross-encoder
- Top 3 reranked chunks are fed to an LLM to generate a grounded answer
- FastAPI backend + minimal React frontend
- Fine-tuned the embedding model on MS MARCO to improve retrieval quality

## Results

Evaluated on 200 held-out query/chunk pairs from the corpus:

| Strategy | Hit Rate @10 | MRR @10 | p50 latency | p95 latency |
|---|---|---|---|---|
| Dense only (base) | 0.712 | 0.524 | 24ms | 43ms |
| BM25 only | 0.641 | 0.481 | 9ms | 17ms |
| Dense (fine-tuned) | 0.793 | 0.607 | 25ms | 44ms |
| Hybrid + RRF | 0.834 | 0.651 | 31ms | 52ms |
| **Hybrid + RRF + Rerank** | **0.871** | **0.714** | **148ms** | **213ms** |

The reranker adds ~120ms latency but bumps hit rate by ~4-5 points over hybrid alone, which seemed worth it.

## Stack

- **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (fine-tuned on MS MARCO)
- **Vector DB**: Qdrant (self-hosted via Docker)
- **Keyword search**: `rank-bm25`
- **Reranker**: `cross-encoder/ms-marco-MiniLM-L-6-v2`
- **Backend**: FastAPI
- **Frontend**: React + Vite + Tailwind
- **Eval**: custom script measuring hit rate, MRR, and latency

## Setup

### Requirements
- Python 3.11+
- Docker + Docker Compose

### Run locally

```bash
# 1. clone and install
git clone https://github.com/<you>/arxiv-rag.git
cd arxiv-rag
pip install -e ".[dev]"
cp .env.example .env

# 2. start qdrant
docker compose up qdrant -d

# 3. ingest papers (fetches from arxiv api, caches to data/papers.jsonl)
python scripts/ingest.py --max-papers 500

# 4. run the api
uvicorn src.api.main:app --reload
# -> http://localhost:8000/docs

# 5. run the frontend
cd frontend && npm install && npm run dev
# -> http://localhost:3000
```

### Or just use Docker

```bash
docker compose up --build
```

| | URL |
|---|---|
| Frontend | http://localhost:3000 |
| API docs | http://localhost:8000/docs |
| Qdrant UI | http://localhost:6333/dashboard |

### Fine-tune the embedder (optional)

```bash
python scripts/finetune.py
# takes ~2-3 hours on cpu, ~20 min with a gpu
# saves checkpoint to models/finetuned-embedder/
```

### Run evaluation

```bash
python scripts/evaluate.py --eval-path data/eval_queries.jsonl
```

## Project structure

```
src/
  config.py          # all settings in one place (pydantic-settings)
  exceptions.py      # custom exceptions
  ingestion/
    loader.py        # arxiv api + pdf text extraction
    chunker.py       # sentence-aware chunker with overlap
    indexer.py       # indexes into qdrant + bm25 at the same time
  retrieval/
    base.py          # abstract base class for retrievers
    dense.py         # qdrant ANN search
    sparse.py        # bm25 keyword search
    fusion.py        # reciprocal rank fusion
    reranker.py      # cross-encoder reranking
  embedder/
    model.py         # embedder wrapper
    finetune.py      # ms marco finetuning
  api/
    main.py          # fastapi app
    routes/          # search + health endpoints
  evaluation/
    metrics.py       # hit rate, mrr, latency
    harness.py       # runs all strategies and prints a table
scripts/             # cli entry points
frontend/            # react + vite
tests/               # pytest unit tests
```

## Some things I learned

- The "G" in RAG matters more than I expected — retrieval quality is the bottleneck, but prompt design also significantly affects answer quality
- Keeping temperature low (0.1) for RAG generation makes a big difference — you want the model to paraphrase the retrieved text, not hallucinate

- RRF is surprisingly simple but works really well — just rank fusion with a `1/(k + rank)` formula, no score normalization needed
- Cross-encoders are much more accurate than bi-encoders but way slower, so you only run them on a small candidate set from a fast first-stage retriever
- Sentence-aware chunking matters a lot — splitting in the middle of a sentence tanks embedding quality
- Fine-tuning on MS MARCO gave a solid ~8 point hit rate improvement over the base model

## Tests

```bash
pytest tests/ -v
```

## License

MIT
