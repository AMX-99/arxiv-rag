"""ArXiv paper loader with PDF text extraction via PyMuPDF.

Downloads papers from the ArXiv API using the official ``arxiv`` Python
client, extracts full text from PDFs with PyMuPDF, and provides helpers for
JSONL-based caching so the expensive download step is only paid once.
"""
from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

import arxiv
import fitz  # pymupdf
from loguru import logger
from tqdm import tqdm

from src.config import Settings, get_settings
from src.exceptions import IngestionError


@dataclass
class ArxivPaper:
    """Structured representation of a single ArXiv paper."""

    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    categories: list[str]
    published: str       # ISO-8601 string
    body_text: str       # PDF-extracted text; empty string on extraction failure

    def to_dict(self) -> dict:  # type: ignore[type-arg]
        return asdict(self)

    @property
    def full_text(self) -> str:
        """Concatenate abstract and body for downstream chunking."""
        parts = [self.abstract, self.body_text]
        return "\n\n".join(p for p in parts if p.strip())


class ArxivLoader:
    """
    Fetches CS/ML papers from the ArXiv API and extracts their text content.

    Rate-limiting
    -------------
    ArXiv's bulk-access guidelines ask for ≥ 3 s between requests.
    The ``arxiv.Client`` ``delay_seconds`` parameter enforces this.

    Caching
    -------
    Use ``save_to_jsonl`` after the first fetch, then ``load_from_jsonl``
    on subsequent runs to avoid re-downloading.
    """

    _RATE_LIMIT_SECONDS: float = 3.0

    def __init__(self, settings: Settings | None = None) -> None:
        self._cfg = settings or get_settings()
        self._client = arxiv.Client(
            page_size=100,
            delay_seconds=self._RATE_LIMIT_SECONDS,
            num_retries=3,
        )

    # ── Public API ────────────────────────────────────────────────────────────

    def fetch(self, max_results: int | None = None) -> Iterator[ArxivPaper]:
        """
        Yield ArxivPaper objects by querying the ArXiv API.

        Args:
            max_results: Override ``Settings.arxiv_max_papers``.

        Yields:
            One ArxivPaper per result.  Papers whose PDFs cannot be parsed
            are still yielded with ``body_text=""`` so they contribute their
            abstracts to the index.
        """
        n = max_results or self._cfg.arxiv_max_papers
        search = arxiv.Search(
            query=self._cfg.arxiv_query,
            max_results=n,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )

        for result in tqdm(self._client.results(search), total=n, desc="Fetching ArXiv"):
            try:
                body = self._extract_pdf_text(result)
            except Exception as exc:
                logger.warning(
                    "PDF extraction failed for {id}: {err}",
                    id=result.entry_id,
                    err=exc,
                )
                body = ""

            yield ArxivPaper(
                arxiv_id=result.entry_id.split("/")[-1],
                title=result.title.replace("\n", " "),
                authors=[a.name for a in result.authors],
                abstract=result.summary.replace("\n", " "),
                categories=result.categories,
                published=result.published.isoformat(),
                body_text=body,
            )

    def load_from_jsonl(self, path: Path) -> list[ArxivPaper]:
        """Load pre-fetched papers from a JSONL cache file."""
        if not path.exists():
            raise IngestionError(f"Cache file not found: {path}")
        papers: list[ArxivPaper] = []
        with path.open() as fh:
            for line in fh:
                papers.append(ArxivPaper(**json.loads(line)))
        logger.info("Loaded {} papers from {}.", len(papers), path)
        return papers

    def save_to_jsonl(self, papers: Iterator[ArxivPaper], path: Path) -> int:
        """Persist fetched papers as JSONL for reproducible re-indexing.

        Args:
            papers: Iterator of ArxivPaper (consumed once).
            path: Destination file path (parent dirs are created).

        Returns:
            Number of papers written.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        count = 0
        with path.open("w") as fh:
            for paper in papers:
                fh.write(json.dumps(paper.to_dict()) + "\n")
                count += 1
        logger.info("Saved {} papers to {}.", count, path)
        return count

    # ── Private helpers ───────────────────────────────────────────────────────

    def _extract_pdf_text(self, result: arxiv.Result) -> str:
        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = result.download_pdf(dirpath=tmp)
            return self._parse_pdf(Path(pdf_path))

    @staticmethod
    def _parse_pdf(path: Path) -> str:
        """Extract and lightly clean text from a PDF using PyMuPDF."""
        doc = fitz.open(path)
        pages: list[str] = []
        for page in doc:
            text = page.get_text("text")
            # Collapse whitespace and remove ligature artefacts
            text = " ".join(text.split())
            if text:
                pages.append(text)
        doc.close()
        return "\n\n".join(pages)
