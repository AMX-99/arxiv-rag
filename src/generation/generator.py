"""Generation module — takes retrieved chunks + query, returns an LLM answer.

This is the "G" in RAG. The retrieved chunks are formatted into a context
block and injected into a prompt, then sent to the LLM. Temperature is kept
low (0.1) since we want factual answers grounded in the retrieved text.

Supports OpenAI-compatible APIs (OpenAI, together.ai, local vllm, etc.)
just by changing LLM_BASE_URL and LLM_MODEL in .env.
"""
from __future__ import annotations

from openai import OpenAI

from src.config import Settings, get_settings
from src.retrieval.base import RetrievedChunk

# TODO: experiment with different prompt formats — this one works ok but
# might be worth trying a more structured format with numbered citations
SYSTEM_PROMPT = (
    "You are a helpful research assistant that answers questions about CS and ML papers. "
    "Answer based only on the provided context. If the context doesn't contain "
    "enough information to answer, say so — don't make things up."
)

PROMPT_TEMPLATE = """Context passages from ArXiv papers:

{context}

---

Question: {query}

Answer:"""


class Generator:
    """Wraps an OpenAI-compatible LLM API for answer generation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._cfg = settings or get_settings()
        self._client = OpenAI(
            api_key=self._cfg.llm_api_key,
            base_url=self._cfg.llm_base_url or None,
        )

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> str:
        """
        Generate an answer for *query* grounded in *chunks*.

        Args:
            query: The user's question.
            chunks: Top-k reranked chunks to use as context (usually 3-5).

        Returns:
            Generated answer string.
        """
        if not chunks:
            return "No relevant passages found to answer this question."

        context = "\n\n".join(
            f"[{i + 1}] {chunk.text}"
            for i, chunk in enumerate(chunks)
        )

        prompt = PROMPT_TEMPLATE.format(context=context, query=query)

        response = self._client.chat.completions.create(
            model=self._cfg.llm_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            max_tokens=512,
            temperature=0.1,  # low temp = more factual, less creative
        )

        return response.choices[0].message.content or ""
