const BASE_URL = import.meta.env.VITE_API_URL ?? "/api/v1";

/**
 * POST /api/v1/search
 *
 * @param {Object} params
 * @param {string} params.query
 * @param {"dense"|"bm25"|"hybrid"|"hybrid_rerank"} params.strategy
 * @param {number} params.top_k
 * @returns {Promise<{query: string, strategy: string, results: Array, latency_ms: number}>}
 */
export async function search({ query, strategy = "hybrid_rerank", top_k = 5, generate = true }) {
  const response = await fetch(`${BASE_URL}/search`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ query, strategy, top_k, generate }),
  });

  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail ?? `HTTP ${response.status}: ${response.statusText}`);
  }

  return response.json();
}

/**
 * GET /api/v1/health
 * @returns {Promise<{status: string, version: string}>}
 */
export async function healthCheck() {
  const response = await fetch(`${BASE_URL}/health`);
  if (!response.ok) throw new Error(`Health check failed: HTTP ${response.status}`);
  return response.json();
}
