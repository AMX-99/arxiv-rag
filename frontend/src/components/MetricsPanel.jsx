const STRATEGY_LABELS = {
  dense:          "Dense",
  bm25:           "BM25",
  hybrid:         "Hybrid + RRF",
  hybrid_rerank:  "Hybrid + RRF + Rerank",
};

/**
 * Displays per-query latency and result count after a search completes.
 *
 * @param {{ latency: number, strategy: string, count: number }} props
 */
export default function MetricsPanel({ latency, strategy, count }) {
  const label = STRATEGY_LABELS[strategy] ?? strategy;
  const color = latency < 50 ? "text-green-400" : latency < 200 ? "text-yellow-400" : "text-orange-400";

  return (
    <div className="flex flex-wrap gap-x-6 gap-y-1 text-xs font-mono
                    text-gray-500 border-b border-gray-800 pb-4">
      <span>
        <span className="text-gray-400">strategy </span>
        <span className="text-gray-300">{label}</span>
      </span>
      <span>
        <span className="text-gray-400">results </span>
        <span className="text-gray-300">{count}</span>
      </span>
      <span>
        <span className="text-gray-400">latency </span>
        <span className={color}>{latency.toFixed(1)} ms</span>
      </span>
    </div>
  );
}
