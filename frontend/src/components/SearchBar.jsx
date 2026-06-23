const STRATEGIES = [
  { value: "dense",          label: "Dense",           hint: "ANN via Qdrant" },
  { value: "bm25",           label: "BM25",            hint: "Keyword search" },
  { value: "hybrid",         label: "Hybrid + RRF",    hint: "Dense ∪ BM25" },
  { value: "hybrid_rerank",  label: "+ Rerank",         hint: "Best quality" },
];

/**
 * @param {{
 *   onSearch: (query: string) => void,
 *   strategy: string,
 *   onStrategyChange: (s: string) => void,
 *   loading: boolean,
 * }} props
 */
export default function SearchBar({ onSearch, strategy, onStrategyChange, loading }) {
  const handleSubmit = (e) => {
    e.preventDefault();
    const query = e.target.elements.query.value.trim();
    if (query) onSearch(query);
  };

  return (
    <div className="space-y-3">
      <form onSubmit={handleSubmit} className="flex gap-2">
        <input
          name="query"
          type="text"
          autoComplete="off"
          spellCheck={false}
          placeholder="e.g. attention mechanism long-range dependencies"
          className="flex-1 bg-gray-900 border border-gray-700 rounded-md px-4 py-2.5
                     text-sm text-gray-100 placeholder-gray-600
                     focus:outline-none focus:ring-1 focus:ring-indigo-500 focus:border-indigo-500
                     transition-colors"
        />
        <button
          type="submit"
          disabled={loading}
          className="shrink-0 bg-indigo-600 hover:bg-indigo-500 active:bg-indigo-700
                     disabled:opacity-40 disabled:cursor-not-allowed
                     px-5 py-2.5 rounded-md text-sm font-medium transition-colors"
        >
          {loading ? "Searching…" : "Search"}
        </button>
      </form>

      {/* Strategy selector */}
      <div className="flex flex-wrap gap-1.5">
        {STRATEGIES.map((s) => (
          <button
            key={s.value}
            type="button"
            title={s.hint}
            onClick={() => onStrategyChange(s.value)}
            className={`px-3 py-1 rounded text-xs border transition-colors ${
              strategy === s.value
                ? "border-indigo-500 bg-indigo-900/40 text-indigo-300 font-medium"
                : "border-gray-700 text-gray-500 hover:border-gray-500 hover:text-gray-400"
            }`}
          >
            {s.label}
          </button>
        ))}
      </div>
    </div>
  );
}
