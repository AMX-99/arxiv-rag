import { useState } from "react";
import SearchBar from "./components/SearchBar";
import AnswerPanel from "./components/AnswerPanel";
import ResultCard from "./components/ResultCard";
import MetricsPanel from "./components/MetricsPanel";
import { search } from "./api/client";

export default function App() {
  const [results, setResults]         = useState([]);
  const [answer, setAnswer]           = useState(null);
  const [latency, setLatency]         = useState(null);
  const [strategy, setStrategy]       = useState("hybrid_rerank");
  const [loading, setLoading]         = useState(false);
  const [error, setError]             = useState(null);
  const [hasSearched, setHasSearched] = useState(false);

  const handleSearch = async (query) => {
    setLoading(true);
    setError(null);
    setAnswer(null);
    try {
      const data = await search({ query, strategy, top_k: 5, generate: true });
      setResults(data.results);
      setAnswer(data.answer ?? null);
      setLatency(data.latency_ms);
      setHasSearched(true);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-gray-950 text-gray-100 font-mono">

      <header className="border-b border-gray-800/60 px-6 py-4 flex items-center justify-between">
        <div>
          <h1 className="text-lg font-semibold tracking-tight">
            ArXiv RAG
            <span className="text-indigo-400 font-normal ml-2 text-sm">// hybrid retrieval + generation</span>
          </h1>
        </div>
        <span className="text-xs text-gray-600">CS / ML corpus</span>
      </header>

      <main className="max-w-3xl mx-auto px-6 py-10 space-y-6">

        <SearchBar
          onSearch={handleSearch}
          strategy={strategy}
          onStrategyChange={setStrategy}
          loading={loading}
        />

        {error && (
          <div className="bg-red-900/20 border border-red-800 rounded-md px-4 py-3 text-red-400 text-sm">
            {error}
          </div>
        )}

        {latency !== null && !error && (
          <MetricsPanel latency={latency} strategy={strategy} count={results.length} />
        )}

        {/* Generated answer */}
        <AnswerPanel answer={answer} loading={loading && hasSearched} />

        {/* Source chunks */}
        {results.length > 0 && (
          <div className="space-y-1">
            <p className="text-xs text-gray-600 font-mono pb-2">source chunks</p>
            <div className="space-y-3">
              {results.map((result) => (
                <ResultCard key={result.uid} result={result} />
              ))}
            </div>
          </div>
        )}

        {hasSearched && !loading && results.length === 0 && !error && (
          <p className="text-center text-gray-600 text-sm py-10">
            No results found. Try a different query.
          </p>
        )}

        {!hasSearched && !loading && (
          <p className="text-center text-gray-700 text-sm py-10">
            Ask a question about CS/ML research. Answers are grounded in ArXiv papers.
          </p>
        )}
      </main>
    </div>
  );
}
