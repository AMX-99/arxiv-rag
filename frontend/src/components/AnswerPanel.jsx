/**
 * Shows the LLM-generated answer above the source chunks.
 * @param {{ answer: string, loading: boolean }} props
 */
export default function AnswerPanel({ answer, loading }) {
  if (loading) {
    return (
      <div className="border border-indigo-900/50 rounded-lg p-5 bg-indigo-950/20 animate-pulse">
        <div className="h-3 bg-indigo-900/40 rounded w-1/4 mb-3" />
        <div className="space-y-2">
          <div className="h-2 bg-indigo-900/30 rounded w-full" />
          <div className="h-2 bg-indigo-900/30 rounded w-5/6" />
          <div className="h-2 bg-indigo-900/30 rounded w-4/6" />
        </div>
      </div>
    );
  }

  if (!answer) return null;

  return (
    <div className="border border-indigo-800/60 rounded-lg p-5 bg-indigo-950/20 space-y-2">
      <p className="text-xs text-indigo-400 font-mono uppercase tracking-wider">
        Generated answer
      </p>
      <p className="text-sm text-gray-200 leading-relaxed whitespace-pre-wrap">{answer}</p>
    </div>
  );
}
