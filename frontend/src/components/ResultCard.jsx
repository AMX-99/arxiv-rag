/**
 * Displays a single retrieved chunk with its metadata and relevance score.
 *
 * @param {{ result: {uid: string, text: string, score: number, doc_id: string, metadata: Object} }} props
 */
export default function ResultCard({ result }) {
  const { uid, text, score, doc_id, metadata } = result;
  const title = metadata?.title || doc_id;
  const authors = metadata?.authors?.slice(0, 3).join(", ") ?? "";
  const categories = metadata?.categories?.slice(0, 3) ?? [];
  const published = metadata?.published ? metadata.published.slice(0, 10) : null;

  return (
    <article className="border border-gray-800 rounded-lg p-5 space-y-3
                         hover:border-gray-600 transition-colors bg-gray-900/30">

      {/* Header row */}
      <div className="flex items-start justify-between gap-4">
        <h3 className="text-sm font-semibold text-indigo-300 leading-snug line-clamp-2">
          {title}
        </h3>
        <span className="shrink-0 font-mono text-xs text-gray-500 tabular-nums pt-0.5">
          {score.toFixed(4)}
        </span>
      </div>

      {/* Authors & date */}
      {(authors || published) && (
        <p className="text-xs text-gray-500">
          {authors && <span>{authors}</span>}
          {authors && published && <span className="mx-1.5">·</span>}
          {published && <span>{published}</span>}
        </p>
      )}

      {/* Chunk text */}
      <p className="text-sm text-gray-300 leading-relaxed line-clamp-5">{text}</p>

      {/* Footer: tags */}
      <div className="flex flex-wrap items-center gap-1.5 pt-1">
        <span className="text-xs bg-gray-800 text-gray-500 px-2 py-0.5 rounded font-mono">
          {uid}
        </span>
        {categories.map((cat) => (
          <span
            key={cat}
            className="text-xs bg-gray-800/60 text-gray-600 px-2 py-0.5 rounded"
          >
            {cat}
          </span>
        ))}
      </div>
    </article>
  );
}
