"use client";

import { useState } from "react";

interface RetrievedContextProps {
  chunks: string[];
}

export default function RetrievedContext({ chunks }: RetrievedContextProps) {
  const [expanded, setExpanded] = useState(false);

  if (chunks.length === 0) return null;

  return (
    <section
      className="mt-2 rounded-xl border border-amber-200 bg-amber-50 text-xs"
      aria-label="Retrieved context"
    >
      <button
        className="flex w-full items-center justify-between px-4 py-2 font-medium text-amber-800 hover:bg-amber-100 rounded-xl focus:outline-none focus:ring-2 focus:ring-amber-400"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
      >
        <span>📄 Retrieved context ({chunks.length} {chunks.length === 1 ? "source" : "sources"})</span>
        <span aria-hidden="true">{expanded ? "▲" : "▼"}</span>
      </button>

      {expanded && (
        <ul className="divide-y divide-amber-200 px-4 pb-3">
          {chunks.map((chunk, i) => (
            <li key={i} className="py-2">
              <p className="text-amber-900 leading-relaxed whitespace-pre-wrap">{chunk}</p>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
