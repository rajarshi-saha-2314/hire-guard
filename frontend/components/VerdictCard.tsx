import type { AnalysisPath, AnalyzeResponse, Evidence, VerdictLabel } from "@/lib/types";

const VERDICT_STYLES: Record<
  VerdictLabel,
  { badge: string; bar: string; border: string; heading: string }
> = {
  SAFE: {
    badge: "bg-emerald-100 text-emerald-900 ring-emerald-600/30",
    bar: "bg-emerald-600",
    border: "border-emerald-200",
    heading: "Looks safe",
  },
  SUSPICIOUS: {
    badge: "bg-amber-100 text-amber-900 ring-amber-600/30",
    bar: "bg-amber-500",
    border: "border-amber-200",
    heading: "Be careful",
  },
  SCAM: {
    badge: "bg-red-100 text-red-900 ring-red-600/30",
    bar: "bg-red-600",
    border: "border-red-200",
    heading: "Likely a scam",
  },
};

const PATH_LABELS: Record<AnalysisPath, string> = {
  fast_scam: "Rules and ML model (clear scam signals)",
  fast_safe: "Rules and ML model (no scam signals)",
  llm: "Rules, ML model and AI review",
};

const SOURCE_LABELS: Record<string, string> = {
  curated: "Known scam pattern",
  official: "Official advisory",
  dataset: "Example from a scam dataset",
  user_report: "Reported by a user",
};

function percent(value: number): string {
  return `${Math.round(value * 100)}%`;
}

function EvidenceItem({ item }: { item: Evidence }) {
  return (
    <li className="rounded-lg border border-zinc-200 bg-zinc-50 p-3">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <p className="font-medium text-zinc-900">
          {item.source_url ? (
            <a
              href={item.source_url}
              target="_blank"
              rel="noopener noreferrer"
              className="underline decoration-zinc-400 underline-offset-2 hover:decoration-zinc-900"
            >
              {item.title}
            </a>
          ) : (
            item.title
          )}
        </p>
        <span className="text-xs text-zinc-600">
          {SOURCE_LABELS[item.source_type] ?? item.source_type} · {percent(item.similarity)}{" "}
          match
        </span>
      </div>
      <p className="mt-1 text-sm text-zinc-700">{item.snippet}</p>
    </li>
  );
}

export function VerdictCard({ result }: { result: AnalyzeResponse }) {
  const style = VERDICT_STYLES[result.verdict];

  return (
    <article
      aria-labelledby="verdict-heading"
      className={`rounded-2xl border ${style.border} bg-white p-5 shadow-sm sm:p-6`}
    >
      <header className="flex flex-wrap items-center gap-3">
        <span
          className={`inline-flex items-center rounded-full px-3 py-1 text-sm font-semibold ring-1 ring-inset ${style.badge}`}
        >
          {result.verdict}
        </span>
        <h2 id="verdict-heading" className="text-xl font-semibold text-zinc-900">
          {style.heading}
        </h2>
        {result.cached && (
          <span className="text-xs text-zinc-500">(answered from a recent identical check)</span>
        )}
      </header>

      <div className="mt-4">
        <div className="flex justify-between text-sm text-zinc-700">
          <span id="confidence-label">Confidence</span>
          <span>{percent(result.confidence)}</span>
        </div>
        <div
          role="meter"
          aria-labelledby="confidence-label"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(result.confidence * 100)}
          className="mt-1 h-2.5 w-full overflow-hidden rounded-full bg-zinc-200"
        >
          <div
            className={`h-full rounded-full ${style.bar}`}
            style={{ width: percent(result.confidence) }}
          />
        </div>
      </div>

      <p className="mt-4 leading-relaxed text-zinc-800">{result.explanation}</p>

      {result.company_claimed && (
        <p className="mt-2 text-sm text-zinc-600">
          Company named in the message: <span className="font-medium">{result.company_claimed}</span>
        </p>
      )}

      {result.red_flags.length > 0 && (
        <section className="mt-5" aria-labelledby="flags-heading">
          <h3 id="flags-heading" className="font-semibold text-zinc-900">
            Red flags
          </h3>
          <ul className="mt-2 space-y-1.5">
            {result.red_flags.map((flag, index) => (
              <li key={`${flag.rule_id ?? "llm"}-${index}`} className="flex gap-2 text-zinc-800">
                <span aria-hidden="true" className="select-none text-red-600">
                  !
                </span>
                <span>
                  {flag.message}
                  {flag.severity === "hard" && (
                    <span className="ml-2 rounded bg-red-50 px-1.5 py-0.5 text-xs font-medium text-red-800">
                      strong signal
                    </span>
                  )}
                </span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="mt-5" aria-labelledby="evidence-heading">
        <h3 id="evidence-heading" className="font-semibold text-zinc-900">
          Evidence
        </h3>
        {result.evidence.length > 0 ? (
          <ul className="mt-2 space-y-2">
            {result.evidence.map((item) => (
              <EvidenceItem key={item.chunk_id} item={item} />
            ))}
          </ul>
        ) : (
          <p className="mt-1 text-sm text-zinc-600">
            {result.evidence_note ?? "No matching known scam pattern found."}
          </p>
        )}
      </section>

      <footer className="mt-5 space-y-1 border-t border-zinc-100 pt-3 text-xs text-zinc-500">
        <p>
          Checked by: {PATH_LABELS[result.path]} · ML scam score {percent(result.ml_score)}
        </p>
        {result.guardrail_notes.length > 0 && (
          <ul aria-label="Guardrail notes" className="list-inside list-disc">
            {result.guardrail_notes.map((note) => (
              <li key={note}>{note}</li>
            ))}
          </ul>
        )}
      </footer>
    </article>
  );
}
