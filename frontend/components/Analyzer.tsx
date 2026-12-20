"use client";

import { useEffect, useId, useRef, useState } from "react";

import { ApiError, analyzeText } from "@/lib/api";
import { EXAMPLES } from "@/lib/examples";
import { type AnalyzeResponse, MAX_CHARS, MIN_CHARS } from "@/lib/types";

import { ReportButton } from "./ReportButton";
import { VerdictCard } from "./VerdictCard";

// After this long without an answer, the backend is most likely waking up from sleep.
const SLOW_REQUEST_MS = 5_000;

interface Result {
  response: AnalyzeResponse;
  text: string; // the exact text that was analyzed, for the report button
}

export function Analyzer() {
  const [text, setText] = useState("");
  const [loading, setLoading] = useState(false);
  const [slow, setSlow] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const textareaId = useId();
  const counterId = useId();

  useEffect(() => () => abortRef.current?.abort(), []);

  useEffect(() => {
    if (!loading) return;
    const timer = setTimeout(() => setSlow(true), SLOW_REQUEST_MS);
    return () => clearTimeout(timer);
  }, [loading]);

  const length = text.trim().length;
  const tooShort = length < MIN_CHARS;
  const tooLong = text.length > MAX_CHARS;
  const canSubmit = !loading && !tooShort && !tooLong;

  async function handleSubmit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSubmit) return;

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    const submitted = text;
    setLoading(true);
    setSlow(false);
    setError(null);
    setResult(null);
    try {
      const response = await analyzeText(submitted, controller.signal);
      setResult({ response, text: submitted });
    } catch (err) {
      if (controller.signal.aborted) return;
      setError(err instanceof ApiError ? err.message : "Something went wrong. Please try again.");
    } finally {
      if (abortRef.current === controller) {
        setLoading(false);
        setSlow(false);
      }
    }
  }

  function loadExample(exampleText: string) {
    setText(exampleText);
    setError(null);
    setResult(null);
  }

  return (
    <div className="space-y-6">
      <form onSubmit={handleSubmit} className="space-y-3">
        <div className="flex items-baseline justify-between">
          <label htmlFor={textareaId} className="font-medium text-zinc-900">
            Paste the job post or offer message
          </label>
          <span
            id={counterId}
            className={`text-sm tabular-nums ${tooLong ? "font-medium text-red-700" : "text-zinc-500"}`}
          >
            {text.length.toLocaleString("en-IN")} / {MAX_CHARS.toLocaleString("en-IN")}
          </span>
        </div>
        <textarea
          id={textareaId}
          value={text}
          onChange={(event) => setText(event.target.value)}
          aria-describedby={counterId}
          aria-invalid={tooLong}
          rows={9}
          placeholder="e.g. a WhatsApp message offering a work-from-home job…"
          className="block w-full resize-y rounded-xl border border-zinc-300 bg-white p-3 text-zinc-900 shadow-sm placeholder:text-zinc-400 focus:border-zinc-900 focus:outline-none focus:ring-2 focus:ring-zinc-900/20"
        />
        {length > 0 && tooShort && (
          <p className="text-sm text-zinc-600">Enter at least {MIN_CHARS} characters.</p>
        )}
        {tooLong && (
          <p className="text-sm text-red-700">
            The message is too long. Shorten it to {MAX_CHARS.toLocaleString("en-IN")} characters.
          </p>
        )}

        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-sm text-zinc-600">Try an example:</span>
            {EXAMPLES.map((example) => (
              <button
                key={example.label}
                type="button"
                onClick={() => loadExample(example.text)}
                disabled={loading}
                className="rounded-full border border-zinc-300 bg-white px-3 py-1 text-sm text-zinc-800 hover:bg-zinc-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-zinc-900 disabled:opacity-60"
              >
                {example.label}
              </button>
            ))}
          </div>
          <button
            type="submit"
            disabled={!canSubmit}
            aria-disabled={!canSubmit}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-zinc-900 px-5 py-2.5 font-semibold text-white hover:bg-zinc-700 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-zinc-900 disabled:cursor-not-allowed disabled:bg-zinc-400"
          >
            {loading && (
              <span
                aria-hidden="true"
                className="h-4 w-4 animate-spin rounded-full border-2 border-white/40 border-t-white"
              />
            )}
            {loading ? "Analyzing…" : "Analyze"}
          </button>
        </div>
      </form>

      <div aria-live="polite" className="space-y-4">
        {loading && slow && (
          <p role="status" className="rounded-lg bg-zinc-100 p-3 text-sm text-zinc-700">
            Waking up the server, this can take up to a minute…
          </p>
        )}
        {error && (
          <p role="alert" className="rounded-lg bg-red-50 p-3 text-sm text-red-800">
            {error}
          </p>
        )}
        {result && (
          <>
            <VerdictCard result={result.response} />
            <ReportButton
              key={result.response.verdict_id ?? result.text}
              text={result.text}
              verdictId={result.response.verdict_id}
            />
          </>
        )}
      </div>
    </div>
  );
}
