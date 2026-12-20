"use client";

import { useState } from "react";

import { ApiError, reportMessage } from "@/lib/api";

type Status = "idle" | "sending" | "sent" | "error";

export function ReportButton({ text, verdictId }: { text: string; verdictId: string | null }) {
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState<string | null>(null);

  async function handleClick() {
    setStatus("sending");
    setError(null);
    try {
      await reportMessage({ text, user_label: "scam", verdict_id: verdictId });
      setStatus("sent");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Could not send the report.");
      setStatus("error");
    }
  }

  if (status === "sent") {
    return (
      <p role="status" className="text-sm text-zinc-700">
        Thanks for the report. Once a reviewer confirms it, it will help HireGuard recognise
        messages like this one.
      </p>
    );
  }

  return (
    <div className="flex flex-wrap items-center gap-3">
      <button
        type="button"
        onClick={handleClick}
        disabled={status === "sending"}
        className="rounded-lg border border-zinc-300 bg-white px-4 py-2 text-sm font-medium text-zinc-800 hover:bg-zinc-50 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-zinc-900 disabled:cursor-not-allowed disabled:opacity-60"
      >
        {status === "sending" ? "Sending…" : "Report this as a scam"}
      </button>
      {error && (
        <p role="alert" className="text-sm text-red-700">
          {error}
        </p>
      )}
    </div>
  );
}
