import type { AnalyzeResponse, ReportRequest, ReportResponse } from "./types";

// NEXT_PUBLIC_* values are inlined into the client bundle at build time, so changing
// the API URL means rebuilding the frontend (a Vercel redeploy, or a new Docker build).
export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(
  /\/+$/,
  "",
);

// The free backend sleeps when idle and a cold start can take about a minute, so the
// client waits well beyond that before giving up.
const REQUEST_TIMEOUT_MS = 90_000;

export class ApiError extends Error {
  readonly status: number;

  constructor(status: number, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

function describeError(status: number, body: unknown, retryAfter: string | null): string {
  if (status === 429) {
    const wait = retryAfter ? ` Try again in ${retryAfter} seconds.` : " Try again shortly.";
    return `Too many requests.${wait}`;
  }
  if (status === 422) {
    return `The message must be between 20 and 10,000 characters.`;
  }
  if (body && typeof body === "object" && "detail" in body && typeof body.detail === "string") {
    return body.detail;
  }
  return `The server returned an error (${status}). Please try again.`;
}

async function request<T>(path: string, init: RequestInit, signal?: AbortSignal): Promise<T> {
  const timeout = AbortSignal.timeout(REQUEST_TIMEOUT_MS);
  const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;

  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init.headers },
      signal: combined,
    });
  } catch (error) {
    if (timeout.aborted) {
      throw new ApiError(0, "The server took too long to respond. Please try again.");
    }
    if (error instanceof DOMException && error.name === "AbortError") {
      throw error;
    }
    throw new ApiError(0, "Could not reach the HireGuard server. Check your connection.");
  }

  const body: unknown = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(
      response.status,
      describeError(response.status, body, response.headers.get("Retry-After")),
    );
  }
  return body as T;
}

export function analyzeText(text: string, signal?: AbortSignal): Promise<AnalyzeResponse> {
  return request<AnalyzeResponse>(
    "/api/analyze",
    { method: "POST", body: JSON.stringify({ text }) },
    signal,
  );
}

export function reportMessage(report: ReportRequest): Promise<ReportResponse> {
  return request<ReportResponse>("/api/reports", {
    method: "POST",
    body: JSON.stringify(report),
  });
}
