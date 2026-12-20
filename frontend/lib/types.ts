// Mirrors backend/app/schemas/analyze.py and backend/app/api/routes/reports.py.
// Keep the two in sync when the API changes.

export type VerdictLabel = "SAFE" | "SUSPICIOUS" | "SCAM";

export type AnalysisPath = "fast_scam" | "fast_safe" | "llm";

export interface RedFlag {
  message: string;
  source: "rule" | "llm";
  rule_id: string | null;
  severity: "hard" | "soft" | null;
}

export interface Evidence {
  chunk_id: string;
  title: string;
  source_type: string; // curated | dataset | official | user_report
  source_url: string | null; // only real, stored URLs; never generated
  snippet: string;
  similarity: number;
}

export interface AnalyzeResponse {
  verdict_id: string | null;
  verdict: VerdictLabel;
  confidence: number;
  red_flags: RedFlag[];
  evidence: Evidence[];
  evidence_note: string | null;
  explanation: string;
  path: AnalysisPath;
  llm_used: boolean;
  ml_score: number;
  guardrail_notes: string[];
  company_claimed: string | null;
  cached: boolean;
  trace_id: string | null;
}

export interface ReportRequest {
  text: string;
  user_label: "scam" | "legit";
  verdict_id?: string | null;
}

export interface ReportResponse {
  id: string;
  review_status: "pending"; // reports are reviewed by a person before they are used
}

export const MIN_CHARS = 20;
export const MAX_CHARS = 10_000;
