# HireGuard architecture

HireGuard answers one question, "is this job message a scam?", in three layers. Each layer is cheaper than the next. The LLM, the slowest and most expensive layer, runs only when the cheap layers can't decide.

## Request flow

```mermaid
flowchart TD
    U[User pastes a job message] --> FE[Next.js frontend<br/>Vercel]
    FE -->|POST /api/analyze| RL{Rate limit<br/>10/min per client IP}
    RL -->|over limit| E429[429 Too Many Requests]
    RL --> RED[Redact PII<br/>emails, phone numbers]
    RED --> CK{Verdict cache<br/>key = text + model, prompt, rules versions}
    CK -->|hit| OUT[Response]
    CK -->|miss| G

    subgraph G[LangGraph pipeline: input is already redacted]
        R[Rule engine<br/>R1–R10, hard / soft] --> M[ML score<br/>calibrated TF-IDF + LR]
        M --> K[Retrieve similar scams<br/>pgvector, BGE embeddings]
        K --> RT{Route}
        RT -->|hard rule + ML, or ML very high| FS[Fast SCAM<br/>template answer]
        RT -->|no rules, ML very low,<br/>no KB match| FF[Fast SAFE<br/>template answer]
        RT -->|uncertain| LLM[LLM reasoner<br/>Claude Haiku 5.5, structured output]
        LLM -->|no key / timeout / daily cap /<br/>invalid twice| FB[ML fallback verdict]
        FS --> GR[Guardrails]
        FF --> GR
        LLM --> GR
        FB --> GR
    end

    GR --> DB[(Postgres<br/>redacted verdict row)]
    GR --> CS[Cache store, 24 h]
    GR --> OUT
    G -. spans, tokens, overrides .-> LF[LangFuse<br/>PII-masked]
```

## Components

| Layer | Where | What it does |
|---|---|---|
| Rules | `app/rules/` | Regexes for the classic signs: fees, OTP/PIN requests, WhatsApp-only hiring, urgency, unrealistic pay, no interview, ID documents up front, short links, text that talks to an AI. Hard rules (money or secrets) can never end as SAFE. Negation-aware ("there is **no** fee"). |
| ML | `app/ml/` | TF-IDF (1–2 grams) + logistic regression trained on the Kaggle fake job postings dataset, calibrated with a sigmoid on a validation split. The routing thresholds are chosen on validation and shipped in `metrics.json`. |
| Retrieval | `app/rag/` | 50 curated scam-pattern docs + fraudulent training postings, embedded with `BAAI/bge-small-en-v1.5` into pgvector (HNSW). Patterns and examples are searched separately so examples can't crowd out the explanations. |
| Routing | `app/agent/routing.py` | Fast SCAM: hard rule + ML >= 0.5, or ML alone above the validated threshold. Fast SAFE: no rule hit **and** very low ML **and** no knowledge-base match >= 0.55 (the model is weak on short Indian messages, so it can't clear one alone). Everything else goes to the LLM. |
| LLM | `app/llm/`, `prompts/reasoner.md` | Sees the redacted message inside `<job_post>` tags (untrusted data), the rule hits, the ML score and up to 3 labelled KB chunks; answers in a strict JSON schema. 20 s timeout, daily call cap counted in Redis. |
| Guardrails | `app/guardrails/` | 1. schema check with one retry, else ML fallback · 2. hard rule ⇒ never SAFE · 2b. LLM can't say SAFE if ML >= 0.5, a chunk is >= 0.75 similar, or the text addresses an AI · 3. citations must be real retrieved chunks · 4. SAFE below 0.6 confidence ⇒ SUSPICIOUS. Every override is a note shown to the user and logged to LangFuse. |
| API | `app/api/`, `app/services/` | FastAPI. `POST /api/analyze`, `POST /api/reports` (moderated: reports reach the KB only after `scripts/review_reports.py approve`), `GET /api/verdicts/{id}`, `GET /health` (DB, Redis, model, and the model, prompt and rules versions). |

## Data and privacy

- Emails become `<EMAIL@domain>` (the domain is kept: a Gmail "recruiter" is a signal), phone numbers become `<PHONE>`. Redaction happens before the cache, the graph, the database and tracing. The raw message is never stored or traced.
- The database stores redacted text, the verdict and its evidence. User reports are stored redacted, and only a human approval embeds them into the knowledge base.

## Deployment

```mermaid
flowchart LR
    B[Browser] --> V[Vercel<br/>Next.js]
    B -->|NEXT_PUBLIC_API_URL| R[Render<br/>FastAPI Docker, free plan]
    R --> N[(Neon<br/>Postgres + pgvector<br/>sslmode=require)]
    R --> Up[(Upstash Redis<br/>rediss://)]
    R --> A[Anthropic API]
    R --> L[LangFuse Cloud]
    GH[GitHub Actions<br/>lint, tests, gates] -.->|deploy after checks pass| R
```

The free Render instance sleeps after inactivity. The first request after a sleep takes up to a minute, and the frontend shows "Waking up the server…" after 5 seconds.
