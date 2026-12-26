# HireGuard

**Paste a job offer, find out if it's a scam.** HireGuard checks job and internship messages for students and freshers in India and answers SAFE, SUSPICIOUS or SCAM, with the red flags it found, similar known scams as evidence, and a plain-English explanation.

**Live demo:** _coming soon_ (frontend on Vercel, API on Render's free plan: the first request after a quiet period can take about a minute while the server wakes up)

## How it works

```mermaid
flowchart LR
    M[Message] --> P[Redact PII]
    P --> R[1. Rules]
    R --> ML[2. ML model]
    ML --> K[Retrieve similar scams]
    K --> D{Clear case?}
    D -->|clearly scam| S[SCAM]
    D -->|clearly fine| F[SAFE]
    D -->|uncertain| L[3. LLM reasoner]
    L --> G[Guardrails]
    S --> G
    F --> G
    G --> V[Verdict + red flags + evidence]
```

Three layers, cheapest first. The LLM only runs when the first two can't settle the case.

1. **Rules:** ten regex rules for the classic signs: registration or "refundable" fees, OTP/PIN/card requests, WhatsApp/Telegram-only hiring, urgency, pay that is too good, no interview, Aadhaar/PAN up front, short links, and text that tries to instruct an AI checker. "Hard" rules (money or secrets) can never end in a SAFE verdict. Negation-aware: "there is **no** registration fee" doesn't fire.
2. **ML model:** TF-IDF + logistic regression trained on ~18k Kaggle job postings, with probabilities calibrated on a validation split. Very high scores go straight to SCAM.
3. **LLM reasoner:** Claude Haiku 5.5 (via LangGraph) sees the redacted message, the rule hits, the ML score and up to three similar known scams from a pgvector knowledge base, and answers in a strict JSON schema with citations.

**Guardrails** then check the answer: schema validation with one retry, then an ML fallback. A hard-rule hit can never be SAFE. The LLM can't say SAFE when the ML model or a close knowledge-base match disagrees, or when the message tries to instruct an AI. Citations must point to chunks that were actually retrieved, and a SAFE verdict below 60% confidence becomes SUSPICIOUS. Every override is shown to the user as a note.

More detail: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · design decisions: [docs/DECISIONS.md](docs/DECISIONS.md) · what broke: [docs/LEARNINGS.md](docs/LEARNINGS.md)

## Tech stack

| Area | Choice |
|---|---|
| API | FastAPI, SQLAlchemy 2, Alembic, Python 3.12 (uv) |
| Pipeline | LangGraph, langchain-anthropic (Claude Haiku 5.5; OpenAI optional) |
| ML | scikit-learn (TF-IDF + logistic regression, sigmoid calibration) |
| Retrieval | Postgres + pgvector (HNSW), fastembed `BAAI/bge-small-en-v1.5` |
| Cache / limits | Redis: 24 h verdict cache (keyed by text + model, prompt and rules versions), per-IP rate limit, daily LLM cap |
| Observability | LangFuse (traces, token cost, prompt versions; PII-masked) |
| Frontend | Next.js 16 (App Router), React 19, Tailwind CSS 4, TypeScript |
| Evals | Custom recall@3 / pipeline evals, RAGAS (faithfulness, context relevance, answer relevancy) judged by the app's own LLM client with local fastembed embeddings |
| Infra | Docker, GitHub Actions, Render, Vercel, Neon, Upstash |

## Run it locally

Needs Docker. From the repo root:

```bash
cp .env.example .env              # optional: add ANTHROPIC_API_KEY to enable the LLM layer
docker compose up -d --build      # Postgres, Redis, API (:8000) and frontend (:3000)
make ingest-docker                # one-time: load the scam-pattern knowledge base
```

Then open http://localhost:3000. Without an API key everything works except the LLM layer: uncertain cases get an ML-based verdict with a note saying so.

**With the dataset** (to retrain or to add real scam postings to the knowledge base): download the Kaggle fake job postings dataset (`fake_job_postings.csv`) into `backend/data/raw/` (it is gitignored, never committed), then run `docker compose run --rm backend-dev python -m scripts.train_model` and `make ingest-docker`.

**Development:** `make test-docker` runs the backend tests in Linux. On Windows with Smart App Control, some compiled Python wheels are blocked natively, so this is the reliable way to run them. `make lint` runs ruff, and `cd frontend && npm run dev` starts the frontend with hot reload. User reports wait for review: `make review-reports`, then `uv run python -m scripts.review_reports approve <id>`.

## Evaluation

All numbers are in [docs/EVAL_RESULTS.md](docs/EVAL_RESULTS.md), appended by the scripts in `backend/scripts/`.

**ML model** (Kaggle test split, 2,682 postings, 130 fraudulent; never used for tuning):

| Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|
| 0.905 | 0.808 | 0.854 | 0.990 |

**Retrieval** (50 hand-written scam queries): recall@3 **0.96**, MRR 0.81.

**Pipeline without the LLM** (`make eval`, free; uncertain cases get the ML fallback). "Flagged" = SCAM or SUSPICIOUS, i.e. the user is warned:

| System | Kaggle test split F1 | Short messages F1 |
|---|---|---|
| Rules only | 0.00 | 1.00\* |
| ML only (score >= 0.5) | 0.854 | 0.095 |
| Pipeline, flagged | 0.42 (recall 0.977) | 0.69 (recall 1.0) |
| Pipeline, SCAM only | 0.864 | 0.095 |

Routing: 4% fast SCAM, 0% fast SAFE, 96% to the LLM path on Kaggle (97.5% on short messages). The two datasets tell opposite stories: the rules never fire on Kaggle's long US postings (contacts are masked there) and the ML model barely fires on short Indian messages. Without the LLM, the pipeline errs towards SUSPICIOUS: it misses almost no scams but warns on many genuine posts. Resolving those uncertain cases is the LLM's job.

\*The short-message set (40 hand-written messages) was also used to find rule gaps, so the rules score on it is optimistic.

**LLM layer (live):** _pending: run `make eval-llm` with an API key._

## Known limitations

- **Domain shift.** The ML model learned from long US job postings, but real inputs are short Indian WhatsApp-style messages. On 40 hand-written short messages the model alone catches 1 of 20 scams at its 0.5 threshold (ROC-AUC 0.79). The rules and the LLM carry those cases. Because of this, the fast SAFE path also requires "no similar known scam in the knowledge base", so almost every message goes to the LLM.
- **LLM dependence and cost.** With ~96% of messages routed to the LLM, the daily cap (`LLM_DAILY_CAP`, default 200) is the real throughput limit on a free deployment. After the cap, or on a timeout or a missing key, verdicts come from the ML fallback, which marks uncertain messages SUSPICIOUS rather than guessing.
- **Without the LLM, verdicts are cautious, not precise.** A short message that asks for a fee but gets a low ML score is shown as SUSPICIOUS rather than SCAM, and many genuine posts are SUSPICIOUS too (Kaggle "flagged" precision 0.27 without the LLM).
- **Optimistic short-message numbers.** The 40-message set (`data/eval/ml_smoke.jsonl`) was written for this project and also used to find rule gaps, so rules-on-that-set numbers are optimistic. It is a regression check, not an unbiased benchmark.
- **The rate limit can be dodged.** Per-IP limiting trusts the first `X-Forwarded-For` entry, which a client can fake. The daily LLM cap bounds the cost of that.
- **Memory.** The API uses about 440 MB (embedding model + scikit-learn + LangChain), close to the 512 MB of Render's free instance.
- **English only.** Messages in Hindi or other languages, or in Hinglish, are not handled well by any layer.
- **Not a guarantee.** HireGuard gives a second opinion; always verify an employer through its official website.

## What broke, and what I learned

The interview-log version is in [docs/LEARNINGS.md](docs/LEARNINGS.md). Highlights:

- **Retrieval recall was 0.54** because 3,000 scam-posting chunks crowded 50 pattern docs out of the top 3. Fixes: search the two groups separately, apply the BGE query prefix, and work around pgvector's HNSW filter-after-scan behaviour with `hnsw.iterative_scan`. Recall reached 0.96.
- **"Redact in the first node" still leaked PII to tracing**, because the LangChain callback records the graph's input before any node runs. Redaction moved in front of the graph.
- **Prompt-injection tests found a side door:** a rule quoted the attacker's fake `</job_post>` tag back into the prompt, outside the safe block.
- **Thresholds were tuned by eye** until a validation split and calibration were added. After calibration, "safe" means a score below 0.8%.
- **Forty hand-written messages found eight rule gaps** that the rule's own unit tests didn't.
- **The CI plan needed a gitignored dataset**, and the replacement ML gate turned out to be impossible for a model with this domain shift. Both are documented, with what replaced them.

## Deployment

Free tiers throughout. Order matters, because each step needs a URL or key from the one before it.

1. **Neon (Postgres):** create a project and database. Copy the connection string and keep `?sslmode=require` at the end. pgvector is enabled by the first migration (`CREATE EXTENSION vector`).
2. **Upstash (Redis):** create a Redis database and copy the **TLS** URL. It starts with `rediss://` (two s).
3. **LangFuse Cloud (optional):** create a project, copy the public and secret keys, then upload the prompt: `cd backend && uv run python -m scripts.push_prompts` with the keys in `.env`.
4. **Load the knowledge base into Neon** from your machine: `docker compose run --rm -e DATABASE_URL="<neon url>" backend-dev sh -c "alembic upgrade head && python -m scripts.ingest_kb"`.
5. **Render (API):** New → Blueprint → select this repo (`render.yaml`). Fill in the secret env vars: `DATABASE_URL`, `REDIS_URL`, `ANTHROPIC_API_KEY`, `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_HOST` (your project's region: `https://cloud.langfuse.com` for EU, `https://us.cloud.langfuse.com` for US), and `CORS_ORIGINS` (set this after step 6, then redeploy). Under Settings → Auto-Deploy, choose **"After CI Checks Pass"**. Migrations run automatically on every start. Check `https://<service>.onrender.com/health`.
6. **Vercel (frontend):** import the repo with root directory `frontend` and set `NEXT_PUBLIC_API_URL=https://<service>.onrender.com`. It is built into the bundle, so redeploy after changing it. Then put the Vercel URL into Render's `CORS_ORIGINS`.

**Production configuration notes**

- `DATABASE_URL`: Neon's `postgresql://…` string is switched to the psycopg 3 driver automatically. With `APP_ENV=production`, a remote URL without `sslmode` gets `sslmode=require`. Connections are pinged before use and recycled after 5 minutes, because Neon drops idle connections when it scales to zero.
- `REDIS_URL`: must be `rediss://` for Upstash. With `APP_ENV=production` the API refuses to start with `redis://` to a remote host, and says why in the log.
- `CORS_ORIGINS` (with the S): the Vercel URL. With `APP_ENV=production` the API refuses to start if it still allows only localhost (for example because the variable name was misspelt and ignored).
- **Cold starts:** the free Render service sleeps after inactivity, so the first request can take about a minute. The frontend shows "Waking up the server, this can take up to a minute…" after 5 seconds.
