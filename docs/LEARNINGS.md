# Learnings

Real bugs and surprises hit while building HireGuard: what broke, why, and how it was fixed.

## Phase 1: Windows Smart App Control blocked compiled wheels
- **What broke:** a one-line `/health` test failed before running any test: `ImportError: DLL load failed while importing _uuid_utils: An Application Control policy has blocked this file.`
- **Why:** two separate things stacked up. (1) `langsmith`, installed as a dependency of langchain, registers a pytest plugin through the `pytest11` entry point, so pytest imported it even though no test used it. (2) That plugin imports `uuid_utils`, a compiled Rust extension, and Windows 11 Smart App Control refuses to load unsigned DLLs with no download reputation. Checking every native package one by one showed the newest `scikit-learn` (1.10) was blocked in the same way, while numpy, onnxruntime and psycopg were fine.
- **Fix:** disabled the unused plugin with `addopts = "-p no:langsmith_plugin"`, and tested older scikit-learn wheels in a throwaway venv: 1.9 loads, so the dependency is pinned to `>=1.9,<1.10`. Docker and CI run on Linux and are not affected.
- **Lesson:** when an import fails in a test that doesn't use that library, look at pytest's auto-loaded plugins first. And "DLL load failed" on Windows is not always a missing dependency; it can be an OS security policy.

## Phase 1 checkpoint: the first dataset file was synthetic
- **What happened:** the first `fake_job_postings.csv` loaded fine and had a `fraudulent` column, so it passed the literal checks. But it had 10,000 rows, **every row labelled fraudulent**, 10 columns instead of 18, zero missing values, and every description ended with the same template ("Earn $5000/week! Immediate hiring…").
- **Why it matters:** with one class, Logistic Regression can't train and precision/recall/ROC-AUC are undefined. Even mixed with real data, the template would let the model "cheat" and report inflated scores.
- **Fix:** compared it against the known shape of the real Kaggle file (17,880 rows, ~4.8% fraud, 18 columns) and asked for the original. The replacement matched exactly: 17,880 rows, 866 fraudulent (0.0484).
- **Lesson:** "the file loads and has the right column" is not data validation. Check the label distribution, row count and duplicates before training anything.

## Phase 2: port 5432 already taken
- **What broke:** `docker compose up` failed with `Bind for 127.0.0.1:5432 failed: port is already allocated`.
- **Why:** another project's pgvector container was already published on host port 5432.
- **Fix:** publish HireGuard's Postgres on `${POSTGRES_HOST_PORT:-5433}` instead of stopping someone else's container. Inside Docker networks it still listens on 5432, so only the local `DATABASE_URL` changes.

## Phase 3: rules look great on Indian messages and weak on the Kaggle data — on purpose
- **Surprise:** running all 9 rules over the full dataset, only **0.57% of legit postings** fire any rule (good precision), but only **9.5% of fraudulent ones** do.
- **Why:** the Kaggle data is mostly US postings (no ₹, no Aadhaar, almost no WhatsApp), and it **masks contact details** as `#URL_…#` (31% of rows), `#EMAIL_…#` (7.5%) and `#PHONE_…#` (3%). The free-email and short-link rules literally cannot fire on it.
- **What I did:** kept the rules focused on the Indian scam messages HireGuard is built for, and let the ML layer handle the Kaggle-style signals. The rules-only vs ML vs full-pipeline comparison in Phase 11 will show this trade-off honestly instead of hiding it.
- **Side note:** printing `₹` crashed in the Windows console (`UnicodeEncodeError: 'charmap' codec`), since it defaults to cp1252. Scripts must write files with `encoding="utf-8"` and not rely on console encoding.

## Phase 4: the model is great on its test set and unsure on real WhatsApp messages
- **Numbers:** on the held-out Kaggle test split: F1 (fraud) 0.871, precision 0.828, recall 0.919, ROC-AUC 0.991.
- **Surprise:** on six short, India-style messages I wrote by hand, the ranking was right (every scam scored above every legit post) but all the scores were squeezed into the middle: legit 0.28–0.47, scams 0.61–0.91. The obvious "pay ₹1,999 registration fee" scam only got 0.61.
- **Why:** domain shift. The model learned from long US job ads with many fields. A two-line WhatsApp message gives TF-IDF very few features, so Logistic Regression stays close to its baseline. Words like "₹", "Aadhaar" and "WhatsApp" barely appear in the training data.
- **What I did (and didn't):** I didn't tune thresholds on six hand-picked examples; that would be overfitting to my own test. This is exactly why the design has three layers: the rules catch India-specific signals, and uncertain scores go to the LLM. The pipeline eval in Phase 11 measures how often that happens.
- **Train/serve skew caught early:** the dataset masks contacts as `#URL_<hash>#`, but at serving time the model sees `<PHONE>` and raw links. Without one shared normalisation in `preprocess.py`, "contains a link" would look like two different features to the model.

## Phase 5: recall@3 was 0.54, and the pattern docs weren't the problem
- **What broke:** the first recall@3 was **0.54**, far below the 0.8 target. Most misses returned three `None` pattern ids.
- **Diagnosis, measured instead of guessed:** a small experiment compared all sources vs curated-only, with and without BGE's query instruction prefix. Curated-only recall was **0.94**, so the 50 pattern docs were fine. The 3,294 chunks from real fraudulent postings were crowding them out of the top 3: long job-ad text looks more like a pasted message than a short third-person pattern description does.
- **Fix:** (1) added BGE's recommended query prefix (0.54 → 0.70); (2) search patterns and examples separately and reserve 1 of the 3 slots for an example (→ **0.96**). Users get an explanation *and* a real-world example.
- **Second bug, found before it shipped:** filtering by `source_type` with an HNSW index is a trap. pgvector finds the ~40 nearest neighbours first and filters afterwards. With `enable_seqscan = off` to force the index, **30 of 50 queries returned fewer than 3 curated rows**. It was invisible locally because Postgres chose an exact scan on a 3k-row table; it would have appeared silently as user reports grew the KB. `SET LOCAL hnsw.iterative_scan = strict_order` (pgvector 0.8) brought it to 0/50.
- **Third surprise:** BGE similarities are high across the board. 98% of *legit* job posts match some scam pattern above 0.55 (median 0.62); only off-topic text falls below (median 0.48). A similarity threshold tells you "this is about jobs", not "this is a scam". That shaped the guardrails: evidence supports a verdict, it never decides one.

## Phase 6: the "fixed" DLL problem came back through a lazy import
- **What broke:** building the LangChain chat model crashed with the same `DLL load failed ... _uuid_utils ... Application Control policy` error from Phase 1.
- **Why it hid until now:** in Phase 1 I checked `import langchain_core` and it passed. But langchain-core imports its submodules **lazily**; `uuid_utils` is only loaded when the callbacks module is first touched, which happens the moment you build a chat model. Disabling the langsmith pytest plugin had hidden the symptom, not fixed the cause.
- **Fix:** tested `uuid-utils` wheels in throwaway venvs. Smart App Control judges each wheel separately: 1.3.0 and 1.1.0 are blocked, 1.2.0 and 0.14.0 are allowed. Pinned `>=1.2,<1.3` with a comment in `pyproject.toml`.
- **Lesson:** "the import works" proves little for packages with lazy `__getattr__` imports. Exercise the real code path (build the model, run a call) before declaring an environment problem solved.

## Phase 6: the API surface changed under the spec
- **Surprise:** the spec's natural first instinct (`temperature=0` for reproducible verdicts) would have made every live call fail: Claude Haiku 5.5 rejects non-default sampling parameters with a 400. Effort (`output_config.effort`) is now the supported knob, and Haiku 5.5 thinks by default.
- **Second trap avoided:** LangChain's default `with_structured_output` for Anthropic uses a forced tool call, which doesn't combine with thinking. `method="json_schema"` uses native structured outputs instead.
- **How I checked without spending money:** built the request payload offline with `ChatAnthropic._get_request_payload(...)` and asserted it contains `effort` and the JSON schema and does **not** contain `temperature`. That assertion is now a unit test, so a dependency upgrade can't silently reintroduce it.

## Phase 7: the third blocked DLL had no pin-able escape — so tests moved into Linux
- **What broke:** importing LangGraph failed with `DLL load failed while importing meteorjson` (same Windows Smart App Control policy).
- **Three attempts:** (1) a newer `meteorjson` — only 3.13.0 has ever been published; (2) older `langsmith` / `langgraph-sdk` that might use plain `orjson` (which *is* allowed) — no; (3) the minimum versions langchain-core and langgraph accept (`langsmith 0.16.12`, `langgraph-sdk 0.4.16`) — both already require `meteorjson>=3.13.0`. Downgrading the whole LangChain stack would lose the Haiku 5.5 support verified in Phase 6.
- **Fix:** the problem is a property of *this Windows machine*, not of the code: production (Render) and CI (GitHub Actions) are Linux. So the backend's Python now runs in a `dev` stage of the real backend Dockerfile (`docker compose run --rm backend-dev pytest`), with the source folder mounted so edits apply instantly. Ruff still runs natively.
- **Bonus:** the Dockerfile that Phase 10 needs now gets exercised by every test run from day one, instead of being written at the end and debugged under deadline.
- **Lesson:** when the environment fights you three times for the same reason, stop patching the symptom and move the work to the environment you actually ship to.

## Review fix: "the first node redacts PII" still leaked it to LangFuse
I had put PII redaction in the graph's first node and overwritten `text` in the state, thinking nothing downstream could see the raw message. But the LangChain callback handler (which is how LangFuse traces LangGraph) records `on_chain_start` inputs, and the very first event is the whole graph's input: the raw message, before any node ran. The `mask` function on the LangFuse client was hiding it, but that only covers the formats my regex knows. The fix is structural: redact in the service layer before `graph.invoke`, so there is no raw text anywhere in the graph to leak. The test now attaches a recording callback (a stand-in for LangFuse) and checks every recorded input and output. **Lesson:** "sanitize at the first step" means the first step anything observes, and tracing observes the call that starts the pipeline, not just its nodes.

## Review fix: behind a proxy, everyone is the same user
- **What was wrong:** the rate limiter keyed on `request.client.host`. On Render that is the proxy's address, so in production 10 requests per minute would have been shared by *all* users: one busy minute would lock everyone out. Tests didn't catch it because the ASGI test client always uses the same fake peer, so "one IP" looked correct.
- **Fix:** read the client from `X-Forwarded-For` (first entry) and test with forged header sets: two clients behind one proxy get separate budgets.
- **The catch I wrote down rather than hid:** `X-Forwarded-For` is a request header, so its first entry can be faked. Taking the right-most hop the proxy added is safer but depends on knowing exactly how many proxies sit in front, which Render doesn't promise. I chose first-entry plus IP validation, and the per-IP limit isn't the only cost control: a global daily cap on LLM calls is.

## Review fix: the feedback loop was an injection point
Embedding every "this is a scam" report straight into the knowledge base meant anyone could write text into what the LLM reads as trusted context, at 10 requests a minute per IP. I had noted "report poisoning" as a known risk and limited reports to the single example slot, but a limit on the damage is not a control. Now reports wait in a review queue (`reviewed=false`) and only a human approval embeds them. **Lesson:** any path where user input becomes retrieval context is a prompt-injection path, and it needs the same review as code that reaches production.

## Review fix: the `stop_words_` trap that wasn't there (this time)
A TF-IDF vectorizer with `min_df`/`max_features` used to keep every *pruned* term in `stop_words_`: with bigrams on 14k job posts that is hundreds of thousands of strings nobody needs at prediction time, and it can dwarf the model. When I checked, scikit-learn 1.9.1 no longer has the attribute, and our artifact is 1 MB compressed. I still added the strip step (guarded with `getattr`) and a test on the real file size, because the failure mode is silent: the model works and the repo just grows by tens of MB per retrain. **Lesson:** check the claim against the installed version, then guard against it anyway when the guard is one line.

## Review fix: thresholds tuned without a validation set
- **What was wrong:** with an 80/20 split there was nowhere to tune thresholds without touching the test set. I had picked 0.9 / 0.15 by reasoning about the score distribution, but that is still tuning by eye, and `class_weight="balanced"` makes raw LR scores badly calibrated (a 5% class gets pushed up), so "0.15" didn't mean 15%.
- **Fix:** 70/15/15 split; Platt scaling on validation; thresholds picked on validation with explicit targets (fast_scam precision >= 0.95, fast_safe recall loss <= 2%); test used once, at the end.
- **Surprises:** (1) `cv="prefit"` is gone from scikit-learn; the replacement is wrapping the fitted model in `FrozenEstimator`. (2) After calibration the safe threshold is 0.0078: on Kaggle's 5% base rate, 84% of genuine posts score below 0.8% fraud probability. (3) The test numbers (precision 0.929, recall loss 2.3%) miss the validation targets slightly: with 130 scams per split, one or two posts move these numbers by a percent. Reporting that honestly is the point of keeping test separate.
- **Knock-on effect:** short WhatsApp-style messages, legit or not, now score around 0.02–0.06, above the safe threshold, so they go to the LLM instead of being cleared by an over-confident model trained on long US postings. That is the safe direction for the domain shift; the cost is more LLM calls, bounded by the daily cap.

## Review fix: three cheap signals, and the cheapest one was trusted most
The fast SAFE path trusted "no rules fired + low ML score". But the rules are tuned for Indian messages and fire rarely on anything else, and the ML model is the layer most exposed to domain shift: trained on long US postings, it gives a short "earn ₹3000 daily liking videos" message a low score simply because it has never seen anything like it. Retrieval was the one signal built for these messages (the curated patterns are Indian scam types), and routing ignored it. Now a KB match above the evidence threshold blocks the fast SAFE path. **Lesson:** when you skip an expensive check, require agreement from the signals that are robust to your known blind spot, not just the ones that are cheapest to compute.

## Review fix: prompt-injection tests found a leak I hadn't designed for
I wrapped the message in `<job_post>` tags and stripped any `</job_post>` the attacker wrote inside it. The first test of a fake closing tag still failed: the prompt contained **two** `</job_post>`. The new R10 rule had matched the attacker's fake tag, and the rule-hits section of the prompt quotes each rule's evidence, so the tag reached the LLM through a side door outside the block. Every place that echoes user text into the prompt is an injection surface, not just the obvious one. Fixed by neutralising tags in rule evidence too, and the tests now count the tags in the final prompt. **Lesson:** test the assembled prompt, not the wrapping function; and assume the LLM can be fooled, so a deterministic policy after it (no SAFE when ML, retrieval or R10 disagree) is what makes the outcome safe.

## Review fix: cost guardrails, and a test that checked the wrong clock
The 20 s timeout and the daily cap are simple, but two details took thought. (1) **Which midnight?** The users are in India, so the budget resets at midnight IST: at 00:30 IST it is still the previous day in UTC. The key is named by the IST date and expires with `EXPIREAT` at the next IST midnight. (2) **Fail open or closed?** The cache and rate limit fail open, but if the cap did too, a Redis outage would remove *both* limits on spending at once. So the cap fails closed and the user gets the ML verdict. My first test of the expiry compared the Redis TTL with the simulated "now" and was off by ten hours: Redis TTLs count from the real clock. The test now compares absolute times. **Lesson:** when you inject a fake clock, every component that reads the real clock (here, Redis) is still on real time.

## Review fix: a manual cache version is a cache bug waiting to happen
A 24-hour verdict cache keyed only on the text means that after a prompt fix, users keep getting the *old* answer for a day, and with prompts managed in LangFuse a prompt can change with no deploy at all, so no developer is around to bump a version constant. Putting the model and prompt versions into the key makes invalidation automatic. Detail that mattered: the version lookup reads the LangFuse prompt (usually from the SDK's cache, sometimes over the network), so it runs in the thread pool like the rest of the sync work, not on the event loop.

## Review fix: the connection string you paste is not the one SQLAlchemy wants
Neon's dashboard gives `postgresql://…?sslmode=require`. SQLAlchemy reads a bare `postgresql://` as "use psycopg2", which isn't installed (we use psycopg 3), so the deploy would crash at import with a confusing "No module named psycopg2". Two easy mistakes in one string: the wrong driver, and dropping `?sslmode=require` while editing it. Settings now fix the scheme and, in production, add `sslmode=require` to remote URLs that lack it. The Upstash equivalent is `rediss://` (TLS) vs `redis://`, which the README now spells out. **Lesson:** make the config accept what the provider's UI shows you; every manual edit at deploy time is a chance to get it wrong.
