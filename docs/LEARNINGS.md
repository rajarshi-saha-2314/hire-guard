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
