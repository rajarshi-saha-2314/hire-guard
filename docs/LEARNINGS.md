# Learnings

Real bugs and surprises hit while building HireGuard: what broke, why, and how it was fixed.

## Phase 1: Windows Smart App Control blocked compiled wheels
- **What broke:** a one-line `/health` test failed before running any test: `ImportError: DLL load failed while importing _uuid_utils: An Application Control policy has blocked this file.`
- **Why:** two separate things stacked up. (1) `langsmith`, installed as a dependency of langchain, registers a pytest plugin through the `pytest11` entry point, so pytest imported it even though no test used it. (2) That plugin imports `uuid_utils`, a compiled Rust extension, and Windows 11 Smart App Control refuses to load unsigned DLLs with no download reputation. Checking every native package one by one showed the newest `scikit-learn` (1.10) was blocked in the same way, while numpy, onnxruntime and psycopg were fine.
- **Fix:** disabled the unused plugin with `addopts = "-p no:langsmith_plugin"`, and tested older scikit-learn wheels in a throwaway venv: 1.9 loads, so the dependency is pinned to `>=1.9,<1.10`. Docker and CI run on Linux and are not affected.
- **Lesson:** when an import fails in a test that doesn't use that library, look at pytest's auto-loaded plugins first. And "DLL load failed" on Windows is not always a missing dependency; it can be an OS security policy.
