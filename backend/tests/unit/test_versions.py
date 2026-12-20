"""Cache keys change when the model or the prompt changes."""

from app.cache.verdict_cache import cache_digest
from app.llm.prompts import Prompt
from app.services.versions import prompt_version

TEXT = "Pay Rs 1999 registration fee today"


def test_same_text_and_versions_share_a_key_across_spacing_and_case():
    assert cache_digest(TEXT, "m1", "p1") == cache_digest(f"  {TEXT.upper()}\n", "m1", "p1")


def test_new_model_or_prompt_changes_the_key():
    base = cache_digest(TEXT, "m1", "p1")
    assert cache_digest(TEXT, "m2", "p1") != base
    assert cache_digest(TEXT, "m1", "p2") != base


def test_prompt_version_tracks_langfuse_version_or_local_text():
    remote = Prompt(name="x", text="t", source="langfuse", version=7)
    assert prompt_version(remote) == "langfuse-v7"
    local_a = prompt_version(Prompt(name="x", text="rules A", source="local"))
    local_b = prompt_version(Prompt(name="x", text="rules B", source="local"))
    assert local_a.startswith("local-") and local_a != local_b


def test_rule_change_changes_the_key(monkeypatch):
    import re

    from app.rules import patterns
    from app.services import versions

    before = versions.rules_version()
    assert cache_digest(TEXT, "m", "p", before) != cache_digest(TEXT, "m", "p", "other")

    edited = list(patterns.RULES)
    edited[0] = patterns.Rule(
        edited[0].id, edited[0].severity, edited[0].message, (re.compile("new pattern"),)
    )
    monkeypatch.setattr(versions, "RULES", tuple(edited))
    versions.rules_version.cache_clear()
    try:
        assert versions.rules_version() != before
    finally:
        monkeypatch.undo()
        versions.rules_version.cache_clear()
