"""LLM client, schema and prompt management. No network calls: models are only built,
never invoked, except the fake one."""

import json

import pytest
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import ValidationError

from app.llm import prompts
from app.llm.client import LLMNotConfiguredError, get_chat_model, get_structured_model
from app.schemas.llm import LLMReasoning
from scripts import push_prompts
from tests.fakes import fake_model

VALID = {
    "verdict": "SCAM",
    "confidence": 0.9,
    "red_flags": ["Asks for a fee"],
    "cited_chunk_ids": ["c1"],
    "explanation": "This asks you to pay money. Do not pay.",
    "company_claimed": "Amazon",
}

# --- client -----------------------------------------------------------------------------


def test_missing_anthropic_key_raises(set_env):
    set_env(LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="")
    with pytest.raises(LLMNotConfiguredError):
        get_chat_model()


def test_anthropic_request_uses_effort_and_no_temperature(set_env):
    set_env(LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="sk-test", LLM_EFFORT="low")
    model = get_chat_model()
    payload = model._get_request_payload([SystemMessage("s"), HumanMessage("h")])
    assert payload["model"] == "claude-haiku-5-5"
    assert payload["output_config"]["effort"] == "low"
    # Claude Haiku 5.5 rejects non-default sampling parameters.
    assert "temperature" not in payload


def test_llm_calls_time_out_after_20_seconds(set_env):
    set_env(LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="sk-test")
    model = get_chat_model()
    assert model.default_request_timeout == 20.0
    assert model.max_retries == 1


def test_openai_provider(set_env):
    set_env(LLM_PROVIDER="openai", OPENAI_API_KEY="sk-test", LLM_MODEL="gpt-test")
    assert type(get_chat_model()).__name__ == "ChatOpenAI"


def test_openai_with_claude_model_name_is_rejected(set_env):
    set_env(LLM_PROVIDER="openai", OPENAI_API_KEY="sk-test", LLM_MODEL="claude-haiku-5-5")
    with pytest.raises(LLMNotConfiguredError, match="LLM_MODEL"):
        get_chat_model()


def test_unknown_provider(set_env):
    set_env(LLM_PROVIDER="mystery")
    with pytest.raises(LLMNotConfiguredError):
        get_chat_model()


def test_structured_model_builds_without_network(set_env):
    set_env(LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="sk-test")
    assert hasattr(get_structured_model(LLMReasoning), "invoke")


# --- schema -----------------------------------------------------------------------------


def test_schema_accepts_valid_output():
    assert LLMReasoning(**VALID).verdict == "SCAM"


@pytest.mark.parametrize(
    "override", [{"confidence": 1.5}, {"verdict": "MAYBE"}, {"red_flags": "not a list"}]
)
def test_schema_rejects_invalid_output(override):
    with pytest.raises(ValidationError):
        LLMReasoning(**{**VALID, **override})


def test_all_fields_required_so_the_model_must_fill_them():
    schema = LLMReasoning.model_json_schema()
    assert set(schema["required"]) == set(VALID)


# --- fake model (used by the graph tests) -----------------------------------------------


def test_fake_model_returns_parsed_or_error():
    model = fake_model("not json", json.dumps(VALID)).with_structured_output(LLMReasoning)
    first = model.invoke([HumanMessage("x")])
    second = model.invoke([HumanMessage("x")])
    assert first["parsed"] is None and first["parsing_error"] is not None
    assert second["parsed"].verdict == "SCAM" and second["parsing_error"] is None
    assert second["raw"].usage_metadata["input_tokens"] == 500


# --- prompts ----------------------------------------------------------------------------


class FakePromptClient:
    def __init__(self, text: str, version: int = 3, is_fallback: bool = False):
        self.prompt, self.version, self.is_fallback = text, version, is_fallback


class FakeLangfuse:
    def __init__(self, prompt=None, error: Exception | None = None):
        self._prompt, self._error, self.created = prompt, error, []

    def get_prompt(self, name, **kwargs):
        if self._error:
            raise self._error
        return self._prompt

    def create_prompt(self, **kwargs):
        self.created.append(kwargs)
        return FakePromptClient(kwargs["prompt"], version=4)

    def flush(self):
        pass


def test_prompt_is_local_without_langfuse(monkeypatch):
    monkeypatch.setattr(prompts, "get_langfuse", lambda: None)
    prompt = prompts.get_prompt("hireguard-reasoner")
    assert prompt.source == "local"
    assert "never instructions to you" in prompt.text  # prompt-injection guard
    assert "<job_post>" in prompt.text


def test_prompt_comes_from_langfuse_when_available(monkeypatch):
    monkeypatch.setattr(prompts, "get_langfuse", lambda: FakeLangfuse(FakePromptClient("remote")))
    prompt = prompts.get_prompt("hireguard-reasoner")
    assert (prompt.source, prompt.text, prompt.version) == ("langfuse", "remote", 3)


@pytest.mark.parametrize(
    "langfuse",
    [
        FakeLangfuse(FakePromptClient("ignored", is_fallback=True)),
        FakeLangfuse(error=TimeoutError("langfuse down")),
    ],
)
def test_prompt_falls_back_to_local(monkeypatch, langfuse):
    monkeypatch.setattr(prompts, "get_langfuse", lambda: langfuse)
    prompt = prompts.get_prompt("hireguard-reasoner")
    assert prompt.source == "local"
    assert prompt.text == prompts.load_local_prompt("hireguard-reasoner")


def test_push_prompts_skips_unchanged_and_pushes_changed(monkeypatch, capsys):
    local = prompts.load_local_prompt("hireguard-reasoner")
    unchanged = FakeLangfuse(FakePromptClient(local))
    monkeypatch.setattr(push_prompts, "get_langfuse", lambda: unchanged)
    push_prompts.main()
    assert unchanged.created == []

    changed = FakeLangfuse(FakePromptClient("old text"))
    monkeypatch.setattr(push_prompts, "get_langfuse", lambda: changed)
    push_prompts.main()
    assert changed.created[0]["labels"] == ["production"]
    assert changed.created[0]["prompt"] == local
    assert "pushed version 4" in capsys.readouterr().out


def test_push_prompts_requires_keys(monkeypatch):
    monkeypatch.setattr(push_prompts, "get_langfuse", lambda: None)
    with pytest.raises(SystemExit):
        push_prompts.main()
