"""RAGAS runs on the app's own chat model and fastembed embeddings, with no OpenAI key.

No network calls: the real chat model is only built; scoring uses a stub chat model.
Skipped unless the `eval` dependency group (ragas) is installed.
"""

import asyncio

import pytest

pytest.importorskip("ragas")

from langchain_anthropic import ChatAnthropic  # noqa: E402
from langchain_core.runnables import RunnableLambda  # noqa: E402
from ragas.embeddings.base import BaseRagasEmbedding  # noqa: E402
from ragas.llms.base import InstructorBaseRagasLLM  # noqa: E402
from ragas.metrics.collections import (  # noqa: E402
    AnswerRelevancy,
    ContextRelevance,
    Faithfulness,
)

from app.llm.client import LLMNotConfiguredError, get_chat_model  # noqa: E402
from scripts import ragas_judge  # noqa: E402
from scripts.ragas_judge import ChatModelJudge, ragas_models  # noqa: E402


@pytest.fixture
def anthropic_only(set_env, monkeypatch):
    set_env(LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="sk-test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)


def test_judge_is_the_app_chat_model_without_an_openai_key(anthropic_only):
    judge, embeddings = ragas_models()
    assert isinstance(judge, InstructorBaseRagasLLM)
    assert isinstance(embeddings, BaseRagasEmbedding)
    assert isinstance(judge.chat, ChatAnthropic)
    assert judge.chat.model == get_chat_model().model
    # ragas's own validation accepts both (it rejects the deprecated LangChain wrappers).
    Faithfulness(llm=judge)
    ContextRelevance(llm=judge)
    AnswerRelevancy(llm=judge, embeddings=embeddings)


def test_judge_gets_a_longer_timeout_and_an_optional_model(anthropic_only):
    judge, _ = ragas_models("claude-sonnet-5-5")
    assert judge.chat.model == "claude-sonnet-5-5"
    assert judge.chat.default_request_timeout == ragas_judge.JUDGE_TIMEOUT_SECONDS
    assert judge.chat.max_retries == ragas_judge.JUDGE_MAX_RETRIES
    # The app's own client keeps the 20 s user-facing timeout.
    assert get_chat_model().default_request_timeout == 20.0


def test_judge_needs_the_app_key(set_env):
    set_env(LLM_PROVIDER="anthropic", ANTHROPIC_API_KEY="")
    with pytest.raises(LLMNotConfiguredError):
        ragas_models()


class StubChat:
    """Answers each ragas response model with a canned value; records the method used."""

    def __init__(self, answers: dict[str, dict]):
        self.answers = answers
        self.methods: list[str] = []

    def with_structured_output(self, schema, method):
        self.methods.append(method)
        return RunnableLambda(lambda _prompt: schema(**self.answers[schema.__name__]))


def test_metrics_score_through_the_adapters(monkeypatch):
    chat = StubChat(
        {
            "StatementGeneratorOutput": {"statements": ["Asks for a fee.", "Is from NASA."]},
            "NLIStatementOutput": {
                "statements": [
                    {"statement": "Asks for a fee.", "reason": "in context", "verdict": 1},
                    {"statement": "Is from NASA.", "reason": "not in context", "verdict": 0},
                ]
            },
            "AnswerRelevanceOutput": {"question": "Is this a scam?", "noncommittal": 0},
        }
    )
    embedded: list[list[str]] = []

    def fake_embed(texts):
        embedded.append(list(texts))
        return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(ragas_judge, "embed_texts", fake_embed)
    judge, embeddings = ChatModelJudge(chat), ragas_judge.FastEmbedEmbedding()

    async def run():
        faith = await Faithfulness(llm=judge).ascore(
            user_input="Is this a scam?",
            response="It asks for a fee. It is from NASA.",
            retrieved_contexts=["Pay Rs 500 registration fee"],
        )
        relevancy = await AnswerRelevancy(llm=judge, embeddings=embeddings).ascore(
            user_input="Is this a scam?", response="It asks for a fee."
        )
        return faith.value, relevancy.value

    faith, relevancy = asyncio.run(run())
    assert faith == pytest.approx(0.5)
    assert relevancy == pytest.approx(1.0)
    assert set(chat.methods) == {"json_schema"}  # provider-native structured outputs
    assert ["Is this a scam?"] in embedded  # the question went through fastembed's adapter
