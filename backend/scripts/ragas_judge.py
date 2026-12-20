"""Run RAGAS on the app's own models: no OpenAI key, no second LLM client.

ragas 0.4's `ragas.metrics.collections` metrics only accept the "modern" interfaces
(`InstructorBaseRagasLLM`, `BaseRagasEmbedding`); the LangChain wrappers
(`LangchainLLMWrapper`, `LangchainEmbeddingsWrapper`) are deprecated and rejected by
them. Both interfaces are two methods each, so the adapters below are the current
equivalent of those wrappers:

- `ChatModelJudge`: the LangChain chat model from `app.llm.client.get_chat_model()`
  (Anthropic by default, whatever LLM_PROVIDER says otherwise), asked for ragas's
  response models through the provider's native structured outputs.
- `FastEmbedEmbedding`: the same fastembed model the knowledge base is embedded with
  (`app.rag.embedder`, BAAI/bge-small-en-v1.5, local ONNX).

Needs the `eval` dependency group (ragas).
"""

import asyncio
import typing as t

from langchain_core.language_models import BaseChatModel
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM

from app.llm.client import get_chat_model
from app.rag.embedder import embed_texts

T = t.TypeVar("T")

# The app's 20 s per-call timeout protects users; a judge checking many statements
# (with thinking) needs longer and can afford retries.
JUDGE_TIMEOUT_SECONDS = 120.0
JUDGE_MAX_RETRIES = 3


class ChatModelJudge(InstructorBaseRagasLLM):
    """ragas judge backed by a LangChain chat model."""

    def __init__(self, chat: BaseChatModel):
        self.chat = chat

    def _structured(self, response_model: type[T]):
        return self.chat.with_structured_output(response_model, method="json_schema")

    def generate(self, prompt: str, response_model: type[T]) -> T:
        return self._structured(response_model).invoke(prompt)

    async def agenerate(self, prompt: str, response_model: type[T]) -> T:
        return await self._structured(response_model).ainvoke(prompt)


class FastEmbedEmbedding(BaseRagasEmbedding):
    """ragas embeddings backed by the app's fastembed model.

    No BGE query prefix: ragas compares texts of the same kind (a question with
    questions generated from the answer), so both sides are embedded the same way.
    """

    def __init__(self):
        super().__init__(cache=None)

    def embed_text(self, text: str, **kwargs: t.Any) -> list[float]:
        return embed_texts([text])[0]

    async def aembed_text(self, text: str, **kwargs: t.Any) -> list[float]:
        return await asyncio.to_thread(self.embed_text, text)

    def embed_texts(self, texts: list[str], **kwargs: t.Any) -> list[list[float]]:
        return embed_texts(texts)

    async def aembed_texts(self, texts: list[str], **kwargs: t.Any) -> list[list[float]]:
        return await asyncio.to_thread(embed_texts, texts)


def _field(chat: BaseChatModel, *names: str) -> str:
    return next(name for name in names if name in type(chat).model_fields)


def judge_chat_model(model: str | None = None) -> BaseChatModel:
    """`get_chat_model()` with a judge's timeout and retries, optionally another model.

    Raises LLMNotConfiguredError when the configured provider has no key.
    """
    chat = get_chat_model()
    update: dict[str, t.Any] = {
        _field(chat, "default_request_timeout", "request_timeout"): JUDGE_TIMEOUT_SECONDS,
        "max_retries": JUDGE_MAX_RETRIES,
    }
    if model:
        update[_field(chat, "model", "model_name")] = model
    return chat.model_copy(update=update)


def ragas_models(model: str | None = None) -> tuple[ChatModelJudge, FastEmbedEmbedding]:
    return ChatModelJudge(judge_chat_model(model)), FastEmbedEmbedding()
