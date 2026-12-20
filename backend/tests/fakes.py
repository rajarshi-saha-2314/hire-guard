"""Test doubles. No test may ever call a paid API, so the LLM is always one of these."""

from collections.abc import Iterator

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.runnables import RunnableLambda
from pydantic import Field


class FakeStructuredChatModel(GenericFakeChatModel):
    """Replays scripted AIMessages and mimics
    `with_structured_output(schema, method="json_schema", include_raw=True)`:
    returns {"raw", "parsed", "parsing_error"} instead of raising on bad output."""

    calls: list = Field(default_factory=list)  # every prompt the model received

    def with_structured_output(self, schema, *, include_raw=False, **kwargs):
        parser = PydanticOutputParser(pydantic_object=schema)

        def run(messages, config=None):
            self.calls.append(messages)
            raw = self.invoke(messages, config)
            try:
                return {"raw": raw, "parsed": parser.invoke(raw), "parsing_error": None}
            except Exception as exc:  # same contract as LangChain's include_raw=True
                return {"raw": raw, "parsed": None, "parsing_error": exc}

        return RunnableLambda(run)


def ai(content: str, input_tokens: int = 500, output_tokens: int = 120) -> AIMessage:
    return AIMessage(
        content=content,
        usage_metadata={
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        },
    )


def fake_model(*contents: str) -> FakeStructuredChatModel:
    messages: Iterator[AIMessage] = iter([ai(c) for c in contents])
    return FakeStructuredChatModel(messages=messages)
