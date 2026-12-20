"""Raw personal data must never reach the graph, its callbacks (= LangFuse), the cache or the DB.

The LangFuse LangChain callback records the graph's input as the root span's input, so the
redaction has to happen before `graph.invoke`, not inside the first node.
"""

import json
import uuid
from contextlib import contextmanager

import pytest
from langchain_core.callbacks import BaseCallbackHandler

from app.agent.graph import build_graph
from app.agent.nodes import GraphDeps
from app.cache import verdict_cache
from app.observability.tracing import AnalysisTrace
from app.services import analyzer

pytestmark = pytest.mark.usefixtures("pinned_thresholds")

EMAIL, PHONE = "priya.recruiter@gmail.com", "9876543210"
RAW = f"Selected! Pay Rs 1999 registration fee. Mail {EMAIL} or call {PHONE} today."


class RecordingHandler(BaseCallbackHandler):
    """Stands in for the LangFuse callback: keeps everything the graph reports."""

    def __init__(self):
        self.seen: list[str] = []

    def on_chain_start(self, serialized, inputs, **kwargs):
        self.seen.append(repr(inputs))

    def on_chain_end(self, outputs, **kwargs):
        self.seen.append(repr(outputs))


def assert_no_raw_pii(blob: str) -> None:
    assert EMAIL not in blob and "priya.recruiter" not in blob
    assert PHONE not in blob


def test_prepare_input_redacts_and_extracts():
    graph_input = analyzer.prepare_input(RAW)
    assert_no_raw_pii(json.dumps(graph_input, default=str))
    assert "<EMAIL@gmail.com>" in graph_input["text"] and "<PHONE>" in graph_input["text"]
    # Fields are extracted from the redacted text and still see the placeholders.
    assert graph_input["fields"].email_domains == ["gmail.com"]
    assert len(graph_input["fields"].phones) == 1


async def test_raw_pii_never_reaches_graph_callbacks_cache_or_db(monkeypatch):
    recorder = RecordingHandler()
    graph_inputs, stored, persisted = [], [], []
    deps = GraphDeps(predict=lambda _t: 0.9, retrieve=lambda _t: [], reasoner=lambda: None)
    graph = build_graph(deps)

    class SpyGraph:
        def invoke(self, graph_input, config=None):
            graph_inputs.append(graph_input)
            return graph.invoke(graph_input, config=config)

    @contextmanager
    def fake_trace():
        yield AnalysisTrace(callbacks=[recorder])

    async def no_cache(digest):
        stored.append(digest)
        return None

    async def store(digest, response):
        stored.append(response.model_dump_json())

    def fake_persist(state, response, digest):
        persisted.append(json.dumps(state, default=str))
        return uuid.uuid4()

    monkeypatch.setattr(analyzer, "get_graph", lambda: SpyGraph())
    monkeypatch.setattr(analyzer, "trace_analysis", fake_trace)
    monkeypatch.setattr(analyzer, "persist", fake_persist)
    monkeypatch.setattr(verdict_cache, "get_cached", no_cache)
    monkeypatch.setattr(verdict_cache, "store", store)

    response = await analyzer.analyze(RAW)

    assert response.verdict == "SCAM"
    assert len(graph_inputs) == 1
    assert_no_raw_pii(json.dumps(graph_inputs[0], default=str))
    assert recorder.seen, "the callback should have recorded the graph run"
    assert_no_raw_pii("\n".join(recorder.seen))
    assert_no_raw_pii("\n".join(stored))
    assert_no_raw_pii("\n".join(persisted))
    # The cache key is computed from the redacted text as well.
    versions = analyzer.current_versions()
    redacted = analyzer.prepare_input(RAW)["text"]
    assert stored[0] == verdict_cache.cache_digest(
        redacted, versions.model, versions.prompt, versions.rules
    )
