from app.observability import tracing


def test_tracing_is_a_noop_without_keys():
    tracing.get_langfuse.cache_clear()
    assert tracing.get_langfuse() is None
    with tracing.trace_analysis() as trace:
        assert trace.callbacks == [] and trace.trace_id is None
        trace.record_result({"verdict": "SAFE"})  # must not fail
    tracing.flush()  # must not fail


def test_mask_redacts_nested_values_before_they_leave():
    data = {
        "input": {"text": "call 9876543210 or mail a.b@gmail.com"},
        "messages": [("user", "my number is +91 98765 43210")],
        "score": 0.5,
    }
    masked = tracing.mask_pii(data=data)
    assert masked["input"]["text"] == "call <PHONE> or mail <EMAIL@gmail.com>"
    assert masked["messages"][0][1] == "my number is <PHONE>"
    assert masked["score"] == 0.5


def test_record_result_logs_each_guardrail_override():
    class FakeSpan:
        def __init__(self):
            self.events, self.updates = [], []

        def create_event(self, **kwargs):
            self.events.append(kwargs)

        def update(self, **kwargs):
            self.updates.append(kwargs)

    span = FakeSpan()
    trace = tracing.AnalysisTrace(callbacks=[], trace_id="t1", span=span)
    trace.record_result(
        {"verdict": "SUSPICIOUS", "path": "llm", "guardrail_notes": ["a", "b"], "rule_hits": []}
    )
    assert [e["metadata"]["note"] for e in span.events] == ["a", "b"]
    assert span.updates[0]["metadata"]["path"] == "llm"
