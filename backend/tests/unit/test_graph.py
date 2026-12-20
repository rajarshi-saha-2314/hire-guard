"""LangGraph pipeline + guardrails, end to end with fakes (no DB, no paid API)."""

import json

import pytest

from app.agent.graph import build_graph
from app.agent.nodes import GraphDeps
from app.agent.routing import decide_path
from app.guardrails.output_validator import ml_fallback_verdict, sanitize
from app.guardrails.policy import NO_MATCH_NOTE, check_citations
from app.llm.client import LLMNotConfiguredError
from app.rag.retriever import RetrievedChunk
from app.rules.engine import RuleHit
from app.schemas.llm import LLMReasoning
from app.services.analyzer import prepare_input
from tests.fakes import fake_model

pytestmark = pytest.mark.usefixtures("pinned_thresholds")

FEE_CHUNK = RetrievedChunk(
    id="chunk-fee",
    doc_id="curated:fee-for-internship",
    pattern_id="fee-for-internship",
    source_type="curated",
    source_title="Registration fee for an internship",
    source_url=None,
    content="A message says you were selected but must pay a registration fee.",
    similarity=0.74,
)
WEAK_CHUNK = FEE_CHUNK.model_copy(
    update={"id": "chunk-weak", "pattern_id": "weak", "similarity": 0.40}
)

SCAM_TEXT = (
    "Selected for Amazon internship! Pay Rs 1999 registration fee today. "
    "Contact priya.hr@gmail.com or 9876543210."
)
LEGIT_TEXT = (
    "Razorpay is hiring a backend engineer in Bengaluru. Two technical interviews. "
    "Apply on our careers page."
)
VAGUE_TEXT = "Work from home opportunity, message our HR on WhatsApp 9876543210 for details."
OTP_TEXT = "Welcome aboard! Please share the OTP you receive so HR can set up your salary account."


def llm_answer(**overrides) -> str:
    answer = {
        "verdict": "SUSPICIOUS",
        "confidence": 0.7,
        "red_flags": ["Recruits only through WhatsApp"],
        "cited_chunk_ids": ["K1"],
        "explanation": "This looks like a common WhatsApp job scam.",
        "company_claimed": None,
    }
    return json.dumps({**answer, **overrides})


def run(text, *, ml, chunks=(FEE_CHUNK,), llm=None, reasoner=None, retrieve=None, budget=None):
    """Run the graph with fakes. `llm` is a list of scripted model replies."""
    model = fake_model(*(llm or []))

    def default_reasoner():
        if llm is None:
            raise AssertionError("LLM must not be called on this path")
        return model.with_structured_output(LLMReasoning)

    deps = GraphDeps(
        predict=lambda _text: ml,
        retrieve=retrieve or (lambda _text: list(chunks)),
        reasoner=reasoner or default_reasoner,
        llm_budget=budget or (lambda: True),
    )
    return build_graph(deps).invoke(prepare_input(text)), model


# --- routes -----------------------------------------------------------------------------


def test_fast_scam_hard_rule_plus_ml():
    state, _ = run(SCAM_TEXT, ml=0.6)  # llm=None: calling it would fail the test
    assert state["path"] == "fast_scam"
    assert state["verdict"] == "SCAM" and state["llm_used"] is False
    assert state["confidence"] >= 0.85
    assert "R1_FEE_REQUEST" in {f.rule_id for f in state["red_flags"]}
    assert state["evidence"][0].title == FEE_CHUNK.source_title
    assert "registration fee" in state["explanation"].lower() or "fee" in state["explanation"]


def test_fast_scam_ml_alone():
    state, _ = run(LEGIT_TEXT, ml=0.95)
    assert state["path"] == "fast_scam" and state["verdict"] == "SCAM"


def test_fast_safe_no_rules_low_ml_no_kb_match():
    state, _ = run(LEGIT_TEXT, ml=0.05, chunks=(WEAK_CHUNK,))  # best match 0.40 < 0.55
    assert state["path"] == "fast_safe"
    assert state["verdict"] == "SAFE" and state["confidence"] == 0.95
    # Retrieval similarity is high for any job text, so SAFE shows no "evidence".
    assert state["evidence"] == [] and state["evidence_note"] == NO_MATCH_NOTE
    assert state["red_flags"] == []


def test_kb_match_blocks_fast_safe():
    """Domain shift: a low ML score is not enough when the text resembles a known scam."""
    state, _ = run(LEGIT_TEXT, ml=0.05, chunks=(FEE_CHUNK,), llm=[llm_answer(verdict="SAFE")])
    assert state["top_similarity"] == FEE_CHUNK.similarity
    assert state["path"] == "llm" and state["llm_used"] is True


def test_uncertain_goes_to_llm():
    state, model = run(VAGUE_TEXT, ml=0.5, llm=[llm_answer()])
    assert state["path"] == "llm" and state["llm_used"] is True
    assert state["verdict"] == "SUSPICIOUS"
    assert [e.chunk_id for e in state["evidence"]] == ["chunk-fee"]  # K1 mapped to real id
    assert state["red_flags"][0].source == "llm"
    assert state["llm_usage"] == {"input_tokens": 500, "output_tokens": 120}
    prompt = model.calls[0][1].content
    assert "[K1]" in prompt and "R4_MESSAGING_ONLY" in prompt and "0.50" in prompt


def test_pii_never_reaches_llm_or_final_state():
    state, model = run(SCAM_TEXT, ml=0.3, llm=[llm_answer(verdict="SCAM", confidence=0.9)])
    prompt = model.calls[0][1].content
    for secret in ("priya.hr", "9876543210"):
        assert secret not in prompt
        assert secret not in json.dumps(state, default=str)
    assert "<EMAIL@gmail.com>" in prompt and "<PHONE>" in prompt


# --- guardrail 1: schema --------------------------------------------------------------


def test_schema_failure_is_retried_with_the_error():
    state, model = run(VAGUE_TEXT, ml=0.5, llm=["not json at all", llm_answer()])
    assert state["llm_used"] is True and state["verdict"] == "SUSPICIOUS"
    assert len(model.calls) == 2
    assert "rejected" in model.calls[1][1].content
    assert any("retried" in n for n in state["guardrail_notes"])
    assert state["llm_usage"]["input_tokens"] == 1000  # both attempts counted


def test_schema_failure_twice_falls_back_to_ml():
    bad = llm_answer(confidence=7)  # parses as JSON but fails the 0-1 range check
    state, model = run(VAGUE_TEXT, ml=0.5, llm=["{oops", bad])
    assert len(model.calls) == 2
    assert state["llm_used"] is False
    assert state["verdict"] == "SUSPICIOUS"  # 0.3 <= ml < 0.7
    assert any("failed schema validation" in n for n in state["guardrail_notes"])


def test_missing_llm_key_falls_back_to_ml():
    def no_key():
        raise LLMNotConfiguredError("ANTHROPIC_API_KEY is not set")

    state, _ = run(VAGUE_TEXT, ml=0.75, reasoner=no_key)
    assert state["path"] == "llm" and state["llm_used"] is False
    assert state["verdict"] == "SCAM" and state["confidence"] == 0.75
    assert any("not configured" in n for n in state["guardrail_notes"])


def test_llm_api_error_falls_back_to_ml():
    class Boom:
        def invoke(self, _messages):
            raise TimeoutError("upstream timeout")

    state, _ = run(VAGUE_TEXT, ml=0.1, reasoner=lambda: Boom())
    assert state["llm_used"] is False
    # ML says SAFE (0.9 confidence) but the soft rule hit doesn't block SAFE.
    assert state["verdict"] == "SAFE"


# --- guardrails 2-4: policy -----------------------------------------------------------


def test_hard_rule_override_blocks_safe():
    # Hard rule hit but ml < 0.5, so it goes to the LLM, which (wrongly) says SAFE.
    state, _ = run(OTP_TEXT, ml=0.2, llm=[llm_answer(verdict="SAFE", confidence=0.9)])
    assert state["path"] == "llm"
    assert state["verdict"] == "SUSPICIOUS"
    assert any("Raised SAFE to SUSPICIOUS: the message asks" in n for n in state["guardrail_notes"])
    assert "genuine employers never do" in state["explanation"]


def test_fake_citations_are_dropped():
    answer = llm_answer(cited_chunk_ids=["K1", "K2", "K9", "made-up-id"])
    state, _ = run(VAGUE_TEXT, ml=0.5, chunks=(FEE_CHUNK, WEAK_CHUNK), llm=[answer])
    # K1 is real and strong; K2 was retrieved but is below min_similarity; K9 never existed.
    assert [e.chunk_id for e in state["evidence"]] == ["chunk-fee"]
    assert any("Removed 3 citation(s)" in n for n in state["guardrail_notes"])


def test_no_valid_citations_says_no_match():
    state, _ = run(VAGUE_TEXT, ml=0.5, llm=[llm_answer(cited_chunk_ids=["K7"])])
    assert state["evidence"] == []
    assert state["evidence_note"] == NO_MATCH_NOTE


def test_low_confidence_safe_becomes_suspicious():
    state, _ = run(VAGUE_TEXT, ml=0.4, llm=[llm_answer(verdict="SAFE", confidence=0.45)])
    assert state["verdict"] == "SUSPICIOUS"
    assert any("confidence 0.45 is below 0.6" in n for n in state["guardrail_notes"])


def test_confident_safe_is_kept():
    state, _ = run(VAGUE_TEXT, ml=0.4, llm=[llm_answer(verdict="SAFE", confidence=0.8)])
    assert state["verdict"] == "SAFE"
    assert state["guardrail_notes"] == []


def no_llm():
    raise LLMNotConfiguredError("ANTHROPIC_API_KEY is not set")


def test_retrieval_failure_does_not_break_analysis():
    def broken(_text):
        raise ConnectionError("db down")

    # Without the KB we can't rule out a known pattern, so it is not fast-tracked as SAFE;
    # with no LLM key either, the ML fallback still answers.
    state, _ = run(LEGIT_TEXT, ml=0.05, retrieve=broken, reasoner=no_llm)
    assert state["path"] == "llm" and state["top_similarity"] is None
    assert state["verdict"] in ("SAFE", "SUSPICIOUS")
    assert "Knowledge base unavailable." in state["guardrail_notes"]


# --- unit-level checks ----------------------------------------------------------------


HARD = RuleHit(id="R1_FEE_REQUEST", severity="hard", message="m", evidence="e")
SOFT = RuleHit(id="R5_URGENCY", severity="soft", message="m", evidence="e")


@pytest.mark.parametrize(
    "hits,ml,top_sim,expected",
    [
        ([HARD], 0.5, 0.9, "fast_scam"),  # boundary: hard rule + ml exactly 0.5
        ([HARD], 0.49, 0.9, "llm"),
        ([], 0.9, 0.9, "fast_scam"),  # boundary: ml alone exactly 0.9
        ([SOFT], 0.89, 0.9, "llm"),
        ([], 0.15, 0.30, "fast_safe"),  # boundary: exactly 0.15, no KB match
        ([], 0.16, 0.30, "llm"),
        ([SOFT], 0.01, 0.30, "llm"),  # any rule hit blocks fast_safe
        ([], 0.01, 0.55, "llm"),  # boundary: a KB match at min_similarity blocks fast_safe
        ([], 0.01, 0.5499, "fast_safe"),
        ([], 0.01, None, "llm"),  # retrieval failed: unknown blocks fast_safe
        ([], 0.0, 0.0, "fast_safe"),  # empty KB result
    ],
)
def test_routing_thresholds(hits, ml, top_sim, expected):
    assert decide_path(hits, ml, top_sim) == expected


@pytest.mark.parametrize(
    "ml,expected",
    [
        (0.7, ("SCAM", 0.7)),
        (0.69, ("SUSPICIOUS", 0.5)),
        (0.3, ("SUSPICIOUS", 0.5)),
        (0.29, ("SAFE", 0.71)),
    ],
)
def test_ml_fallback_thresholds(ml, expected):
    assert ml_fallback_verdict(ml) == expected


def test_check_citations_dedupes_and_filters():
    kept, dropped = check_citations(["chunk-fee", "chunk-fee", "x"], [FEE_CHUNK, WEAK_CHUNK], 0.55)
    assert [c.id for c in kept] == ["chunk-fee"] and dropped == ["x"]


def test_sanitize_trims_long_output():
    reasoning = LLMReasoning(
        verdict="SCAM",
        confidence=0.9,
        red_flags=["x" * 500] * 20 + ["  "],
        cited_chunk_ids=[],
        explanation="y" * 5000,
        company_claimed=None,
    )
    clean = sanitize(reasoning)
    assert len(clean.red_flags) == 8 and all(len(f) == 200 for f in clean.red_flags)
    assert len(clean.explanation) == 1200
