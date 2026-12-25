"""API integration tests: httpx AsyncClient + fakeredis + the test Postgres.
The LLM is never called for real (keys are blanked in conftest)."""

import fakeredis
import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy import select

from app.agent.graph import build_graph, default_deps
from app.agent.nodes import GraphDeps
from app.cache.redis_client import set_redis
from app.db.models import KBChunk, UserReport, Verdict
from app.main import app
from app.schemas.llm import LLMReasoning
from app.services import analyzer
from app.services.versions import Versions
from tests.fakes import fake_model
from tests.unit.test_graph import FEE_CHUNK, SCAM_TEXT, VAGUE_TEXT, llm_answer

pytestmark = pytest.mark.usefixtures("pinned_thresholds")


class Counter:
    def __init__(self, score: float):
        self.score, self.calls = score, 0

    def __call__(self, _text: str) -> float:
        self.calls += 1
        return self.score


@pytest.fixture
def predict():
    return Counter(0.6)


@pytest.fixture
async def client(db_session, monkeypatch, predict):
    set_redis(fakeredis.FakeAsyncRedis(decode_responses=True))
    deps = GraphDeps(
        predict=predict,
        retrieve=lambda _text: [FEE_CHUNK],
        # The real factory: with blank keys it raises LLMNotConfiguredError -> ML fallback.
        reasoner=default_deps().reasoner,
    )
    graph = build_graph(deps)
    monkeypatch.setattr(analyzer, "get_graph", lambda: graph)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        yield c
    set_redis(None)


async def test_analyze_returns_verdict_and_stores_only_redacted_text(client, db_session):
    response = await client.post("/api/analyze", json={"text": SCAM_TEXT})
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] == "SCAM" and body["path"] == "fast_scam"
    assert body["cached"] is False and body["verdict_id"]

    row = db_session.get(Verdict, body["verdict_id"])
    assert "<PHONE>" in row.input_redacted and "<EMAIL@gmail.com>" in row.input_redacted
    assert "9876543210" not in row.input_redacted and "priya.hr" not in row.input_redacted
    assert row.rule_hits[0]["id"] == "R1_FEE_REQUEST"


async def test_verdict_can_be_fetched(client):
    created = (await client.post("/api/analyze", json={"text": SCAM_TEXT})).json()
    fetched = await client.get(f"/api/verdicts/{created['verdict_id']}")
    assert fetched.status_code == 200
    body = fetched.json()
    for key in ("verdict", "confidence", "path", "explanation", "red_flags", "evidence"):
        assert body[key] == created[key]


async def test_unknown_and_invalid_verdict_ids(client):
    missing = await client.get("/api/verdicts/00000000-0000-0000-0000-000000000000")
    assert missing.status_code == 404
    assert (await client.get("/api/verdicts/not-a-uuid")).status_code == 422


async def test_cache_hit_skips_the_pipeline(client, predict):
    first = (await client.post("/api/analyze", json={"text": SCAM_TEXT})).json()
    # Same message with different spacing and case is the same forwarded scam.
    variant = "  " + SCAM_TEXT.upper().replace(" ", "   ") + "\n"
    second = (await client.post("/api/analyze", json={"text": variant})).json()
    assert second["cached"] is True
    assert second["verdict_id"] == first["verdict_id"]
    assert predict.calls == 1


async def test_new_prompt_or_model_version_invalidates_the_cache(client, predict, monkeypatch):
    first = (await client.post("/api/analyze", json={"text": SCAM_TEXT})).json()
    assert first["cached"] is False
    assert (await client.post("/api/analyze", json={"text": SCAM_TEXT})).json()["cached"]

    real = analyzer.current_versions()
    monkeypatch.setattr(analyzer, "current_versions", lambda: Versions(real.model, "langfuse-v99"))
    after_prompt_change = (await client.post("/api/analyze", json={"text": SCAM_TEXT})).json()
    assert after_prompt_change["cached"] is False

    monkeypatch.setattr(analyzer, "current_versions", lambda: Versions("retrained", real.prompt))
    after_retrain = (await client.post("/api/analyze", json={"text": SCAM_TEXT})).json()
    assert after_retrain["cached"] is False
    assert predict.calls == 3  # the pipeline ran again each time


async def test_rate_limit_returns_429(client, set_env):
    set_env(RATE_LIMIT_REQUESTS="3")
    codes = [
        (await client.post("/api/analyze", json={"text": SCAM_TEXT})).status_code for _ in range(4)
    ]
    assert codes == [200, 200, 200, 429]
    limited = await client.post("/api/analyze", json={"text": SCAM_TEXT})
    assert int(limited.headers["Retry-After"]) >= 1


async def test_rate_limit_is_per_forwarded_client_ip(client, set_env):
    """Behind a proxy every request has the proxy's address; X-Forwarded-For tells clients
    apart. Uses a forged header set to simulate two users behind the same proxy."""
    set_env(RATE_LIMIT_REQUESTS="2")
    alice = {"X-Forwarded-For": "203.0.113.7, 10.0.0.1"}  # client, then the proxy hop
    bob = {"X-Forwarded-For": "198.51.100.23"}

    async def post(headers):
        return await client.post("/api/analyze", json={"text": SCAM_TEXT}, headers=headers)

    assert [(await post(alice)).status_code for _ in range(3)] == [200, 200, 429]
    # Same proxy connection, different client: its own budget.
    assert (await post(bob)).status_code == 200
    # Only the first entry counts: Alice behind a different proxy hop is still Alice.
    assert (await post({"X-Forwarded-For": "203.0.113.7, 10.9.9.9"})).status_code == 429


async def test_input_length_is_validated(client):
    assert (await client.post("/api/analyze", json={"text": "too short"})).status_code == 422
    too_long = "a" * 10_001
    assert (await client.post("/api/analyze", json={"text": too_long})).status_code == 422


async def test_uncertain_path_without_llm_key_falls_back_to_ml(client, predict):
    predict.score = 0.5
    body = (await client.post("/api/analyze", json={"text": VAGUE_TEXT})).json()
    assert body["path"] == "llm" and body["llm_used"] is False
    assert body["verdict"] == "SUSPICIOUS"
    assert any("not configured" in note for note in body["guardrail_notes"])


async def test_ml_fallback_is_not_cached_so_the_llm_answers_once_it_is_back(
    client, predict, monkeypatch
):
    predict.score = 0.5  # uncertain -> LLM path; the LLM is not configured -> ML fallback
    for _ in range(2):
        body = (await client.post("/api/analyze", json={"text": VAGUE_TEXT})).json()
        assert body["llm_used"] is False and body["cached"] is False
    assert predict.calls == 2

    # The LLM is back (key added, credit bought, cap reset): it answers, and that is cached.
    model = fake_model(llm_answer())
    deps = GraphDeps(
        predict=predict,
        retrieve=lambda _text: [FEE_CHUNK],
        reasoner=lambda: model.with_structured_output(LLMReasoning),
        llm_budget=lambda: True,
    )
    graph = build_graph(deps)
    monkeypatch.setattr(analyzer, "get_graph", lambda: graph)
    body = (await client.post("/api/analyze", json={"text": VAGUE_TEXT})).json()
    assert body["llm_used"] is True and body["cached"] is False
    again = (await client.post("/api/analyze", json={"text": VAGUE_TEXT})).json()
    assert again["cached"] is True and again["llm_used"] is True


async def test_redis_outage_does_not_break_analysis(client):
    class DownRedis:
        async def get(self, *a, **k):
            raise ConnectionError("redis down")

        incr = expire = set = get

    set_redis(DownRedis())
    response = await client.post("/api/analyze", json={"text": SCAM_TEXT})
    assert response.status_code == 200 and response.json()["cached"] is False


async def test_scam_report_is_stored_redacted_and_kept_out_of_kb(client, db_session):
    verdict = (await client.post("/api/analyze", json={"text": SCAM_TEXT})).json()
    response = await client.post(
        "/api/reports",
        json={"text": SCAM_TEXT, "user_label": "scam", "verdict_id": verdict["verdict_id"]},
    )
    assert response.status_code == 201
    assert response.json()["review_status"] == "pending"

    report = db_session.scalars(select(UserReport)).one()
    assert "9876543210" not in report.text_redacted and "<PHONE>" in report.text_redacted
    assert str(report.verdict_id) == verdict["verdict_id"]
    assert report.reviewed is False and report.review_status == "pending"
    # Unreviewed reports never reach the knowledge base, so they can't be retrieved.
    assert db_session.scalars(select(KBChunk)).all() == []


async def test_report_endpoint_is_rate_limited(client, set_env):
    set_env(RATE_LIMIT_REQUESTS="2")
    body = {"text": VAGUE_TEXT, "user_label": "scam"}
    codes = [(await client.post("/api/reports", json=body)).status_code for _ in range(3)]
    assert codes == [201, 201, 429]


async def test_report_with_unknown_verdict_is_404(client):
    response = await client.post(
        "/api/reports",
        json={
            "text": SCAM_TEXT,
            "user_label": "scam",
            "verdict_id": "00000000-0000-0000-0000-000000000000",
        },
    )
    assert response.status_code == 404
