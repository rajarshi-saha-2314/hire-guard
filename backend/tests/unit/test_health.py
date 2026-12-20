from fastapi.testclient import TestClient

from app.api.routes import health
from app.config import get_settings, load_model_metrics
from app.main import app
from app.services.versions import Versions


def _patch_checks(monkeypatch, db_ok: bool, redis_ok: bool, model_ok: bool = True) -> None:
    async def fake_redis() -> bool:
        return redis_ok

    monkeypatch.setattr(health, "check_db", lambda: db_ok)
    monkeypatch.setattr(health, "check_redis", fake_redis)
    monkeypatch.setattr(health, "is_model_loaded", lambda: model_ok)
    monkeypatch.setattr(health, "current_versions", lambda: Versions("abc123", "local-def456"))


def test_health_ok_when_dependencies_up(monkeypatch):
    _patch_checks(monkeypatch, db_ok=True, redis_ok=True)
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["db"] is True and body["redis"] is True
    assert "model_loaded" in body
    assert body["model_version"] == "abc123" and body["prompt_version"] == "local-def456"


def test_health_reports_real_versions(monkeypatch):
    async def ok() -> bool:
        return True

    monkeypatch.setattr(health, "check_db", lambda: True)
    monkeypatch.setattr(health, "check_redis", ok)
    body = TestClient(app).get("/health").json()
    metrics = load_model_metrics(get_settings().model_path)
    assert body["model_version"] == metrics["model_version"]
    assert body["prompt_version"].startswith("local-")  # no LangFuse keys in tests


def test_health_degraded_when_db_down(monkeypatch):
    _patch_checks(monkeypatch, db_ok=False, redis_ok=True)
    response = TestClient(app).get("/health")
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "db": False,
        "redis": True,
        "model_loaded": True,
        "model_version": "abc123",
        "prompt_version": "local-def456",
        "rules_version": "none",
    }


def test_health_degraded_when_redis_down(monkeypatch):
    _patch_checks(monkeypatch, db_ok=True, redis_ok=False)
    response = TestClient(app).get("/health")
    assert response.status_code == 503
    assert response.json()["redis"] is False


def test_health_degraded_when_model_missing(monkeypatch):
    _patch_checks(monkeypatch, db_ok=True, redis_ok=True, model_ok=False)
    response = TestClient(app).get("/health")
    assert response.status_code == 503
    assert response.json()["model_loaded"] is False
