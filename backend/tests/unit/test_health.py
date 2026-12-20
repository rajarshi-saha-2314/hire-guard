from fastapi.testclient import TestClient

from app.api.routes import health
from app.main import app


def _patch_checks(monkeypatch, db_ok: bool, redis_ok: bool) -> None:
    async def fake_redis() -> bool:
        return redis_ok

    monkeypatch.setattr(health, "check_db", lambda: db_ok)
    monkeypatch.setattr(health, "check_redis", fake_redis)


def test_health_ok_when_dependencies_up(monkeypatch):
    _patch_checks(monkeypatch, db_ok=True, redis_ok=True)
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["db"] is True and body["redis"] is True
    assert "model_loaded" in body


def test_health_degraded_when_db_down(monkeypatch):
    _patch_checks(monkeypatch, db_ok=False, redis_ok=True)
    response = TestClient(app).get("/health")
    assert response.status_code == 503
    assert response.json() == {
        "status": "degraded",
        "db": False,
        "redis": True,
        "model_loaded": False,
    }


def test_health_degraded_when_redis_down(monkeypatch):
    _patch_checks(monkeypatch, db_ok=True, redis_ok=False)
    response = TestClient(app).get("/health")
    assert response.status_code == 503
    assert response.json()["redis"] is False
