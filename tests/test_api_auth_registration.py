from fastapi.testclient import TestClient

from genai_chatbot.api import app as app_module
from genai_chatbot.config import settings
from genai_chatbot.rag.rag_query import RAGQueryResult


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _fake_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
    return RAGQueryResult(plan="plan", answer=f"assistant:{user_message}")


def test_register_returns_jwt_and_chat_accepts_it(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(settings, "api_auth_required", True)
    monkeypatch.setattr(settings, "api_auth_tokens", "dev-token:dev-user")
    monkeypatch.setattr(settings, "jwt_auth_enabled", True)
    monkeypatch.setattr(settings, "jwt_secret", "test-secret-value-with-32-bytes-min")
    monkeypatch.setattr(settings, "jwt_algorithm", "HS256")
    monkeypatch.setattr(settings, "jwt_expiry_minutes", 30)
    monkeypatch.setattr(settings, "jwt_issuer", "test-issuer")
    monkeypatch.setattr(settings, "registered_users_file", str(tmp_path / "users" / "users.json"))
    monkeypatch.setattr(settings, "chat_history_dir", str(tmp_path / "history"))
    monkeypatch.setattr(app_module.service, "respond_with_plan", _fake_respond_with_plan)
    app_module._clear_chat_memory()

    client = TestClient(app_module.app)
    register = client.post("/auth/register", json={"user_id": "alice", "email": "alice@example.com"})
    assert register.status_code == 200
    payload = register.json()
    assert payload["user_id"] == "alice"
    assert payload["token"]
    assert payload["token_type"] == "bearer"
    assert payload["expires_in_seconds"] == 1800

    chat = client.post("/chat", json={"message": "hello"}, headers=_auth_headers(payload["token"]))
    assert chat.status_code == 200
    assert chat.json()["response"] == "assistant:hello"


def test_register_rejects_duplicate_user(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(settings, "api_auth_required", True)
    monkeypatch.setattr(settings, "jwt_auth_enabled", True)
    monkeypatch.setattr(settings, "jwt_secret", "test-secret-value-with-32-bytes-min")
    monkeypatch.setattr(settings, "jwt_algorithm", "HS256")
    monkeypatch.setattr(settings, "jwt_expiry_minutes", 30)
    monkeypatch.setattr(settings, "jwt_issuer", "test-issuer")
    monkeypatch.setattr(settings, "registered_users_file", str(tmp_path / "users" / "users.json"))

    client = TestClient(app_module.app)
    first = client.post("/auth/register", json={"user_id": "alice"})
    second = client.post("/auth/register", json={"user_id": "alice"})

    assert first.status_code == 200
    assert second.status_code == 409
    assert "already registered" in second.json()["detail"]


def test_register_fails_loudly_on_jwt_misconfiguration(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(settings, "api_auth_required", True)
    monkeypatch.setattr(settings, "jwt_auth_enabled", True)
    monkeypatch.setattr(settings, "jwt_secret", "")
    monkeypatch.setattr(settings, "jwt_algorithm", "HS256")
    monkeypatch.setattr(settings, "jwt_expiry_minutes", 30)
    monkeypatch.setattr(settings, "jwt_issuer", "test-issuer")
    monkeypatch.setattr(settings, "registered_users_file", str(tmp_path / "users" / "users.json"))

    client = TestClient(app_module.app)
    response = client.post("/auth/register", json={"user_id": "alice"})

    assert response.status_code == 500
    assert "JWT_SECRET" in response.json()["detail"]
