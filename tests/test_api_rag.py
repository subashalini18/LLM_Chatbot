from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document

from genai_chatbot.api import app as app_module
from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.config import settings
from genai_chatbot.rag.rag_query import ConversationTurn, DocumentReference, RAGQueryResult
from genai_chatbot.rag.rag_pipeline import RAGPipeline


def _mock_prepare_chunks_from_paths(self, paths):  # noqa: ANN001, ANN202
    path = Path(list(paths)[0]).name
    docs = [Document(page_content="Page text", metadata={"source_file": path, "page": 1})]
    chunks = [
        Document(
            page_content="Chunk text",
            metadata={"source_file": path, "page": 1, "chunk_index": 0, "chunk_id": "chunk-1"},
        )
    ]
    return docs, chunks


def _auth_headers(token: str = "dev-token") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _configure_test_auth_and_history(tmp_path, monkeypatch) -> None:  # noqa: ANN001
    monkeypatch.setattr(settings, "api_auth_required", True)
    monkeypatch.setattr(settings, "api_auth_tokens", "dev-token:dev-user")
    monkeypatch.setattr(settings, "chat_history_dir", str(tmp_path / "history"))
    app_module._clear_chat_memory()


def test_rag_chunks_from_paths_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(RAGPipeline, "prepare_chunks_from_paths", _mock_prepare_chunks_from_paths)
    client = TestClient(app_module.app)

    response = client.post(
        "/rag/chunks/from-paths",
        json={"file_paths": ["C:/tmp/mock.pdf"], "chunk_size": 300, "chunk_overlap": 50},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["chunk_count"] == 1
    assert payload["chunks"][0]["metadata"]["chunk_id"] == "chunk-1"


def test_rag_chunks_upload_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(RAGPipeline, "prepare_chunks_from_paths", _mock_prepare_chunks_from_paths)
    client = TestClient(app_module.app)

    files = [("files", ("sample.pdf", b"%PDF-1.4\nfake", "application/pdf"))]
    response = client.post("/rag/chunks/upload", files=files, data={"chunk_size": "400", "chunk_overlap": "50"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["chunk_count"] == 1
    assert payload["chunks"][0]["content"] == "Chunk text"


def test_swagger_and_openapi_endpoints_available() -> None:
    client = TestClient(app_module.app)

    docs_response = client.get("/docs")
    assert docs_response.status_code == 200
    assert "Swagger UI" in docs_response.text

    openapi_response = client.get("/openapi.json")
    assert openapi_response.status_code == 200
    assert openapi_response.json()["info"]["title"]


def test_chat_backward_compatible_payload(monkeypatch) -> None:
    app_module._clear_chat_memory()
    captured = {}

    def fake_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
        captured["message"] = user_message
        captured["history"] = conversation_history
        return RAGQueryResult(plan="1. Retrieve context", answer="ok", retrieved_chunk_count=3)

    monkeypatch.setattr(app_module.service, "respond_with_plan", fake_respond_with_plan)
    client = TestClient(app_module.app)

    response = client.post("/chat", json={"message": "hello"}, headers=_auth_headers())
    assert response.status_code == 200
    assert response.json() == {
        "response": "ok",
        "plan": "1. Retrieve context",
        "retrieved_chunk_count": 3,
        "document_references": [],
        "document_references_text": "No document references available.",
        "conversation_history": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "ok"},
        ],
    }
    assert captured["message"] == "hello"
    assert captured["history"] is None


def test_chat_memory_persists_for_same_authenticated_user_and_is_forwarded(monkeypatch) -> None:
    app_module._clear_chat_memory()
    calls = []

    def fake_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
        calls.append((user_message, conversation_history))
        return RAGQueryResult(plan="plan", answer=f"assistant:{user_message}")

    monkeypatch.setattr(app_module.service, "respond_with_plan", fake_respond_with_plan)
    client = TestClient(app_module.app)

    first = client.post("/chat", json={"message": "first question"}, headers=_auth_headers())
    second = client.post("/chat", json={"message": "second question"}, headers=_auth_headers())

    assert first.status_code == 200
    assert second.status_code == 200
    assert first.json()["conversation_history"] == [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "assistant:first question"},
    ]
    assert second.json()["conversation_history"] == [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "assistant:first question"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "assistant:second question"},
    ]
    assert calls[0][1] is None
    assert calls[1][1] == [
        ConversationTurn(role="user", content="first question"),
        ConversationTurn(role="assistant", content="assistant:first question"),
    ]


def test_chat_response_contains_full_request_context_history(monkeypatch) -> None:
    app_module._clear_chat_memory()
    captured = {}

    def fake_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
        captured["history"] = conversation_history
        return RAGQueryResult(plan="plan", answer="assistant answer")

    monkeypatch.setattr(app_module.service, "respond_with_plan", fake_respond_with_plan)
    client = TestClient(app_module.app)

    response = client.post(
        "/chat",
        json={
            "message": "new question",
            "conversation_history": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "previous question"},
                {"role": "assistant", "content": "previous answer"},
            ],
        },
        headers=_auth_headers(),
    )

    assert response.status_code == 200
    assert captured["history"] == [
        ConversationTurn(role="system", content="You are helpful."),
        ConversationTurn(role="user", content="previous question"),
        ConversationTurn(role="assistant", content="previous answer"),
    ]
    assert response.json()["conversation_history"] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "previous question"},
        {"role": "assistant", "content": "previous answer"},
        {"role": "user", "content": "new question"},
        {"role": "assistant", "content": "assistant answer"},
    ]


def test_chat_memory_isolated_between_users(monkeypatch) -> None:
    app_module._clear_chat_memory()
    monkeypatch.setattr(settings, "api_auth_tokens", "token-a:user-a,token-b:user-b")
    calls = []

    def fake_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
        calls.append((user_message, conversation_history))
        return RAGQueryResult(plan="plan", answer=f"assistant:{user_message}")

    monkeypatch.setattr(app_module.service, "respond_with_plan", fake_respond_with_plan)
    client = TestClient(app_module.app)

    first_user = client.post("/chat", json={"message": "hello"}, headers=_auth_headers("token-a"))
    second_user = client.post("/chat", json={"message": "hello"}, headers=_auth_headers("token-b"))

    assert first_user.status_code == 200
    assert second_user.status_code == 200
    assert first_user.json()["conversation_history"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "assistant:hello"},
    ]
    assert second_user.json()["conversation_history"] == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "assistant:hello"},
    ]
    assert calls[0][1] is None
    assert calls[1][1] is None


def test_chat_requires_authentication_header(monkeypatch) -> None:
    app_module._clear_chat_memory()

    def fake_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
        return RAGQueryResult(plan="plan", answer=f"assistant:{user_message}")

    monkeypatch.setattr(app_module.service, "respond_with_plan", fake_respond_with_plan)
    client = TestClient(app_module.app)

    response = client.post("/chat", json={"message": "hello"})

    assert response.status_code == 401
    assert response.json()["detail"] == "Missing or invalid authentication scheme."


def test_chat_ignores_body_user_id_and_uses_authenticated_identity(monkeypatch) -> None:
    app_module._clear_chat_memory()
    monkeypatch.setattr(settings, "api_auth_tokens", "token-a:user-a,token-b:user-b")

    def fake_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
        return RAGQueryResult(plan="plan", answer=f"assistant:{user_message}")

    monkeypatch.setattr(app_module.service, "respond_with_plan", fake_respond_with_plan)
    client = TestClient(app_module.app)

    first = client.post("/chat", json={"message": "hello", "user_id": "user-b"}, headers=_auth_headers("token-a"))
    second = client.post("/chat", json={"message": "hello again"}, headers=_auth_headers("token-a"))
    other = client.post("/chat", json={"message": "hello"}, headers=_auth_headers("token-b"))

    assert first.status_code == 200
    assert second.status_code == 200
    assert other.status_code == 200
    assert len(second.json()["conversation_history"]) == 4
    assert len(other.json()["conversation_history"]) == 2


def test_chat_returns_500_when_rag_retrieval_fails(monkeypatch) -> None:
    app_module._clear_chat_memory()

    def failing_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
        raise ValueError("PGVECTOR_USER is required.")

    monkeypatch.setattr(app_module.service, "respond_with_plan", failing_respond_with_plan)
    client = TestClient(app_module.app)

    response = client.post("/chat", json={"message": "hello"}, headers=_auth_headers())

    assert response.status_code == 500
    assert response.json()["detail"] == "RAG retrieval failed: PGVECTOR_USER is required."


def test_service_forwards_history_to_run_rag_query(monkeypatch) -> None:
    captured = {}

    def fake_run_rag_query(*, query: str, conversation_history=None, **kwargs) -> str:  # noqa: ANN001, ANN003, ANN202
        captured["query"] = query
        captured["history"] = conversation_history
        captured["kwargs"] = kwargs
        return "answer"

    monkeypatch.setattr("genai_chatbot.chatbot.service.run_rag_query", fake_run_rag_query)
    service = ChatbotService()
    history = [ConversationTurn(role="user", content="prior")]

    response = service.respond("current", conversation_history=history)
    assert response == "answer"
    assert captured["query"] == "current"
    assert captured["history"] == history


def test_chat_returns_readable_document_references(monkeypatch) -> None:
    app_module._clear_chat_memory()

    def fake_respond_with_plan(user_message: str, conversation_history=None) -> RAGQueryResult:  # noqa: ANN001, ANN202
        return RAGQueryResult(
            plan="1. retrieve",
            answer=f"assistant:{user_message} [S1]",
            retrieved_chunk_count=2,
            document_references=[
                DocumentReference(source_id="S1", document_name="os_notes.pdf", page="2", chunk_index="0")
            ],
            document_references_text="Document references:\n- [S1] os_notes.pdf (page 2, chunk 0)",
        )

    monkeypatch.setattr(app_module.service, "respond_with_plan", fake_respond_with_plan)
    client = TestClient(app_module.app)

    response = client.post("/chat", json={"message": "hello"}, headers=_auth_headers())

    assert response.status_code == 200
    payload = response.json()
    assert payload["document_references"] == ["[S1] os_notes.pdf (page 2, chunk 0)"]
    assert payload["document_references_text"] == "Document references:\n- [S1] os_notes.pdf (page 2, chunk 0)"
