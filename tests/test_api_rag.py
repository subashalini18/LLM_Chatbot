from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.documents import Document

from genai_chatbot.api.app import app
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


def test_rag_chunks_from_paths_endpoint(monkeypatch) -> None:
    monkeypatch.setattr(RAGPipeline, "prepare_chunks_from_paths", _mock_prepare_chunks_from_paths)
    client = TestClient(app)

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
    client = TestClient(app)

    files = [("files", ("sample.pdf", b"%PDF-1.4\nfake", "application/pdf"))]
    response = client.post("/rag/chunks/upload", files=files, data={"chunk_size": "400", "chunk_overlap": "50"})

    assert response.status_code == 200
    payload = response.json()
    assert payload["chunk_count"] == 1
    assert payload["chunks"][0]["content"] == "Chunk text"


def test_swagger_and_openapi_endpoints_available() -> None:
    client = TestClient(app)

    docs_response = client.get("/docs")
    assert docs_response.status_code == 200
    assert "Swagger UI" in docs_response.text

    openapi_response = client.get("/openapi.json")
    assert openapi_response.status_code == 200
    assert openapi_response.json()["info"]["title"]
