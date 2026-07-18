from langchain_core.documents import Document

from genai_chatbot.rag import rag_pipeline as rag_pipeline_module
from genai_chatbot.rag.rag_pipeline import RAGPipeline


def test_chunk_documents_adds_chunk_metadata() -> None:
    pipeline = RAGPipeline(chunk_size=20, chunk_overlap=0)
    documents = [
        Document(
            page_content="Operating systems schedule processes and manage memory.",
            metadata={
                "source": "sample.pdf",
                "source_file": "sample.pdf",
                "source_sha256": "abc123",
                "page": 1,
            },
        )
    ]

    chunks = pipeline.chunk_documents(documents)

    assert chunks
    for chunk in chunks:
        assert "chunk_id" in chunk.metadata
        assert "chunk_index" in chunk.metadata


def test_load_documents_from_paths_rejects_non_pdf(tmp_path) -> None:
    text_file = tmp_path / "not_pdf.txt"
    text_file.write_text("plain text", encoding="utf-8")
    pipeline = RAGPipeline()

    try:
        pipeline.load_documents_from_paths([text_file])
        assert False, "Expected ValueError for non-PDF file"
    except ValueError as exc:
        assert "Only PDF files are supported" in str(exc)


def test_check_database_connection_prints_verbose_status(monkeypatch, capsys) -> None:
    pipeline = RAGPipeline()

    class FakeCursor:
        def __init__(self) -> None:
            self._result = None

        def __enter__(self):  # noqa: ANN204
            return self

        def __exit__(self, exc_type, exc, tb):  # noqa: ANN001, ANN204
            return False

        def execute(self, query: str) -> None:
            if "current_database" in query:
                self._result = ("llm_chatbot_OS", "postgres", "16.3")
            elif "pg_extension" in query:
                self._result = ("vector",)

        def fetchone(self):  # noqa: ANN204
            return self._result

    class FakeConnection:
        def __enter__(self):  # noqa: ANN204
            return self

        def __exit__(self, exc_type, exc, tb):  # noqa: ANN001, ANN204
            return False

        def cursor(self) -> FakeCursor:
            return FakeCursor()

    def fake_connect(*, host: str, port: int, dbname: str, user: str, password: str, connect_timeout: int):  # noqa: ANN001, ANN202
        assert host == "localhost"
        assert port == 5432
        assert dbname == "llm_chatbot_OS"
        assert user == "postgres"
        assert password == "secret"
        assert connect_timeout == 10
        return FakeConnection()

    monkeypatch.setattr(rag_pipeline_module.psycopg, "connect", fake_connect)
    monkeypatch.setattr(rag_pipeline_module.settings, "pgvector_user", "postgres")
    monkeypatch.setattr(rag_pipeline_module.settings, "pgvector_password", "secret")
    monkeypatch.setattr(rag_pipeline_module.settings, "pgvector_host", "localhost")
    monkeypatch.setattr(rag_pipeline_module.settings, "pgvector_port", 5432)
    monkeypatch.setattr(rag_pipeline_module.settings, "pgvector_db", "llm_chatbot_OS")

    pipeline.check_database_connection(verbose=True)

    output = capsys.readouterr().out
    assert "[db-check] Starting PostgreSQL connectivity check..." in output
    assert "[db-check] connection established successfully" in output
    assert "[db-check] vector_extension_installed=True" in output
