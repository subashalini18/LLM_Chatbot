from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.chatbot import service as service_module
from genai_chatbot.config import settings
from genai_chatbot.prompt_flows.flow import run_prompt_flow
from genai_chatbot.rag.pipeline import RagPipeline
from genai_chatbot.rag.rag_pipeline import RAGPipeline
from genai_chatbot.rag.rag_query import RAGQueryResult


def test_scaffold_imports_and_smoke(monkeypatch) -> None:
    monkeypatch.setattr(settings, "openai_api_key", "")
    service = ChatbotService()
    assert service.respond(" ") == "Please provide a message."
    assert "OPENAI_API_KEY is not set" in service.respond("What is process scheduling?")

    rag = RagPipeline()
    assert rag.retrieve_context("what is this")
    assert isinstance(RAGPipeline(), RAGPipeline)

    assert run_prompt_flow("hello")


def test_chat_service_routes_queries_through_rag_query(monkeypatch) -> None:
    captured = {}

    def _mock_run_rag_query(*, query: str, **_: object) -> str:
        captured["query"] = query
        return "rag-response"

    monkeypatch.setattr(service_module, "run_rag_query", _mock_run_rag_query)
    service = ChatbotService()
    response = service.respond("What is a thread?")

    assert response == "rag-response"
    assert captured["query"] == "What is a thread?"


def test_chat_service_routes_queries_through_rag_query_with_plan(monkeypatch) -> None:
    captured = {}

    def _mock_run_rag_query_with_plan(*, query: str, **_: object) -> RAGQueryResult:
        captured["query"] = query
        return RAGQueryResult(plan="1. retrieve", answer="rag-response")

    monkeypatch.setattr(service_module, "run_rag_query_with_plan", _mock_run_rag_query_with_plan)
    service = ChatbotService()
    result = service.respond_with_plan("What is a process?")

    assert result.answer == "rag-response"
    assert result.plan == "1. retrieve"
    assert captured["query"] == "What is a process?"


def test_chat_service_raises_non_openai_value_errors(monkeypatch) -> None:
    def _mock_run_rag_query_with_plan(*, query: str, **_: object) -> RAGQueryResult:  # noqa: ARG001
        raise ValueError("PGVECTOR_USER is required.")

    monkeypatch.setattr(service_module, "run_rag_query_with_plan", _mock_run_rag_query_with_plan)
    service = ChatbotService()

    try:
        service.respond_with_plan("What is a process?")
        assert False, "Expected ValueError to be raised for non-OPENAI configuration errors."
    except ValueError as exc:
        assert str(exc) == "PGVECTOR_USER is required."
