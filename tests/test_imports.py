from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.chatbot import service as service_module
from genai_chatbot.config import settings
from genai_chatbot.prompt_flows.flow import run_prompt_flow
from genai_chatbot.rag.pipeline import RagPipeline
from genai_chatbot.rag.rag_pipeline import RAGPipeline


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
