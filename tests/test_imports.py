from genai_chatbot.chatbot.service import ChatbotService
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
