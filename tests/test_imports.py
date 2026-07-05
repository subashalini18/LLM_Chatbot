from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.prompt_flows.flow import run_prompt_flow
from genai_chatbot.rag.pipeline import RagPipeline


def test_scaffold_imports_and_smoke() -> None:
    service = ChatbotService()
    assert "Echo" in service.respond("hi")

    rag = RagPipeline()
    assert rag.retrieve_context("what is this")

    assert run_prompt_flow("hello")
