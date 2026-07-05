from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.prompt_flows.flow import run_prompt_flow
from genai_chatbot.rag.pipeline import RagPipeline


def test_scaffold_imports_and_smoke() -> None:
    service = ChatbotService()
    assert service.respond(" ") == "Please provide a message."
    assert "OPENAI_API_KEY is not set" in service.respond("What is process scheduling?")

    rag = RagPipeline()
    assert rag.retrieve_context("what is this")

    assert run_prompt_flow("hello")
