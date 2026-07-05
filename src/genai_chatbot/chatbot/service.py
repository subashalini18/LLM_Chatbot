from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from genai_chatbot.config import settings


OS_ONLY_SYSTEM_PROMPT = (
    "You are an assistant for computer operating system concepts only. "
    "Answer only questions about OS concepts like processes, threads, CPU scheduling, "
    "memory management, file systems, synchronization, deadlocks, kernels, shell basics, "
    "virtualization, and OS security. "
    "If a question is outside computer operating system concepts, reply exactly with: "
    "'I can only answer questions about computer operating system concepts.'"
)


class ChatbotService:
    """Minimal LangChain chatbot service constrained to OS concepts."""

    def __init__(self) -> None:
        self._llm = None
        if settings.openai_api_key:
            self._llm = ChatOpenAI(
                model=settings.openai_model,
                api_key=settings.openai_api_key,
                temperature=0,
            )

    def respond(self, user_message: str) -> str:
        user_message = user_message.strip()
        if not user_message:
            return "Please provide a message."

        if self._llm is None:
            return (
                "OPENAI_API_KEY is not set. Set it in your environment to chat with the OS agent."
            )

        response = self._llm.invoke(
            [
                SystemMessage(content=OS_ONLY_SYSTEM_PROMPT),
                HumanMessage(content=user_message),
            ]
        )
        return str(response.content).strip()
