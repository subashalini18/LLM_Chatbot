from genai_chatbot.config import settings
from genai_chatbot.rag.rag_query import run_rag_query

_tracing_configured = False


def _inject_truststore_if_available() -> None:
    try:
        import truststore
    except ImportError:
        return
    truststore.inject_into_ssl()


def _configure_tracing() -> None:
    global _tracing_configured

    if _tracing_configured:
        return

    if not settings.arize_tracing_enabled:
        return

    if not (settings.SPACE_ID and settings.ARIZE_API_KEY):
        raise ValueError(
            "Arize tracing is enabled (ARIZE_TRACING_ENABLED=true), but SPACE_ID and/or ARIZE_API_KEY are missing."
        )

    try:
        from arize.otel import Endpoint, register
        from openinference.instrumentation.langchain import LangChainInstrumentor
    except ImportError as exc:
        raise ImportError(
            "Arize tracing is enabled, but required packages are missing. "
            "Install 'arize-otel' and 'openinference-instrumentation-langchain'."
        ) from exc

    _inject_truststore_if_available()
    tracer_provider = register(
        space_id=settings.SPACE_ID,
        api_key=settings.ARIZE_API_KEY,
        project_name="LLM_Chat_bot",  # name this to whatever you would like
        endpoint=Endpoint.ARIZE_EUROPE,
    )
    LangChainInstrumentor().instrument(tracer_provider=tracer_provider)
    _tracing_configured = True


class ChatbotService:
    """Chatbot service that routes user queries through the RAG query pipeline."""

    def __init__(self) -> None:
        _configure_tracing()

    def respond(self, user_message: str) -> str:
        user_message = user_message.strip()
        if not user_message:
            return "Please provide a message."

        try:
            return run_rag_query(query=user_message)
        except ValueError as exc:
            if "OPENAI_API_KEY is required." in str(exc):
                return (
                    "OPENAI_API_KEY is not set. Set it in your environment to chat with the OS agent."
                )
            return str(exc)
