class ChatbotService:
    """Core chatbot orchestration entrypoint."""

    def respond(self, user_message: str) -> str:
        if not user_message.strip():
            return "Please provide a message."
        return f"Echo (replace with LLM response): {user_message}"
