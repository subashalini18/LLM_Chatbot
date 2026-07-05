from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.config import settings


def main() -> None:
    service = ChatbotService()
    print(f"{settings.app_name} - OS Concepts Agent ({settings.app_env})")
    print("Type your question in English. Type 'exit' to quit.")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        reply = service.respond(user_input)
        print(f"Agent: {reply}")


if __name__ == "__main__":
    main()
