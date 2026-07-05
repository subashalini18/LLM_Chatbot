from genai_chatbot.config import settings


def main() -> None:
    print(f"{settings.app_name} scaffold is ready in {settings.app_env} mode.")
    print("Next: implement providers, retrieval, and API handlers.")


if __name__ == "__main__":
    main()
