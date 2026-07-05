from fastapi import FastAPI
from pydantic import BaseModel

from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.config import settings

app = FastAPI(title=settings.app_name)
service = ChatbotService()


class ChatRequest(BaseModel):
    message: str


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "env": settings.app_env}


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, str]:
    return {"response": service.respond(request.message)}
