from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.config import settings
from genai_chatbot.rag.rag_pipeline import RAGPipeline

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=(
        "API for chatbot responses and PDF chunking workflows. "
        "Swagger UI is available at `/docs`."
    ),
    openapi_tags=[
        {"name": "health", "description": "Service health endpoints."},
        {"name": "chat", "description": "Chatbot response endpoints."},
        {"name": "rag", "description": "RAG chunking endpoints for PDF documents."},
    ],
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)
service = ChatbotService()


class ChatRequest(BaseModel):
    message: str


class RagChunkRequest(BaseModel):
    file_paths: list[str] = Field(default_factory=list)
    chunk_size: int = Field(default=1000, gt=0)
    chunk_overlap: int = Field(default=150, ge=0)


class HealthResponse(BaseModel):
    status: str
    env: str


class ChatResponse(BaseModel):
    response: str


class ChunkPayload(BaseModel):
    content: str
    metadata: dict[str, Any]


class RagChunksResponse(BaseModel):
    chunk_count: int
    chunks: list[ChunkPayload]


class ErrorResponse(BaseModel):
    detail: str


@app.get("/health", response_model=HealthResponse, tags=["health"], summary="Health check")
def health() -> HealthResponse:
    return {"status": "ok", "env": settings.app_env}


@app.post("/chat", response_model=ChatResponse, tags=["chat"], summary="Chat with the assistant")
def chat(request: ChatRequest) -> ChatResponse:
    return {"response": service.respond(request.message)}


def _serialize_chunks(chunks: list) -> list[dict[str, Any]]:
    return [
        {
            "content": chunk.page_content,
            "metadata": dict(chunk.metadata),
        }
        for chunk in chunks
    ]


@app.post(
    "/rag/chunks/from-paths",
    response_model=RagChunksResponse,
    tags=["rag"],
    summary="Create chunks from PDF file paths",
    responses={400: {"model": ErrorResponse}},
)
def rag_chunks_from_paths(request: RagChunkRequest) -> RagChunksResponse:
    pipeline = RAGPipeline(chunk_size=request.chunk_size, chunk_overlap=request.chunk_overlap)
    try:
        _, chunks = pipeline.prepare_chunks_from_paths([Path(path) for path in request.file_paths])
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "chunk_count": len(chunks),
        "chunks": _serialize_chunks(chunks),
    }


@app.post(
    "/rag/chunks/upload",
    response_model=RagChunksResponse,
    tags=["rag"],
    summary="Upload PDF files and create chunks",
    responses={400: {"model": ErrorResponse}},
)
async def rag_chunks_upload(
    files: list[UploadFile] = File(...),
    chunk_size: int = Form(default=1000),
    chunk_overlap: int = Form(default=150),
) -> RagChunksResponse:
    if chunk_size <= 0:
        raise HTTPException(status_code=400, detail="chunk_size must be > 0")
    if chunk_overlap < 0:
        raise HTTPException(status_code=400, detail="chunk_overlap must be >= 0")

    pipeline = RAGPipeline(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    with TemporaryDirectory(prefix="rag-upload-") as temp_dir:
        temp_paths: list[Path] = []
        for upload in files:
            filename = upload.filename or "uploaded.pdf"
            file_path = Path(temp_dir) / Path(filename).name
            file_path.write_bytes(await upload.read())
            temp_paths.append(file_path)

        try:
            _, chunks = pipeline.prepare_chunks_from_paths(temp_paths)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "chunk_count": len(chunks),
        "chunks": _serialize_chunks(chunks),
    }
