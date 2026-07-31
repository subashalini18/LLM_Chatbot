from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from genai_chatbot.api.auth import AuthenticatedUser, get_authenticated_user
from genai_chatbot.api.history_store import UserHistoryStore
from genai_chatbot.api.jwt_service import JWTConfigurationError, generate_jwt_token
from genai_chatbot.api.user_store import RegisteredUser, RegisteredUserStore
from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.config import settings
from genai_chatbot.rag.rag_pipeline import RAGPipeline
from genai_chatbot.rag.rag_query import ConversationTurn
from genai_chatbot.utils.logging import get_logger

app = FastAPI(
    title=settings.app_name,
    version="1.0.0",
    description=(
        "API for chatbot responses and PDF chunking workflows.\n\n"
        "Quick auth flow:\n"
        "1. Call `POST /auth/register` to create a user and receive a JWT bearer token.\n"
        "2. Click **Authorize** in Swagger UI and set `Bearer <token>`.\n"
        "3. Call `POST /chat` with your message; the authenticated token identity is authoritative.\n\n"
        "Static bearer tokens via `API_AUTH_TOKENS` are also supported for service-to-service access.\n"
        "Swagger UI is available at `/docs`."
    ),
    openapi_tags=[
        {"name": "health", "description": "Service health endpoints."},
        {"name": "auth", "description": "Authentication and user registration endpoints."},
        {"name": "chat", "description": "Chatbot response endpoints."},
        {"name": "rag", "description": "RAG chunking endpoints for PDF documents."},
    ],
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)
service = ChatbotService()
history_store = UserHistoryStore()
user_store = RegisteredUserStore()
_logger = get_logger(__name__)


def _clear_chat_memory() -> None:
    history_store.clear_all()


def _to_conversation_turns(turns: list["ConversationTurnRequest"]) -> list[ConversationTurn]:
    return [ConversationTurn(role=turn.role, content=turn.content) for turn in turns]


class ChatRequest(BaseModel):
    message: str = Field(
        ...,
        description="Current user message for the assistant.",
        examples=["What is process scheduling?"],
    )
    user_id: str | None = Field(
        default=None,
        description=(
            "Backward-compatibility field. Ignored for authorization; "
            "the Bearer/JWT token identity is always used."
        ),
        examples=["legacy-client-user-id"],
    )
    conversation_history: list["ConversationTurnRequest"] = Field(
        default_factory=list,
        description="Optional prior turns supplied by the client for additional context.",
    )
    model_config = {
        "json_schema_extra": {
            "examples": [
                {"message": "What is process scheduling?"},
                {
                    "message": "Summarize this in one sentence.",
                    "conversation_history": [
                        {"role": "user", "content": "Explain deadlock prevention."},
                        {"role": "assistant", "content": "Deadlock prevention removes at least one Coffman condition."},
                    ],
                },
            ]
        }
    }


class RegisterRequest(BaseModel):
    user_id: str = Field(
        min_length=3,
        max_length=80,
        pattern=r"^[A-Za-z0-9._-]+$",
        description="Unique user identifier used as token subject (`sub`).",
        examples=["alice"],
    )
    email: str | None = Field(
        default=None,
        max_length=320,
        description="Optional user email.",
        examples=["alice@example.com"],
    )
    display_name: str | None = Field(
        default=None,
        max_length=120,
        description="Optional friendly display name.",
        examples=["Alice"],
    )
    model_config = {
        "json_schema_extra": {"examples": [{"user_id": "alice", "email": "alice@example.com", "display_name": "Alice"}]}
    }


class ConversationTurnRequest(BaseModel):
    role: Literal["user", "assistant", "system"] = Field(
        ...,
        description="Speaker role for the turn.",
        examples=["user"],
    )
    content: str = Field(..., description="Turn text content.", examples=["What is paging?"])


class RegisterResponse(BaseModel):
    user_id: str
    token: str
    token_type: str = "bearer"
    expires_in_seconds: int
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "user_id": "alice",
                    "token": "<jwt-token>",
                    "token_type": "bearer",
                    "expires_in_seconds": 1800,
                }
            ]
        }
    }


class RagChunkRequest(BaseModel):
    file_paths: list[str] = Field(
        default_factory=list,
        description="Absolute or relative PDF file paths accessible to the API process.",
        examples=[["raw_data_files/os_notes.pdf"]],
    )
    chunk_size: int = Field(default=1000, gt=0, description="Chunk size in characters.")
    chunk_overlap: int = Field(default=150, ge=0, description="Character overlap between chunks.")
    model_config = {
        "json_schema_extra": {
            "examples": [{"file_paths": ["raw_data_files/os_notes.pdf"], "chunk_size": 1000, "chunk_overlap": 150}]
        }
    }


class HealthResponse(BaseModel):
    status: str
    env: str


class ChatResponse(BaseModel):
    response: str = Field(..., description="Assistant answer text.")
    plan: str = Field(default="", description="Optional reasoning/retrieval plan summary.")
    retrieved_chunk_count: int = Field(default=0, ge=0, description="Number of chunks retrieved by the RAG query.")
    document_references: list[str] = Field(
        default_factory=list,
        description="Human-readable source citations with document names, pages, and chunk IDs.",
    )
    document_references_text: str = Field(
        default="No document references available.",
        description="Formatted reference block for direct display to users.",
    )
    conversation_history: list["ConversationTurnRequest"] = Field(
        default_factory=list,
        description="Full persisted history for the authenticated user after this turn.",
    )
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "response": "Process scheduling chooses which ready process gets CPU time next.",
                    "plan": "1. Retrieve OS scheduling context 2. Provide concise answer",
                    "retrieved_chunk_count": 4,
                    "document_references": [
                        "[S1] os_notes.pdf (page 4, chunk 1)",
                        "[S2] os_textbook.pdf (page 33, chunk 2)",
                    ],
                    "document_references_text": (
                        "Document references:\n"
                        "- [S1] os_notes.pdf (page 4, chunk 1)\n"
                        "- [S2] os_textbook.pdf (page 33, chunk 2)"
                    ),
                    "conversation_history": [
                        {"role": "user", "content": "What is process scheduling?"},
                        {
                            "role": "assistant",
                            "content": "Process scheduling chooses which ready process gets CPU time next.",
                        },
                    ],
                }
            ]
        }
    }


class ChunkPayload(BaseModel):
    content: str
    metadata: dict[str, Any]


class RagChunksResponse(BaseModel):
    chunk_count: int
    chunks: list[ChunkPayload]
    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "chunk_count": 1,
                    "chunks": [
                        {
                            "content": "A process is a program in execution...",
                            "metadata": {
                                "source_file": "os_notes.pdf",
                                "page": 1,
                                "chunk_index": 0,
                                "chunk_id": "os_notes-p1-c0",
                            },
                        }
                    ],
                }
            ]
        }
    }


class ErrorResponse(BaseModel):
    detail: str


@app.get("/health", response_model=HealthResponse, tags=["health"], summary="Health check")
def health() -> HealthResponse:
    return {"status": "ok", "env": settings.app_env}


@app.post(
    "/auth/register",
    response_model=RegisterResponse,
    tags=["auth"],
    summary="Register a user and return a JWT token",
    description=(
        "Registers a user and issues a JWT bearer token.\n\n"
        "Use the returned token in `Authorization: Bearer <token>` when calling protected endpoints such as `/chat`."
    ),
    responses={409: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)
def register_user(request: RegisterRequest) -> RegisterResponse:
    created_at = datetime.now(timezone.utc).isoformat()
    user = RegisteredUser(
        user_id=request.user_id.strip(),
        email=request.email.strip() if request.email and request.email.strip() else None,
        display_name=request.display_name.strip() if request.display_name and request.display_name.strip() else None,
        created_at=created_at,
    )
    try:
        token = generate_jwt_token(user.user_id)
        user_store.register(user)
    except JWTConfigurationError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except ValueError as exc:
        if "already registered" in str(exc):
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except OSError as exc:
        raise HTTPException(status_code=500, detail="Failed to persist registered user.") from exc
    _logger.info("registered user_id=%s", user.user_id)
    return {
        "user_id": user.user_id,
        "token": token,
        "token_type": "bearer",
        "expires_in_seconds": settings.jwt_expiry_minutes * 60,
    }


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["chat"],
    summary="Chat with the assistant (Bearer/JWT required)",
    description=(
        "Returns an assistant response and updates per-user conversation memory.\n\n"
        "**Authentication:** Send `Authorization: Bearer <token>`.\n"
        "- Accepts static bearer tokens configured in `API_AUTH_TOKENS`.\n"
        "- Accepts JWT bearer tokens when `JWT_AUTH_ENABLED=true`.\n"
        "- The authenticated token user is authoritative; request body `user_id` is ignored for identity."
    ),
    responses={
        401: {
            "model": ErrorResponse,
            "description": "Missing or invalid bearer token.",
            "content": {"application/json": {"example": {"detail": "Missing or invalid authentication scheme."}}},
        },
        500: {"model": ErrorResponse},
    },
)
def chat(request: ChatRequest, authenticated_user: AuthenticatedUser = Depends(get_authenticated_user)) -> ChatResponse:
    try:
        memory_history = history_store.load(authenticated_user.user_id)
    except ValueError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    request_history = _to_conversation_turns(request.conversation_history)
    combined_history = memory_history + request_history
    history_for_query = combined_history or None

    try:
        result = service.respond_with_plan(request.message, conversation_history=history_for_query)
    except (RuntimeError, ValueError) as exc:
        _logger.exception("RAG retrieval failed for user_id=%s", authenticated_user.user_id)
        raise HTTPException(status_code=500, detail=f"RAG retrieval failed: {exc}") from exc
    response = result.answer
    updated_history = combined_history + [
        ConversationTurn(role="user", content=request.message),
        ConversationTurn(role="assistant", content=response),
    ]

    if request.message.strip():
        try:
            history_store.save(authenticated_user.user_id, updated_history)
        except OSError as exc:
            raise HTTPException(status_code=500, detail="Failed to persist chat history.") from exc
    if request.user_id and request.user_id != authenticated_user.user_id:
        _logger.warning("request user_id is ignored because authenticated identity is authoritative.")
    return {
        "response": response,
        "plan": result.plan,
        "retrieved_chunk_count": result.retrieved_chunk_count,
        "document_references": [reference.to_text() for reference in result.document_references],
        "document_references_text": result.document_references_text,
        "conversation_history": [{"role": turn.role, "content": turn.content} for turn in updated_history],
    }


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
    description=(
        "Loads PDF files from server-side paths and returns extracted chunks.\n\n"
        "This endpoint does not generate embeddings and does not write to pgvector.\n"
        "Use the ingestion CLI (`python -m genai_chatbot.rag.rag_pipeline`) for embedding + DB ingest.\n"
        "This endpoint does not require auth and is intended for controlled internal usage."
    ),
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
    description=(
        "Uploads one or more PDF files and returns extracted chunks.\n\n"
        "This endpoint does not generate embeddings and does not write to pgvector.\n"
        "Use the ingestion CLI (`python -m genai_chatbot.rag.rag_pipeline`) for embedding + DB ingest.\n"
        "Send multipart/form-data with `files`, and optional `chunk_size`/`chunk_overlap`."
    ),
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
