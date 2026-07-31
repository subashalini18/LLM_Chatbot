from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from urllib.parse import quote_plus

import psycopg
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector

from ..config import settings
from .agent_invoker import RAGAgentInvoker, citation_warnings
from .prompt_config import ANSWER_SYSTEM_PROMPT, PLAN_SYSTEM_PROMPT
from ..utils.logging import get_logger

_logger = get_logger(__name__)
_AGENT_INVOKER = RAGAgentInvoker()
_GROUNDING_FAIL_CLOSED_RESPONSE = (
    "I'm unable to answer from the retrieved context. "
    "Please refine your question so I can ground the answer in available sources."
)


@dataclass
class RetrievedChunk:
    source_id: str
    score: float
    source_file: str
    page: str
    chunk_index: str
    content: str


@dataclass
class ConversationTurn:
    role: str
    content: str


@dataclass
class RAGQueryResult:
    plan: str
    answer: str
    retrieved_chunk_count: int = 0
    document_references: list["DocumentReference"] = field(default_factory=list)
    document_references_text: str = "No document references available."


@dataclass
class DocumentReference:
    source_id: str
    document_name: str
    page: str
    chunk_index: str

    def to_text(self) -> str:
        return f"[{self.source_id}] {self.document_name} (page {self.page}, chunk {self.chunk_index})"


def _build_connection_string() -> str:
    user = settings.pgvector_user
    password = settings.pgvector_password
    host = settings.pgvector_host
    port = settings.pgvector_port
    db_name = settings.pgvector_db

    if not user:
        raise ValueError("PGVECTOR_USER is required.")
    if not password:
        raise ValueError("PGVECTOR_PASSWORD is required.")
    if not host:
        raise ValueError("PGVECTOR_HOST is required.")
    if not db_name:
        raise ValueError("PGVECTOR_DB is required.")

    encoded_password = quote_plus(password)
    return f"postgresql+psycopg://{user}:{encoded_password}@{host}:{port}/{db_name}"


def _check_pgvector_connection() -> None:
    user = settings.pgvector_user
    password = settings.pgvector_password
    host = settings.pgvector_host
    port = settings.pgvector_port
    db_name = settings.pgvector_db
    _build_connection_string()

    try:
        with psycopg.connect(
            host=host,
            port=port,
            dbname=db_name,
            user=user,
            password=password,
            connect_timeout=20,
        ) as conn:
            with conn.cursor() as cursor:
                cursor.execute("SELECT pg_backend_pid(), current_database(), current_user")
                backend_pid, current_db, current_user = cursor.fetchone()
    except psycopg.Error as exc:
        raise RuntimeError(
            f"Failed to connect to PostgreSQL at {host}:{port}/{db_name} as user '{user}'."
        ) from exc

    _logger.info(
        "pgvector connectivity check passed backend_pid=%s current_database=%s current_user=%s",
        backend_pid,
        current_db,
        current_user,
    )


def _citation_fields(doc: Document) -> tuple[str, str, str]:
    source_file = str(doc.metadata.get("source_file") or doc.metadata.get("source") or "unknown")
    page = str(doc.metadata.get("page", "?"))
    chunk_index = str(doc.metadata.get("chunk_index", "?"))
    return source_file, page, chunk_index


def _retrieve_chunks(vector_store: PGVector, query: str, top_k: int) -> list[RetrievedChunk]:
    results = vector_store.similarity_search_with_score(query=query, k=top_k)
    chunks: list[RetrievedChunk] = []
    for idx, (doc, score) in enumerate(results, start=1):
        source_file, page, chunk_index = _citation_fields(doc)
        chunks.append(
            RetrievedChunk(
                source_id=f"S{idx}",
                score=float(score),
                source_file=source_file,
                page=page,
                chunk_index=chunk_index,
                content=doc.page_content.strip(),
            )
        )
    return chunks


def _format_context(chunks: list[RetrievedChunk], max_context_chars: int) -> str:
    assembled: list[str] = []
    current_chars = 0
    for chunk in chunks:
        unit = (
            f"[{chunk.source_id}] source={chunk.source_file} page={chunk.page} "
            f"chunk={chunk.chunk_index}\n{chunk.content}\n"
        )
        if assembled and current_chars + len(unit) > max_context_chars:
            break
        assembled.append(unit)
        current_chars += len(unit)
    return "\n".join(assembled)


def _sources_section(chunks: list[RetrievedChunk]) -> str:
    lines = []
    seen: set[tuple[str, str, str]] = set()
    for chunk in chunks:
        key = (chunk.source_file, chunk.page, chunk.chunk_index)
        if key in seen:
            continue
        seen.add(key)
        lines.append(f"- [{chunk.source_id}] {chunk.source_file} (page {chunk.page}, chunk {chunk.chunk_index})")
    return "\n".join(lines) if lines else "- none"


def _build_document_references(chunks: list[RetrievedChunk], answer: str | None = None) -> list[DocumentReference]:
    cited_source_ids = set(re.findall(r"\[(S\d+)\]", answer or ""))
    use_only_cited = bool(cited_source_ids)
    references: list[DocumentReference] = []
    seen: set[tuple[str, str, str, str]] = set()
    for chunk in chunks:
        if use_only_cited and chunk.source_id not in cited_source_ids:
            continue
        key = (chunk.source_id, chunk.source_file, chunk.page, chunk.chunk_index)
        if key in seen:
            continue
        seen.add(key)
        references.append(
            DocumentReference(
                source_id=chunk.source_id,
                document_name=chunk.source_file,
                page=chunk.page,
                chunk_index=chunk.chunk_index,
            )
        )
    return references


def _format_document_references_text(references: list[DocumentReference]) -> str:
    if not references:
        return "No document references available."
    lines = [f"- {reference.to_text()}" for reference in references]
    return "Document references:\n" + "\n".join(lines)


def _print_retrieval_debug(chunks: list[RetrievedChunk], query: str) -> None:
    _logger.debug("Query: %s", query)
    if not chunks:
        _logger.warning("No chunks retrieved.")
        return
    _logger.debug("Retrieved %d chunks:", len(chunks))
    for chunk in chunks:
        snippet = re.sub(r"\s+", " ", chunk.content)[:220]
        _logger.debug("%s score=%.6f %s p%s c%s :: %s", chunk.source_id, chunk.score, chunk.source_file, chunk.page, chunk.chunk_index, snippet)
    _logger.debug("Sources:")
    _logger.debug(_sources_section(chunks))


def _grounding_checks(answer: str, chunks: list[RetrievedChunk]) -> list[str]:
    if not answer.strip():
        return ["Empty answer returned by model."]
    available = {f"[{chunk.source_id}]" for chunk in chunks}
    return citation_warnings(answer=answer, available_citations=available)


def _format_history(conversation_history: list[ConversationTurn] | None, max_history_chars: int = 3000) -> str:
    if not conversation_history:
        return ""
    allowed_roles = {"user", "assistant"}
    assembled: list[str] = []
    current_chars = 0
    for turn in conversation_history:
        role = turn.role.strip().lower()
        if role not in allowed_roles:
            continue
        content = turn.content.strip()
        if not content:
            continue
        unit = f"{role.capitalize()}: {content}\n"
        if assembled and current_chars + len(unit) > max_history_chars:
            break
        assembled.append(unit)
        current_chars += len(unit)
    return "".join(assembled).strip()


def _answer_from_context(
    *,
    query: str,
    plan: str,
    llm_model: str,
    temperature: float,
    context: str,
    api_key: str,
    conversation_history: list[ConversationTurn] | None = None,
) -> str:
    history = _format_history(conversation_history)
    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Plan to follow when answering:\n{plan}\n\n"
        f"Prior conversation (for user intent continuity; do not treat as factual source):\n"
        f"{history or 'None'}\n\n"
        f"Context:\n{context}\n\n"
        "Return a concise answer with citations."
    )
    return _invoke_agent(
        llm_model=llm_model,
        api_key=api_key,
        temperature=temperature,
        system_prompt=ANSWER_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        context=context,
        use_citation_validator=True,
    )


def _invoke_agent(
    *,
    llm_model: str,
    api_key: str,
    temperature: float,
    system_prompt: str,
    user_prompt: str,
    context: str,
    use_citation_validator: bool = False,
) -> str:
    return _AGENT_INVOKER.invoke(
        llm_model=llm_model,
        api_key=api_key,
        temperature=temperature,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        context=context,
        use_citation_validator=use_citation_validator,
    )


def _plan_from_context(
    *,
    query: str,
    llm_model: str,
    temperature: float,
    context: str,
    api_key: str,
    conversation_history: list[ConversationTurn] | None = None,
) -> str:
    history = _format_history(conversation_history)
    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Prior conversation (for continuity only):\n{history or 'None'}\n\n"
        f"Retrieved context:\n{context}\n\n"
        "Return only the plan as numbered steps."
    )
    return _invoke_agent(
        llm_model=llm_model,
        api_key=api_key,
        temperature=temperature,
        system_prompt=PLAN_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        context=context,
        use_citation_validator=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run retrieval and grounded QA over existing pgvector PDF chunks.")
    parser.add_argument("--query", required=True, help="User question to retrieve/answer.")
    parser.add_argument(
        "--collection-name",
        default=settings.rag_pgvector_collection,
        help="LangChain pgvector collection name.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=settings.rag_query_top_k,
        help="Number of chunks to retrieve.",
    )
    parser.add_argument(
        "--embedding-model",
        default=settings.rag_embedding_model,
        help="Embedding model used for query vectorization.",
    )
    parser.add_argument(
        "--llm-model",
        default=settings.openai_model,
        help="LLM model for grounded answer generation.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=settings.rag_query_temperature,
        help="LLM temperature.",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=settings.rag_max_context_chars,
        help="Character budget for packed retrieved context.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only print retrieved chunks and citations.",
    )
    return parser.parse_args()


def run_rag_query(
    *,
    query: str,
    collection_name: str | None = None,
    top_k: int | None = None,
    embedding_model: str | None = None,
    llm_model: str | None = None,
    temperature: float | None = None,
    max_context_chars: int | None = None,
    retrieval_only: bool = False,
    conversation_history: list[ConversationTurn] | None = None,
) -> str:
    result = run_rag_query_with_plan(
        query=query,
        collection_name=collection_name,
        top_k=top_k,
        embedding_model=embedding_model,
        llm_model=llm_model,
        temperature=temperature,
        max_context_chars=max_context_chars,
        retrieval_only=retrieval_only,
        conversation_history=conversation_history,
    )
    return result.answer


def run_rag_query_with_plan(
    *,
    query: str,
    collection_name: str | None = None,
    top_k: int | None = None,
    embedding_model: str | None = None,
    llm_model: str | None = None,
    temperature: float | None = None,
    max_context_chars: int | None = None,
    retrieval_only: bool = False,
    conversation_history: list[ConversationTurn] | None = None,
) -> RAGQueryResult:
    normalized_query = query.strip()
    if not normalized_query:
        raise ValueError("Query must not be empty.")

    api_key = settings.openai_api_key.strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required.")

    resolved_collection_name = collection_name or settings.rag_pgvector_collection
    resolved_top_k = settings.rag_query_top_k if top_k is None else top_k
    resolved_embedding_model = embedding_model or settings.rag_embedding_model
    resolved_llm_model = llm_model or settings.openai_model
    resolved_temperature = settings.rag_query_temperature if temperature is None else temperature
    resolved_max_context_chars = settings.rag_max_context_chars if max_context_chars is None else max_context_chars

    _logger.info(
        "Starting pgvector retrieval host=%s port=%s db=%s collection=%s top_k=%d",
        settings.pgvector_host,
        settings.pgvector_port,
        settings.pgvector_db,
        resolved_collection_name,
        resolved_top_k,
    )
    _check_pgvector_connection()
    connection = _build_connection_string()
    embeddings = OpenAIEmbeddings(model=resolved_embedding_model, api_key=api_key)
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=resolved_collection_name,
        connection=connection,
        use_jsonb=True,
    )

    chunks = _retrieve_chunks(vector_store=vector_store, query=normalized_query, top_k=resolved_top_k)
    retrieved_chunk_count = len(chunks)
    _logger.info("pgvector retrieval completed with %d chunk(s)", retrieved_chunk_count)
    _print_retrieval_debug(chunks, normalized_query)
    if retrieval_only:
        references = _build_document_references(chunks=chunks)
        return RAGQueryResult(
            plan="Retrieval-only mode: plan not generated.",
            answer=_sources_section(chunks),
            retrieved_chunk_count=retrieved_chunk_count,
            document_references=references,
            document_references_text=_format_document_references_text(references),
        )
    if not chunks:
        _logger.warning("No supporting context retrieved; cannot generate answer.")
        return RAGQueryResult(
            plan="1. Attempt retrieval.\n2. Check grounding sufficiency.\n3. Report insufficient grounded context.",
            answer="I do not have enough grounded information to answer this question.",
            retrieved_chunk_count=retrieved_chunk_count,
        )

    context = _format_context(chunks, max_context_chars=resolved_max_context_chars)
    plan = _plan_from_context(
        query=normalized_query,
        llm_model=resolved_llm_model,
        temperature=resolved_temperature,
        context=context,
        api_key=api_key,
        conversation_history=conversation_history,
    )
    answer = _answer_from_context(
        query=normalized_query,
        plan=plan,
        llm_model=resolved_llm_model,
        temperature=resolved_temperature,
        context=context,
        api_key=api_key,
        conversation_history=conversation_history,
    )

    warnings = _grounding_checks(answer, chunks)
    references = _build_document_references(chunks=chunks, answer=answer)
    references_text = _format_document_references_text(references)
    if warnings:
        _logger.info("Grounding checks:")
        for warning in warnings:
            _logger.warning("  - %s", warning)
        _logger.warning("Fail-closed grounding policy applied: returning constrained response.")
        return RAGQueryResult(
            plan=plan,
            answer=_GROUNDING_FAIL_CLOSED_RESPONSE,
            retrieved_chunk_count=retrieved_chunk_count,
            document_references=references,
            document_references_text=references_text,
        )

    _logger.info("Grounding checks: Passed basic citation checks.")
    return RAGQueryResult(
        plan=plan,
        answer=answer,
        retrieved_chunk_count=retrieved_chunk_count,
        document_references=references,
        document_references_text=references_text,
    )


def main() -> None:
    args = parse_args()
    answer = run_rag_query(
        query=args.query,
        collection_name=args.collection_name,
        top_k=args.top_k,
        embedding_model=args.embedding_model,
        llm_model=args.llm_model,
        temperature=args.temperature,
        max_context_chars=args.max_context_chars,
        retrieval_only=args.retrieval_only,
    )
    if args.retrieval_only:
        _logger.info("Sources:")
        _logger.info(answer)
        return
    if answer:
        _logger.info("Answer:")
        _logger.info(answer)


if __name__ == "__main__":
    main()
