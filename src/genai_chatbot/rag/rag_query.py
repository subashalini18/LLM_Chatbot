from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from urllib.parse import quote_plus

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector

from ..config import settings
from ..utils.logging import get_logger

_logger = get_logger(__name__)


@dataclass
class RetrievedChunk:
    source_id: str
    score: float
    source_file: str
    page: str
    chunk_index: str
    content: str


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

    encoded_password = quote_plus(password)
    return f"postgresql+psycopg://{user}:{encoded_password}@{host}:{port}/{db_name}"


def _citation_fields(doc: Document) -> tuple[str, str, str]:
    source_file = str(doc.metadata.get("source_file") or doc.metadata.get("source") or "unknown")
    page = str(doc.metadata.get("page", "?"))
    chunk_index = str(doc.metadata.get("chunk_index", "?"))
    return source_file, page, chunk_index


def _retrieve_chunks(vector_store: PGVector, query: str, top_k: int) -> list[RetrievedChunk]:
    print(f"+++++++++query value {query}")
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
    warnings: list[str] = []
    cited = set(re.findall(r"\[S\d+\]", answer))
    available = {f"[{chunk.source_id}]" for chunk in chunks}
    if available and not cited:
        warnings.append("No in-text citations detected in answer.")
    unknown_citations = cited - available
    if unknown_citations:
        warnings.append(f"Answer referenced unknown citations: {', '.join(sorted(unknown_citations))}")
    return warnings


def _answer_from_context(
    *,
    query: str,
    llm_model: str,
    temperature: float,
    context: str,
    api_key: str,
) -> str:
    llm = ChatOpenAI(model=llm_model, api_key=api_key, temperature=temperature)
    system_prompt = (
        "You are a retrieval QA assistant. Answer strictly from the provided context. "
        "If context is insufficient, say you do not have enough grounded information. "
        "Cite claims with source IDs in square brackets (e.g., [S1], [S2])."
    )
    user_prompt = (
        f"Question:\n{query}\n\n"
        f"Context:\n{context}\n\n"
        "Return a concise answer with citations."
    )
    response = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=user_prompt)])
    return str(response.content).strip()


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
) -> str:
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

    connection = _build_connection_string()
    embeddings = OpenAIEmbeddings(model=resolved_embedding_model, api_key=api_key)
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=resolved_collection_name,
        connection=connection,
        use_jsonb=True,
    )

    chunks = _retrieve_chunks(vector_store=vector_store, query=normalized_query, top_k=resolved_top_k)
    _print_retrieval_debug(chunks, normalized_query)
    if retrieval_only:
        return _sources_section(chunks)
    if not chunks:
        _logger.warning("No supporting context retrieved; cannot generate answer.")
        return "I do not have enough grounded information to answer this question."

    context = _format_context(chunks, max_context_chars=resolved_max_context_chars)
    answer = _answer_from_context(
        query=normalized_query,
        llm_model=resolved_llm_model,
        temperature=resolved_temperature,
        context=context,
        api_key=api_key,
    )

    warnings = _grounding_checks(answer, chunks)
    if warnings:
        _logger.info("Grounding checks:")
        for warning in warnings:
            _logger.warning("  - %s", warning)
    else:
        _logger.info("Grounding checks: Passed basic citation checks.")
    return answer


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
