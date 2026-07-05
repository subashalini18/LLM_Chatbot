from __future__ import annotations

import argparse
import os
import re
from dataclasses import dataclass
from urllib.parse import quote_plus

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector


DEFAULT_HOST = "192.168.1.129"
DEFAULT_PORT = 3035
DEFAULT_DB = "llm_chatbot_OS"
DEFAULT_COLLECTION = "pdf_chunks"


@dataclass
class RetrievedChunk:
    source_id: str
    score: float
    source_file: str
    page: str
    chunk_index: str
    content: str


def _build_connection_string() -> str:
    user = os.getenv("PGVECTOR_USER", "")
    password = os.getenv("PGVECTOR_PASSWORD", "")
    host = os.getenv("PGVECTOR_HOST", DEFAULT_HOST)
    port = int(os.getenv("PGVECTOR_PORT", str(DEFAULT_PORT)))
    db_name = os.getenv("PGVECTOR_DB", DEFAULT_DB)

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
    print(f"Query: {query}")
    if not chunks:
        print("No chunks retrieved.")
        return
    print(f"Retrieved {len(chunks)} chunks:")
    for chunk in chunks:
        snippet = re.sub(r"\s+", " ", chunk.content)[:220]
        print(
            f"{chunk.source_id} score={chunk.score:.6f} "
            f"{chunk.source_file} p{chunk.page} c{chunk.chunk_index} :: {snippet}"
        )
    print("\nSources:")
    print(_sources_section(chunks))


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
        default=os.getenv("RAG_PGVECTOR_COLLECTION", DEFAULT_COLLECTION),
        help="LangChain pgvector collection name.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=int(os.getenv("RAG_QUERY_TOP_K", "4")),
        help="Number of chunks to retrieve.",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small"),
        help="Embedding model used for query vectorization.",
    )
    parser.add_argument(
        "--llm-model",
        default=os.getenv("RAG_QUERY_LLM_MODEL", os.getenv("OPENAI_MODEL", "gpt-4.1-mini")),
        help="LLM model for grounded answer generation.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=float(os.getenv("RAG_QUERY_TEMPERATURE", "0")),
        help="LLM temperature.",
    )
    parser.add_argument(
        "--max-context-chars",
        type=int,
        default=int(os.getenv("RAG_MAX_CONTEXT_CHARS", "7000")),
        help="Character budget for packed retrieved context.",
    )
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only print retrieved chunks and citations.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise ValueError("OPENAI_API_KEY is required.")

    connection = _build_connection_string()
    embeddings = OpenAIEmbeddings(model=args.embedding_model, api_key=api_key)
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=args.collection_name,
        connection=connection,
        use_jsonb=True,
    )

    chunks = _retrieve_chunks(vector_store=vector_store, query=args.query, top_k=args.top_k)
    _print_retrieval_debug(chunks, args.query)
    if args.retrieval_only:
        return
    if not chunks:
        print("\nAnswer:\nI could not retrieve any supporting context.")
        return

    context = _format_context(chunks, max_context_chars=args.max_context_chars)
    answer = _answer_from_context(
        query=args.query,
        llm_model=args.llm_model,
        temperature=args.temperature,
        context=context,
        api_key=api_key,
    )

    print("\nAnswer:")
    print(answer)
    print("\nSources:")
    print(_sources_section(chunks))

    warnings = _grounding_checks(answer, chunks)
    if warnings:
        print("\nGrounding checks:")
        for warning in warnings:
            print(f"- {warning}")
    else:
        print("\nGrounding checks:\n- Passed basic citation checks.")


if __name__ == "__main__":
    main()
