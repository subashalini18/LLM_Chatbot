from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
from typing import Iterable
from urllib.parse import quote_plus

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter


DEFAULT_HOST = "192.168.1.129"
DEFAULT_PORT = 3035
DEFAULT_DB = "llm_chatbot_OS"
DEFAULT_COLLECTION = "pdf_chunks"


def _bool_env(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


def _load_pdfs(pdf_dir: Path) -> list[Document]:
    if not pdf_dir.exists():
        raise FileNotFoundError(f"PDF directory does not exist: {pdf_dir}")

    all_docs: list[Document] = []
    pdf_paths = sorted(pdf_dir.rglob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found under: {pdf_dir}")

    for pdf_path in pdf_paths:
        file_hash = _sha256_file(pdf_path)
        pages = PyPDFLoader(str(pdf_path)).load()
        for page in pages:
            page.metadata["source"] = str(pdf_path)
            page.metadata["source_file"] = pdf_path.name
            page.metadata["source_sha256"] = file_hash
            page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
        all_docs.extend(pages)
    return all_docs


def _chunk_documents(
    documents: Iterable[Document],
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(list(documents))
    source_page_counter: dict[tuple[str, int], int] = {}

    for chunk in chunks:
        source = chunk.metadata.get("source", "unknown")
        page = int(chunk.metadata.get("page", 0))
        counter_key = (source, page)
        idx = source_page_counter.get(counter_key, 0)
        source_page_counter[counter_key] = idx + 1
        chunk.metadata["chunk_index"] = idx

        fingerprint = "|".join(
            [
                str(source),
                str(page),
                str(idx),
                str(chunk.metadata.get("source_sha256", "")),
                chunk.page_content.strip(),
            ]
        )
        chunk.metadata["chunk_id"] = hashlib.sha1(fingerprint.encode("utf-8")).hexdigest()
    return chunks


def _run_retrieval_quality_checks(
    vector_store: PGVector,
    *,
    queries: list[str],
    top_k: int,
) -> None:
    for query in queries:
        results = vector_store.similarity_search_with_score(query=query, k=top_k)
        if not results:
            raise RuntimeError(f"Retrieval quality check failed (no hits): {query}")

        print(f"\n[retrieval-check] query={query!r} top_k={top_k}")
        for idx, (doc, score) in enumerate(results, start=1):
            source = doc.metadata.get("source_file") or doc.metadata.get("source", "unknown")
            page = doc.metadata.get("page", "?")
            if source == "unknown":
                raise RuntimeError("Retrieved chunk is missing source metadata for citation.")
            snippet = " ".join(doc.page_content.split())[:140]
            print(f"  {idx}. score={score:.6f} citation={source}:p{page} snippet={snippet}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest PDF files, chunk them, embed, and store vectors in PostgreSQL pgvector.",
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path(os.getenv("RAG_PDF_DIR", "raw_data_files")),
        help="Directory containing PDF files (recursive scan).",
    )
    parser.add_argument(
        "--collection-name",
        default=os.getenv("RAG_PGVECTOR_COLLECTION", DEFAULT_COLLECTION),
        help="LangChain pgvector collection name.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=int(os.getenv("RAG_CHUNK_SIZE", "1000")),
        help="Chunk size in characters.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=int(os.getenv("RAG_CHUNK_OVERLAP", "150")),
        help="Chunk overlap in characters.",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.getenv("RAG_EMBEDDING_MODEL", "text-embedding-3-small"),
        help="OpenAI embedding model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=int(os.getenv("RAG_BATCH_SIZE", "200")),
        help="Batch size for vector insertion.",
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        default=_bool_env("RAG_RECREATE_COLLECTION", False),
        help="Drop and recreate collection before loading documents.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Load and chunk documents only (skip embedding + DB write).",
    )
    parser.add_argument(
        "--smoke-query",
        action="append",
        default=[],
        help="Query used for retrieval quality checks (can be passed multiple times).",
    )
    parser.add_argument(
        "--smoke-top-k",
        type=int,
        default=int(os.getenv("RAG_SMOKE_TOP_K", "3")),
        help="Top-k for retrieval quality checks.",
    )
    return parser.parse_args()


def main() -> None:
    load_dotenv()
    args = parse_args()

    docs = _load_pdfs(args.pdf_dir)
    chunks = _chunk_documents(
        docs,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )
    print(f"Loaded {len(docs)} pages from {args.pdf_dir}.")
    print(f"Prepared {len(chunks)} chunks.")

    if args.dry_run:
        print("Dry-run complete. Skipped embeddings and pgvector write.")
        return

    openai_api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not openai_api_key:
        raise ValueError("OPENAI_API_KEY is required for embeddings.")

    connection = _build_connection_string()
    embeddings = OpenAIEmbeddings(model=args.embedding_model, api_key=openai_api_key)
    vector_store = PGVector(
        embeddings=embeddings,
        collection_name=args.collection_name,
        connection=connection,
        pre_delete_collection=args.recreate_collection,
        use_jsonb=True,
    )

    print(
        f"Ingesting {len(chunks)} chunks into collection '{args.collection_name}' "
        f"(recreate={args.recreate_collection})..."
    )
    for start in range(0, len(chunks), args.batch_size):
        batch = chunks[start : start + args.batch_size]
        ids = [doc.metadata["chunk_id"] for doc in batch]
        vector_store.add_documents(documents=batch, ids=ids)
        print(f"  inserted/upserted {start + len(batch)} / {len(chunks)}")

    queries = args.smoke_query or [
        "What is an operating system?",
        "Explain process scheduling.",
    ]
    _run_retrieval_quality_checks(
        vector_store=vector_store,
        queries=queries,
        top_k=args.smoke_top_k,
    )
    print("Pipeline run complete.")


if __name__ == "__main__":
    main()
