from __future__ import annotations

import argparse
import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import quote_plus

from ..config import settings
from ..utils.logging import get_logger
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter
import psycopg


DEFAULT_HOST = "192.168.1.129"
DEFAULT_PORT = 3035
DEFAULT_DB = "llm_chatbot_OS"
DEFAULT_COLLECTION = "pdf_chunks"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class PipelineRunResult:
    pages_loaded: int
    chunks_prepared: int
    ingested_chunks: int
    dry_run: bool


class RAGPipeline:
    """Pipeline for PDF ingestion, chunking, and pgvector indexing."""

    def __init__(
        self,
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 150,
        embedding_model: str = "text-embedding-3-small",
        batch_size: int = 200,
        use_ocr: bool = False,
    ) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.embedding_model = embedding_model
        self.batch_size = batch_size
        self.use_ocr = use_ocr
        self._logger = get_logger(f"{__name__}.{self.__class__.__name__}")

    def build_connection_string(self) -> str:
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

    def load_documents_from_dir(self, pdf_dir: Path) -> list[Document]:
        if not pdf_dir.exists():
            raise FileNotFoundError(f"PDF directory does not exist: {pdf_dir}")
        pdf_paths = sorted(pdf_dir.rglob("*.pdf"))
        if not pdf_paths:
            raise FileNotFoundError(f"No PDF files found under: {pdf_dir}")
        return self.load_documents_from_paths(pdf_paths)

    def load_documents_from_paths(self, pdf_paths: Iterable[Path]) -> list[Document]:
        all_docs: list[Document] = []
        normalized_paths = [Path(path) for path in pdf_paths]
        if not normalized_paths:
            raise FileNotFoundError("No PDF files were provided.")

        for pdf_path in normalized_paths:
            if pdf_path.suffix.lower() != ".pdf":
                raise ValueError(f"Only PDF files are supported: {pdf_path}")
            if not pdf_path.exists():
                raise FileNotFoundError(f"PDF file does not exist: {pdf_path}")

            file_hash = _sha256_file(pdf_path)
            pages = self._load_pdf_pages(pdf_path)
            for page in pages:
                page.metadata["source"] = str(pdf_path)
                page.metadata["source_file"] = pdf_path.name
                page.metadata["source_sha256"] = file_hash
                page.metadata["page"] = int(page.metadata.get("page", 0)) + 1
            all_docs.extend(pages)

        non_empty = sum(1 for d in all_docs if d.page_content.strip())
        if non_empty == 0:
            raise ValueError(
                f"All {len(all_docs)} loaded page(s) contain no extractable text. "
                "The PDF(s) appear to be image-based (scanned). "
                "Install Tesseract OCR (https://github.com/tesseract-ocr/tesseract) "
                "and re-run with use_ocr=True to enable OCR-based text extraction."
            )
        if non_empty < len(all_docs):
            empty_count = len(all_docs) - non_empty
            self._logger.warning(
                "[load] %d of %d page(s) yielded no text (possible image-only pages — consider use_ocr=True).",
                empty_count,
                len(all_docs),
            )
        return all_docs

    def _load_pdf_pages(self, pdf_path: Path) -> list[Document]:
        """Load pages from a single PDF, falling back to PyMuPDF and then OCR."""
        # Primary loader: PyPDFLoader
        pages = PyPDFLoader(str(pdf_path)).load()
        has_text = any(p.page_content.strip() for p in pages)
        if has_text:
            return pages

        # First fallback: PyMuPDFLoader (handles more PDF variants)
        try:
            pages = PyMuPDFLoader(str(pdf_path)).load()
            has_text = any(p.page_content.strip() for p in pages)
            if has_text:
                self._logger.info(
                    "[load] PyPDFLoader yielded no text for %s; used PyMuPDFLoader successfully.",
                    pdf_path.name,
                )
                return pages
        except Exception as exc:
            self._logger.warning("[load] PyMuPDFLoader failed for %s: %s", pdf_path.name, exc)

        # Second fallback: OCR via pymupdf (requires Tesseract on PATH)
        if self.use_ocr:
            try:
                import pymupdf  # noqa: PLC0415

                doc = pymupdf.open(str(pdf_path))
                ocr_pages: list[Document] = []
                for page_num, page in enumerate(doc):
                    tp = page.get_textpage_ocr(full=True, language="eng")
                    text = page.get_text(textpage=tp).strip()
                    ocr_pages.append(Document(page_content=text, metadata={"page": page_num}))
                doc.close()
                self._logger.info("[load] OCR extracted text from %s (%d pages).", pdf_path.name, len(ocr_pages))
                return ocr_pages
            except Exception as exc:
                raise RuntimeError(
                    f"OCR failed for {pdf_path.name}. "
                    "Ensure Tesseract is installed and on PATH: "
                    "https://github.com/tesseract-ocr/tesseract"
                ) from exc

        return pages

    def chunk_documents(self, documents: Iterable[Document]) -> list[Document]:
        doc_list = list(documents)  # materialise once so the iterable is not consumed twice
        self._logger.info("Chunking %d document(s)...", len(doc_list))
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n", "\n", " ", ""],
        )
        chunks = splitter.split_documents(doc_list)
        source_page_counter: dict[tuple[str, int], int] = {}

        for chunk in chunks:
            source = chunk.metadata.get("source", "unknown")
            page = int(chunk.metadata.get("page", 0))
            counter_key = (str(source), page)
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

    def prepare_chunks_from_dir(self, pdf_dir: Path) -> tuple[list[Document], list[Document]]:
        docs = self.load_documents_from_dir(pdf_dir)
        chunks = self.chunk_documents(docs)
        self._logger.debug("prepare_chunks_from_dir: %d chunks prepared.", len(chunks))
        return docs, chunks

    def prepare_chunks_from_paths(self, pdf_paths: Iterable[Path]) -> tuple[list[Document], list[Document]]:
        docs = self.load_documents_from_paths(pdf_paths)
        chunks = self.chunk_documents(docs)
        return docs, chunks

    def create_vector_store(self, collection_name: str, recreate_collection: bool) -> PGVector:
        openai_api_key = settings.openai_api_key.strip()
        if not openai_api_key:
            raise ValueError("OPENAI_API_KEY is required for embeddings.")

        connection = self.build_connection_string()
        self.check_database_connection(verbose=True)
        print(f"The following connection string will be used to connect to PostgreSQL pgvector: {connection}")
        embeddings = OpenAIEmbeddings(model=self.embedding_model, api_key=openai_api_key)
        return PGVector(
            embeddings=embeddings,
            collection_name=collection_name,
            connection=connection,
            pre_delete_collection=recreate_collection,
            use_jsonb=True,
        )

    def check_database_connection(self, *, verbose: bool = True) -> None:
        user = settings.pgvector_user
        password = settings.pgvector_password
        host = settings.pgvector_host
        port = settings.pgvector_port
        db_name = settings.pgvector_db
        self.build_connection_string()

        if verbose:
            print("[db-check] Starting PostgreSQL connectivity check...")
            print(f"[db-check] target={host}:{port} db={db_name} user={user}")
            print("[db-check] opening connection")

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
                    cursor.execute(
                        "SELECT current_database(), current_user, current_setting('server_version')"
                    )
                    current_db, current_user, server_version = cursor.fetchone()
                    cursor.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'")
                    has_vector_extension = cursor.fetchone() is not None
        except psycopg.Error as exc:
            if verbose:
                print(f"[db-check] connection failed: {exc}")
            raise RuntimeError(
                f"Failed to connect to PostgreSQL at {host}:{port}/{db_name} as user '{user}'."
            ) from exc

        if verbose:
            print("[db-check] connection established successfully")
            print(
                f"[db-check] current_database={current_db} current_user={current_user} server_version={server_version}"
            )
            print(f"[db-check] vector_extension_installed={has_vector_extension}")

    def ingest_chunks(self, chunks: list[Document], vector_store: PGVector) -> int:
        for start in range(0, len(chunks), self.batch_size):
            batch = chunks[start : start + self.batch_size]
            ids = [doc.metadata["chunk_id"] for doc in batch]
            vector_store.add_documents(documents=batch, ids=ids)
            print(f"  inserted/upserted {start + len(batch)} / {len(chunks)}")
        return len(chunks)

    def run_retrieval_quality_checks(
        self,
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

    def run(
        self,
        *,
        pdf_dir: Path,
        collection_name: str,
        recreate_collection: bool,
        dry_run: bool,
        smoke_queries: list[str],
        smoke_top_k: int,
    ) -> PipelineRunResult:
        print("**** STARTING RAG PIPELINE RUN ****")
        docs, chunks = self.prepare_chunks_from_dir(pdf_dir)
        print(f"Prepared {len(chunks)} chunks from {len(docs)} pages in {pdf_dir}.")
        print(f"Loaded {len(docs)} pages from {pdf_dir}.")
        print(f"Prepared {len(chunks)} chunks.")

        if dry_run:
            print("Dry-run complete. Skipped embeddings and pgvector write.")
            return PipelineRunResult(
                pages_loaded=len(docs),
                chunks_prepared=len(chunks),
                ingested_chunks=0,
                dry_run=True,
            )

        vector_store = self.create_vector_store(
            collection_name=collection_name,
            recreate_collection=recreate_collection,
        )
        print(
            f"Ingesting {len(chunks)} chunks into collection '{collection_name}' "
            f"(recreate={recreate_collection})..."
        )
        ingested = self.ingest_chunks(chunks=chunks, vector_store=vector_store)
        queries = smoke_queries or [
            "What is an operating system?",
            "Explain process scheduling.",
        ]
        self.run_retrieval_quality_checks(
            vector_store=vector_store,
            queries=queries,
            top_k=smoke_top_k,
        )
        print("Pipeline run complete.")
        return PipelineRunResult(
            pages_loaded=len(docs),
            chunks_prepared=len(chunks),
            ingested_chunks=ingested,
            dry_run=False,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest PDF files, chunk them, embed, and store vectors in PostgreSQL pgvector.",
    )
    parser.add_argument(
        "--pdf-dir",
        type=Path,
        default=Path(settings.rag_pdf_dir),
        help="Directory containing PDF files (recursive scan).",
    )
    parser.add_argument(
        "--collection-name",
        default=settings.rag_pgvector_collection,
        help="LangChain pgvector collection name.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=settings.rag_chunk_size,
        help="Chunk size in characters.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=settings.rag_chunk_overlap,
        help="Chunk overlap in characters.",
    )
    parser.add_argument(
        "--embedding-model",
        default=settings.rag_embedding_model,
        help="OpenAI embedding model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=settings.rag_batch_size,
        help="Batch size for vector insertion.",
    )
    parser.add_argument(
        "--recreate-collection",
        action="store_true",
        default=settings.rag_recreate_collection,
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
        default=settings.rag_smoke_top_k,
        help="Top-k for retrieval quality checks.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = RAGPipeline(
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        embedding_model=args.embedding_model,
        batch_size=args.batch_size,
    )
    pipeline.run(
        pdf_dir=args.pdf_dir,
        collection_name=settings.rag_pgvector_collection,
        recreate_collection=args.recreate_collection,
        dry_run=args.dry_run,
        smoke_queries=args.smoke_query,
        smoke_top_k=args.smoke_top_k,
    )

if __name__ == "__main__":
    main()
