from __future__ import annotations

from pathlib import Path

from genai_chatbot.chatbot.service import ChatbotService
from genai_chatbot.config import settings
from genai_chatbot.rag.rag_pipeline import RAGPipeline
import requests
import grpc
#from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
import ssl
import socket
from pprint import pprint
import certifi
import os


PROJECT_ROOT = Path(__file__).resolve().parents[2]

def _preload_rag_chunks() -> None:
    if not settings.rag_preload_on_startup:
        print("RAG chunk preload disabled (RAG_PRELOAD_ON_STARTUP is false).")
        return

    pdf_dir = Path(settings.rag_pdf_dir).expanduser()
    if not pdf_dir.is_absolute():
        pdf_dir = PROJECT_ROOT / pdf_dir

    print(f"Preparing RAG chunks from: {pdf_dir}")
    pipeline = RAGPipeline(chunk_size=settings.rag_chunk_size, chunk_overlap=settings.rag_chunk_overlap)
    docs, chunks = pipeline.prepare_chunks_from_dir(pdf_dir=pdf_dir)
    print(f"RAG preload complete. Loaded {len(docs)} pages and prepared {len(chunks)} chunks.")


def main() -> None:

    with open("PepsiCoRootCA.cer", "rb") as f:
        trusted_certs = f.read()

    credentials = grpc.ssl_channel_credentials(
        root_certificates=trusted_certs
    )

    channel = grpc.secure_channel(
        "otlp.eu-west-1a.arize.com:443",
        credentials
    )

    grpc.channel_ready_future(channel).result(timeout=10)
    print("Connected")
    import ssl


    host = "otlp.eu-west-1a.arize.com"

    with socket.create_connection((host, 443)) as sock:
        with ssl.create_default_context().wrap_socket(
            sock,
            server_hostname=host
        ) as ssock:
            cert = ssock.getpeercert()

    print("Issuer:")
    pprint(cert["issuer"])

    rag_pipeline_load = user_input = input("Do you want to load RAG chunks from the PDF directory? (yes/no): ").strip().lower()
    if rag_pipeline_load in {"yes", "y"}:
        _preload_rag_chunks()
    else:
        print("Skipping RAG chunk preload.")
    
    service = ChatbotService()
    print(f"{settings.app_name} - OS Concepts Agent ({settings.app_env})")
    print("Type your question in English. Type 'exit' to quit.")

    while True:
        user_input = input("You: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break
        result = service.respond_with_plan(user_input)
        if result.plan:
            print(f"Plan:\n{result.plan}")
        print(f"Agent: {result.answer}")


if __name__ == "__main__":
    main()
