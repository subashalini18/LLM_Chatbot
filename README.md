# GenAI Chatbot - OS Concepts Agent (LangChain)

Minimal Python LangChain chatbot/agent that accepts English input and answers **only**
computer operating system concept questions.

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

## Environment

```powershell
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY` in `.env` (or as an environment variable).  
Do not hardcode secrets in source files.

## Run CLI Agent

```powershell
python -m genai_chatbot.main
```

Type questions in English. Use `exit` to quit.

## Optional API Run

```powershell
uvicorn genai_chatbot.api.app:app --reload --port 8000
```

## PDF RAG Ingestion (LangChain + pgvector)

Set environment variables (example for your target pgvector instance):

```powershell
$env:OPENAI_API_KEY="your-openai-key"
$env:PGVECTOR_USER="your_db_user"
$env:PGVECTOR_PASSWORD="your_db_password"
$env:PGVECTOR_HOST="192.168.1.129"
$env:PGVECTOR_PORT="3035"
$env:PGVECTOR_DB="llm_chatbot_OS"
$env:RAG_PGVECTOR_COLLECTION="os_pdf_chunks"
```

Dry run (load + chunk only):

```powershell
python -m genai_chatbot.rag_pipeline --pdf-dir raw_data_files --dry-run
```

Full ingest + retrieval quality checks:

```powershell
python -m genai_chatbot.rag_pipeline --pdf-dir raw_data_files --smoke-query "What is process scheduling?"
```

## PDF RAG Query (LangChain + pgvector)

Run retrieval + grounded answer with citations:

```powershell
python -m genai_chatbot.rag_query --query "What is process scheduling?" --collection-name os_pdf_chunks --top-k 4
```

Retrieval-only debug mode (prints top chunks and sources, no answer generation):

```powershell
python -m genai_chatbot.rag_query --query "What is process scheduling?" --collection-name os_pdf_chunks --top-k 4 --retrieval-only
```

Or via installed console script:

```powershell
rag-pdf-query --query "What is process scheduling?" --collection-name os_pdf_chunks --top-k 4
```
