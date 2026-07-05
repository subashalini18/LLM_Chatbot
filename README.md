# GenAI Chatbot (Python Scaffold)

This repository contains a starter Python project structure for building:
- LLM chatbot experiences
- RAG and RAG pipelines
- Prompt flows
- Chatbot APIs

## Quick Start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -e .
```

3. Copy environment template:

```bash
copy .env.example .env
```

4. Run the app:

```bash
python -m genai_chatbot.main
```

Or run the API server directly:

```bash
uvicorn genai_chatbot.api.app:app --reload --port 8000
```

## Project Layout

- `src/genai_chatbot/chatbot/` core chatbot orchestration
- `src/genai_chatbot/rag/` retrieval and pipeline logic
- `src/genai_chatbot/prompt_flows/` prompt flow orchestration
- `src/genai_chatbot/api/` API endpoints
- `tests/` test suite
