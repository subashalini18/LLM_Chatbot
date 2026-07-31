from langchain_core.documents import Document

from genai_chatbot.rag import rag_query as rag_query_module
from genai_chatbot.rag.rag_query import ConversationTurn


def test_format_history_keeps_user_and_assistant_only() -> None:
    history = [
        ConversationTurn(role="user", content="What is process scheduling?"),
        ConversationTurn(role="assistant", content="It is OS task selection."),
        ConversationTurn(role="system", content="ignore me"),
        ConversationTurn(role="assistant", content=""),
    ]

    formatted = rag_query_module._format_history(history)

    assert "User: What is process scheduling?" in formatted
    assert "Assistant: It is OS task selection." in formatted
    assert "ignore me" not in formatted


def test_answer_from_context_includes_formatted_history(monkeypatch) -> None:
    captured = {}

    def fake_invoke_agent(**kwargs):  # noqa: ANN003, ANN202
        captured.update(kwargs)
        return "final-answer"

    monkeypatch.setattr(rag_query_module, "_invoke_agent", fake_invoke_agent)

    answer = rag_query_module._answer_from_context(
        query="What is a thread?",
        plan="1. Read context\n2. Answer with citations",
        llm_model="gpt-test",
        temperature=0.0,
        context="[S1] source=os.pdf page=1 chunk=0\nThread info",
        api_key="key",
        conversation_history=[
            ConversationTurn(role="user", content="Earlier question"),
            ConversationTurn(role="assistant", content="Earlier answer"),
        ],
    )

    assert answer == "final-answer"
    prompt = captured["user_prompt"]
    assert "Prior conversation" in prompt
    assert "Plan to follow when answering" in prompt
    assert "User: Earlier question" in prompt
    assert "Assistant: Earlier answer" in prompt
    assert captured["use_citation_validator"] is True


def test_plan_from_context_uses_agent_without_citation_validator(monkeypatch) -> None:
    captured = {}

    def fake_invoke_agent(**kwargs):  # noqa: ANN003, ANN202
        captured.update(kwargs)
        return "1. Retrieve\n2. Answer"

    monkeypatch.setattr(rag_query_module, "_invoke_agent", fake_invoke_agent)

    plan = rag_query_module._plan_from_context(
        query="What is process scheduling?",
        llm_model="gpt-test",
        temperature=0.0,
        context="[S1] source=os.pdf page=1 chunk=0\nScheduling info",
        api_key="key",
        conversation_history=[ConversationTurn(role="user", content="Earlier question")],
    )

    assert plan.startswith("1. Retrieve")
    assert captured["use_citation_validator"] is False


def test_run_rag_query_forwards_history_and_keeps_backward_compat(monkeypatch) -> None:
    captured = {"history": "unset", "plan_history": "unset"}

    class FakeOpenAIEmbeddings:
        def __init__(self, *, model: str, api_key: str) -> None:  # noqa: ARG002
            return

    class FakePGVector:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            return

        def similarity_search_with_score(self, query: str, k: int):  # noqa: ANN001, ANN201
            return [
                (
                    Document(
                        page_content="Context text",
                        metadata={"source_file": "os.pdf", "page": 1, "chunk_index": 0},
                    ),
                    0.1,
                )
            ]

    def fake_answer_from_context(  # noqa: ANN001, ANN202
        *,
        query: str,
        plan: str,
        llm_model: str,
        temperature: float,
        context: str,
        api_key: str,
        conversation_history=None,
    ):
        captured["history"] = conversation_history
        captured["plan"] = plan
        return f"answer-for:{query}:{llm_model}:{temperature}:{bool(context)}:{bool(api_key)} [S1]"

    def fake_plan_from_context(  # noqa: ANN001, ANN202
        *,
        query: str,
        llm_model: str,
        temperature: float,
        context: str,
        api_key: str,
        conversation_history=None,
    ):
        captured["plan_history"] = conversation_history
        return f"plan-for:{query}:{llm_model}:{temperature}:{bool(context)}:{bool(api_key)}"

    monkeypatch.setattr(rag_query_module.settings, "openai_api_key", "test-key")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_user", "postgres")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_password", "secret")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_host", "localhost")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_port", 5432)
    monkeypatch.setattr(rag_query_module.settings, "pgvector_db", "llm_chatbot_OS")
    monkeypatch.setattr(rag_query_module, "OpenAIEmbeddings", FakeOpenAIEmbeddings)
    monkeypatch.setattr(rag_query_module, "PGVector", FakePGVector)
    monkeypatch.setattr(rag_query_module, "_check_pgvector_connection", lambda: None)
    monkeypatch.setattr(rag_query_module, "_answer_from_context", fake_answer_from_context)
    monkeypatch.setattr(rag_query_module, "_plan_from_context", fake_plan_from_context)

    response_no_history = rag_query_module.run_rag_query(query="What is paging?")
    assert response_no_history.startswith("answer-for:What is paging?")
    assert captured["history"] is None

    history = [ConversationTurn(role="user", content="Earlier context")]
    response_with_history = rag_query_module.run_rag_query(query="What is paging?", conversation_history=history)
    assert response_with_history.startswith("answer-for:What is paging?")
    assert captured["history"] == history
    assert captured["plan_history"] == history
    assert captured["plan"].startswith("plan-for:What is paging?")


def test_run_rag_query_with_plan_returns_plan_and_answer(monkeypatch) -> None:
    class FakeOpenAIEmbeddings:
        def __init__(self, *, model: str, api_key: str) -> None:  # noqa: ARG002
            return

    class FakePGVector:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            return

        def similarity_search_with_score(self, query: str, k: int):  # noqa: ANN001, ANN201
            return [
                (
                    Document(
                        page_content="Context text",
                        metadata={"source_file": "os.pdf", "page": 1, "chunk_index": 0},
                    ),
                    0.1,
                )
            ]

    monkeypatch.setattr(rag_query_module.settings, "openai_api_key", "test-key")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_user", "postgres")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_password", "secret")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_host", "localhost")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_port", 5432)
    monkeypatch.setattr(rag_query_module.settings, "pgvector_db", "llm_chatbot_OS")
    monkeypatch.setattr(rag_query_module, "OpenAIEmbeddings", FakeOpenAIEmbeddings)
    monkeypatch.setattr(rag_query_module, "PGVector", FakePGVector)
    monkeypatch.setattr(rag_query_module, "_check_pgvector_connection", lambda: None)
    monkeypatch.setattr(rag_query_module, "_plan_from_context", lambda **_: "1. plan")
    monkeypatch.setattr(rag_query_module, "_answer_from_context", lambda **_: "answer [S1]")

    result = rag_query_module.run_rag_query_with_plan(query="What is paging?")

    assert result.plan == "1. plan"
    assert result.answer == "answer [S1]"
    assert result.retrieved_chunk_count == 1
    assert [reference.to_text() for reference in result.document_references] == [
        "[S1] os.pdf (page 1, chunk 0)"
    ]
    assert result.document_references_text == "Document references:\n- [S1] os.pdf (page 1, chunk 0)"


def test_build_connection_string_requires_host(monkeypatch) -> None:
    monkeypatch.setattr(rag_query_module.settings, "pgvector_user", "postgres")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_password", "secret")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_host", "")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_db", "llm_chatbot_OS")

    try:
        rag_query_module._build_connection_string()
        assert False, "Expected ValueError for missing PGVECTOR_HOST"
    except ValueError as exc:
        assert str(exc) == "PGVECTOR_HOST is required."


def test_build_connection_string_requires_db(monkeypatch) -> None:
    monkeypatch.setattr(rag_query_module.settings, "pgvector_user", "postgres")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_password", "secret")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_host", "localhost")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_db", "")

    try:
        rag_query_module._build_connection_string()
        assert False, "Expected ValueError for missing PGVECTOR_DB"
    except ValueError as exc:
        assert str(exc) == "PGVECTOR_DB is required."


def test_run_rag_query_with_plan_fails_closed_when_grounding_checks_fail(monkeypatch) -> None:
    class FakeOpenAIEmbeddings:
        def __init__(self, *, model: str, api_key: str) -> None:  # noqa: ARG002
            return

    class FakePGVector:
        def __init__(self, **kwargs) -> None:  # noqa: ANN003
            return

        def similarity_search_with_score(self, query: str, k: int):  # noqa: ANN001, ANN201
            return [
                (
                    Document(
                        page_content="Context text",
                        metadata={"source_file": "os.pdf", "page": 1, "chunk_index": 0},
                    ),
                    0.1,
                )
            ]

    monkeypatch.setattr(rag_query_module.settings, "openai_api_key", "test-key")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_user", "postgres")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_password", "secret")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_host", "localhost")
    monkeypatch.setattr(rag_query_module.settings, "pgvector_port", 5432)
    monkeypatch.setattr(rag_query_module.settings, "pgvector_db", "llm_chatbot_OS")
    monkeypatch.setattr(rag_query_module, "OpenAIEmbeddings", FakeOpenAIEmbeddings)
    monkeypatch.setattr(rag_query_module, "PGVector", FakePGVector)
    monkeypatch.setattr(rag_query_module, "_check_pgvector_connection", lambda: None)
    monkeypatch.setattr(rag_query_module, "_plan_from_context", lambda **_: "1. plan")
    monkeypatch.setattr(rag_query_module, "_answer_from_context", lambda **_: "Ungrounded answer with no citations")

    result = rag_query_module.run_rag_query_with_plan(query="What is paging?")

    assert result.plan == "1. plan"
    assert result.answer == rag_query_module._GROUNDING_FAIL_CLOSED_RESPONSE
    assert result.retrieved_chunk_count == 1
    assert result.document_references_text == "Document references:\n- [S1] os.pdf (page 1, chunk 0)"
