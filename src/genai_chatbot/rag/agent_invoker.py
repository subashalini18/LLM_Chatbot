from __future__ import annotations

import re
from typing import Any

from langchain.agents import create_agent
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI

from .prompt_config import AGENT_CITATION_VALIDATION_SYSTEM_PROMPT, AGENT_GROUNDING_SYSTEM_PROMPT


def citation_warnings(*, answer: str, available_citations: set[str]) -> list[str]:
    warnings: list[str] = []
    cited = set(re.findall(r"\[S\d+\]", answer))
    if available_citations and not cited:
        warnings.append("No in-text citations detected in answer.")
    unknown_citations = cited - available_citations
    if unknown_citations:
        warnings.append(f"Answer referenced unknown citations: {', '.join(sorted(unknown_citations))}")
    return warnings


class RAGAgentInvoker:
    def invoke(
        self,
        *,
        llm_model: str,
        api_key: str,
        temperature: float,
        system_prompt: str,
        user_prompt: str,
        context: str,
        use_citation_validator: bool = False,
    ) -> str:
        llm = ChatOpenAI(model=llm_model, api_key=api_key, temperature=temperature)

        def retrieved_context(_: str = "") -> str:
            """Return retrieved source context containing citation IDs like [S1]."""
            return context

        def source_catalog(_: str = "") -> str:
            """Return the available citation IDs from retrieved context."""
            source_ids = sorted(set(re.findall(r"\[S\d+\]", context)))
            return ", ".join(source_ids) if source_ids else "none"

        def citation_validator(answer_text: str) -> str:
            """Validate whether an answer includes only known citation IDs."""
            available_citations = set(re.findall(r"\[S\d+\]", context))
            warnings = citation_warnings(answer=answer_text, available_citations=available_citations)
            if not warnings:
                return "VALID"
            return "INVALID: " + " | ".join(warnings)

        tools = [retrieved_context, source_catalog]
        prompt_suffix = AGENT_GROUNDING_SYSTEM_PROMPT
        if use_citation_validator:
            tools.append(citation_validator)
            prompt_suffix = f"{prompt_suffix}\n{AGENT_CITATION_VALIDATION_SYSTEM_PROMPT}"

        agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=(f"{system_prompt}\n{prompt_suffix}"),
            debug=False,
        )
        response = agent.invoke({"messages": [{"role": "user", "content": user_prompt}]})
        output = self._extract_latest_ai_text(response)
        if not output:
            raise ValueError("Agent returned an empty response.")
        return output

    def _extract_latest_ai_text(self, response: dict[str, Any]) -> str:
        messages = response.get("messages", [])
        for message in reversed(messages):
            if not isinstance(message, AIMessage):
                continue
            content = message.content
            if isinstance(content, str):
                text = content.strip()
                if text:
                    return text
                continue
            if isinstance(content, list):
                parts: list[str] = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text = str(part.get("text", "")).strip()
                        if text:
                            parts.append(text)
                combined = "\n".join(parts).strip()
                if combined:
                    return combined
        return ""
