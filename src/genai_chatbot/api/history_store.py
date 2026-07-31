from __future__ import annotations

import hashlib
import json
from pathlib import Path
from threading import Lock

from genai_chatbot.config import settings
from genai_chatbot.rag.rag_query import ConversationTurn


class UserHistoryStore:
    def __init__(self) -> None:
        self._lock = Lock()

    def _base_dir(self) -> Path:
        path = Path(settings.chat_history_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _history_file_for_user(self, user_id: str) -> Path:
        digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()
        return self._base_dir() / f"{digest}.json"

    def load(self, user_id: str) -> list[ConversationTurn]:
        path = self._history_file_for_user(user_id)
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"History payload for user '{user_id}' is not valid JSON.") from exc
        if not isinstance(payload, list):
            raise ValueError(f"History payload for user '{user_id}' must be a list.")

        turns: list[ConversationTurn] = []
        for entry in payload:
            if not isinstance(entry, dict):
                raise ValueError(f"History entry for user '{user_id}' must be an object.")
            role = str(entry.get("role", "")).strip()
            content = str(entry.get("content", "")).strip()
            if role not in {"user", "assistant", "system"}:
                continue
            if not content:
                continue
            turns.append(ConversationTurn(role=role, content=content))
        return turns

    def save(self, user_id: str, turns: list[ConversationTurn]) -> None:
        path = self._history_file_for_user(user_id)
        serializable = [{"role": turn.role, "content": turn.content} for turn in turns]
        temp_path = path.with_suffix(".tmp")
        with self._lock:
            temp_path.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
            temp_path.replace(path)

    def clear_all(self) -> None:
        base_dir = self._base_dir()
        for path in base_dir.glob("*.json"):
            path.unlink()
