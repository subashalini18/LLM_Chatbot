from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from threading import Lock

from genai_chatbot.config import settings


@dataclass(frozen=True)
class RegisteredUser:
    user_id: str
    email: str | None
    display_name: str | None
    created_at: str


class RegisteredUserStore:
    def __init__(self) -> None:
        self._lock = Lock()

    def _path(self) -> Path:
        path = Path(settings.registered_users_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _load_users_unlocked(self) -> list[RegisteredUser]:
        path = self._path()
        if not path.exists():
            return []
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError("Registered users payload is not valid JSON.") from exc
        if not isinstance(payload, list):
            raise ValueError("Registered users payload must be a list.")
        users: list[RegisteredUser] = []
        for entry in payload:
            if not isinstance(entry, dict):
                raise ValueError("Registered users entries must be objects.")
            user_id = str(entry.get("user_id", "")).strip()
            if not user_id:
                raise ValueError("Registered user entry is missing user_id.")
            email = entry.get("email")
            display_name = entry.get("display_name")
            created_at = str(entry.get("created_at", "")).strip()
            if not created_at:
                raise ValueError(f"Registered user '{user_id}' is missing created_at.")
            users.append(
                RegisteredUser(
                    user_id=user_id,
                    email=str(email).strip() if isinstance(email, str) and email.strip() else None,
                    display_name=str(display_name).strip()
                    if isinstance(display_name, str) and display_name.strip()
                    else None,
                    created_at=created_at,
                )
            )
        return users

    def register(self, user: RegisteredUser) -> RegisteredUser:
        with self._lock:
            users = self._load_users_unlocked()
            if any(existing.user_id == user.user_id for existing in users):
                raise ValueError(f"User '{user.user_id}' is already registered.")
            users.append(user)
            payload = [asdict(item) for item in users]
            path = self._path()
            temp_path = path.with_suffix(".tmp")
            temp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            temp_path.replace(path)
            return user
