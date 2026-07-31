from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from genai_chatbot.config import settings
from genai_chatbot.api.jwt_service import (
    InvalidJWTError,
    JWTConfigurationError,
    decode_jwt_user_id,
)

_bearer_scheme = HTTPBearer(auto_error=False)


@dataclass(frozen=True)
class AuthenticatedUser:
    user_id: str


def _parse_token_map(raw_value: str) -> dict[str, str]:
    token_map: dict[str, str] = {}
    for pair in raw_value.split(","):
        normalized = pair.strip()
        if not normalized:
            continue
        token, separator, user_id = normalized.partition(":")
        if not separator:
            raise ValueError("API_AUTH_TOKENS entries must use token:user_id format.")
        resolved_token = token.strip()
        resolved_user_id = user_id.strip()
        if not resolved_token or not resolved_user_id:
            raise ValueError("API_AUTH_TOKENS entries must include both token and user_id.")
        token_map[resolved_token] = resolved_user_id
    return token_map


def get_authenticated_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer_scheme),
) -> AuthenticatedUser:
    if not settings.api_auth_required:
        return AuthenticatedUser(user_id="anonymous")

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing or invalid authentication scheme.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    try:
        token_map = _parse_token_map(settings.api_auth_tokens)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(exc),
        ) from exc

    if not token_map and not settings.jwt_auth_enabled:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Authentication is enabled, but no API tokens or JWT authentication are configured.",
        )

    token = credentials.credentials
    user_id = token_map.get(token)
    if not user_id:
        if settings.jwt_auth_enabled:
            try:
                jwt_user_id = decode_jwt_user_id(token)
                return AuthenticatedUser(user_id=jwt_user_id)
            except JWTConfigurationError as exc:
                raise HTTPException(
                    status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    detail=str(exc),
                ) from exc
            except InvalidJWTError:
                pass
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return AuthenticatedUser(user_id=user_id)
