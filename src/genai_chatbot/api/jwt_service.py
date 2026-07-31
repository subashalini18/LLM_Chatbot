from __future__ import annotations

from datetime import datetime, timedelta, timezone

import jwt
from jwt import InvalidTokenError

from genai_chatbot.config import settings


class JWTConfigurationError(ValueError):
    """Raised when JWT settings are invalid."""


class InvalidJWTError(ValueError):
    """Raised when a JWT token cannot be verified."""


_SUPPORTED_JWT_ALGORITHMS = {"HS256"}


def validate_jwt_configuration() -> None:
    if not settings.jwt_auth_enabled:
        return
    if settings.jwt_algorithm not in _SUPPORTED_JWT_ALGORITHMS:
        raise JWTConfigurationError(
            f"Unsupported JWT algorithm '{settings.jwt_algorithm}'. Supported: {_SUPPORTED_JWT_ALGORITHMS}."
        )
    if not settings.jwt_secret.strip():
        raise JWTConfigurationError("JWT_SECRET must be configured when JWT_AUTH_ENABLED=true.")
    if settings.jwt_expiry_minutes <= 0:
        raise JWTConfigurationError("JWT_EXPIRY_MINUTES must be a positive integer.")
    if not settings.jwt_issuer.strip():
        raise JWTConfigurationError("JWT_ISSUER must be configured when JWT_AUTH_ENABLED=true.")


def generate_jwt_token(user_id: str) -> str:
    validate_jwt_configuration()
    now = datetime.now(timezone.utc)
    expires_at = now + timedelta(minutes=settings.jwt_expiry_minutes)
    payload = {
        "sub": user_id,
        "iat": int(now.timestamp()),
        "exp": int(expires_at.timestamp()),
        "iss": settings.jwt_issuer,
    }
    token = jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)
    return str(token)


def decode_jwt_user_id(token: str) -> str:
    validate_jwt_configuration()
    try:
        payload = jwt.decode(
            token,
            settings.jwt_secret,
            algorithms=[settings.jwt_algorithm],
            issuer=settings.jwt_issuer,
            options={"require": ["sub", "exp", "iat", "iss"]},
        )
    except InvalidTokenError as exc:
        raise InvalidJWTError("Invalid JWT token.") from exc
    subject = str(payload.get("sub", "")).strip()
    if not subject:
        raise InvalidJWTError("JWT token subject is missing.")
    return subject
