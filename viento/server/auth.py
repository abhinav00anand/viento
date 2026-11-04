"""
Authentication & Ephemeral Token Store for Viento Gateway.

Provides:
- Worker bootstrap token validation against `ServerConfig.bootstrap_key`
- Ephemeral token generation for registered edge workers (`vnt_tmp_<hex>`)
- Bearer token authentication for consumer REST API requests
"""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Set, Union

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import SecretStr

logger = logging.getLogger("viento.server.auth")

security_bearer = HTTPBearer(auto_error=False)


def verify_bootstrap_key(
    worker_key: Optional[Union[str, SecretStr]],
    expected_key: Optional[SecretStr],
) -> bool:
    """
    Validate worker bootstrap authentication token against configured server key.

    Returns True if no key is configured (open bootstrap mode) or if worker provides
    a matching key using constant-time comparison.
    """
    if expected_key is None:
        return True

    if worker_key is None:
        return False

    w_str = worker_key.get_secret_value() if isinstance(worker_key, SecretStr) else str(worker_key)
    e_str = expected_key.get_secret_value()

    return secrets.compare_digest(w_str, e_str)


@dataclass
class EphemeralToken:
    """Metadata representing an active worker ephemeral API token."""

    token: str
    session_id: str
    runtime_id: str = ""
    created_at: float = field(default_factory=time.time)
    expires_at: float = field(default_factory=time.time)
    ttl_seconds: int = 3600

    @property
    def is_expired(self) -> bool:
        """Check if the ephemeral token has passed its expiration deadline."""
        return time.time() >= self.expires_at


class EphemeralTokenStore:
    """
    Thread-safe storage and lifecycle manager for ephemeral worker API keys.

    Tokens are indexed by token string and mapped to worker sessions.
    """

    def __init__(self) -> None:
        self._tokens: Dict[str, EphemeralToken] = {}
        self._session_tokens: Dict[str, Set[str]] = {}
        self._lock: Optional[asyncio.Lock] = None

    def _get_lock(self) -> asyncio.Lock:
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def create_token(
        self,
        session_id: str,
        runtime_id: str,
        ttl_seconds: int = 3600,
    ) -> EphemeralToken:
        """
        Generate and register a new ephemeral API token in format `vnt_tmp_<hex>`.
        """
        raw_key = f"vnt_tmp_{secrets.token_hex(16)}"
        now = time.time()
        ephem = EphemeralToken(
            token=raw_key,
            session_id=session_id,
            runtime_id=runtime_id,
            created_at=now,
            expires_at=now + ttl_seconds,
            ttl_seconds=ttl_seconds,
        )

        async with self._get_lock():
            self._tokens[raw_key] = ephem
            self._session_tokens.setdefault(session_id, set()).add(raw_key)

        logger.info(
            "Created ephemeral token for session=%s (runtime=%s, ttl=%ds)",
            session_id,
            runtime_id,
            ttl_seconds,
        )
        return ephem

    def register_token(
        self,
        token: str,
        session_id: str,
        expires_at: float,
        runtime_id: str = "",
    ) -> None:
        """Synchronous token registration helper."""
        now = time.time()
        ephem = EphemeralToken(
            token=token,
            session_id=session_id,
            runtime_id=runtime_id,
            created_at=now,
            expires_at=expires_at,
            ttl_seconds=max(0, int(expires_at - now)),
        )
        self._tokens[token] = ephem
        self._session_tokens.setdefault(session_id, set()).add(token)

    async def get_token(self, token_str: str) -> Optional[EphemeralToken]:
        """
        Retrieve token if valid and unexpired; automatically purges if expired.
        """
        async with self._get_lock():
            ephem = self._tokens.get(token_str)
            if not ephem:
                return None
            if ephem.is_expired:
                # Lazy cleanup
                self._tokens.pop(token_str, None)
                session_tokens = self._session_tokens.get(ephem.session_id)
                if session_tokens:
                    session_tokens.discard(token_str)
                return None
            return ephem

    async def revoke_session(self, session_id: str) -> int:
        """Revoke all active tokens associated with a disconnected or evicted session."""
        async with self._get_lock():
            tokens_to_remove = self._session_tokens.pop(session_id, set())
            count = 0
            for t in tokens_to_remove:
                if self._tokens.pop(t, None):
                    count += 1
            if count > 0:
                logger.info("Revoked %d tokens for session %s", count, session_id)
            return count

    def revoke_token(self, token_str: str) -> bool:
        """Synchronously revoke a single token by string."""
        ephem = self._tokens.pop(token_str, None)
        if ephem:
            session_tokens = self._session_tokens.get(ephem.session_id)
            if session_tokens:
                session_tokens.discard(token_str)
            return True
        return False

    async def cleanup_expired(self) -> int:
        """Prune all expired tokens from the store."""
        now = time.time()
        async with self._get_lock():
            expired_keys = [k for k, tok in self._tokens.items() if now >= tok.expires_at]
            for k in expired_keys:
                tok = self._tokens.pop(k, None)
                if tok:
                    session_tokens = self._session_tokens.get(tok.session_id)
                    if session_tokens:
                        session_tokens.discard(k)
            return len(expired_keys)


@dataclass
class AuthContext:
    """Authenticated client identity and permissions context."""

    authenticated: bool
    auth_type: str  # "master", "ephemeral", "anonymous"
    token: Optional[str] = None
    session_id: Optional[str] = None
    runtime_id: Optional[str] = None


async def authenticate_request(
    request: Request,
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(security_bearer),
) -> AuthContext:
    """
    FastAPI dependency validating requests against master API key or ephemeral keys.

    Raises HTTP 401 if authentication fails.
    """
    config = getattr(request.app.state, "config", None)
    auth_store: Optional[EphemeralTokenStore] = getattr(request.app.state, "auth_store", None)

    # Extract token from Bearer header or X-API-Key fallback
    token: Optional[str] = None
    if credentials and credentials.scheme.lower() == "bearer":
        token = credentials.credentials
    else:
        token = request.headers.get("X-API-Key")

    master_key = config.master_api_key if config else None

    # Check 1: Master API Key
    if master_key is not None and token:
        expected = master_key.get_secret_value()
        if secrets.compare_digest(token, expected):
            return AuthContext(authenticated=True, auth_type="master", token=token)

    # Check 2: Ephemeral Worker Key
    if auth_store is not None and token:
        ephem = await auth_store.get_token(token)
        if ephem is not None:
            return AuthContext(
                authenticated=True,
                auth_type="ephemeral",
                token=token,
                session_id=ephem.session_id,
                runtime_id=ephem.runtime_id,
            )

    # Check 3: Open development mode (no master key and no bootstrap key configured)
    if master_key is None and (config is None or config.bootstrap_key is None):
        return AuthContext(authenticated=True, auth_type="anonymous")

    # Authentication failure
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail={
            "error": {
                "message": "Incorrect or missing API key provided.",
                "type": "invalid_request_error",
                "param": None,
                "code": "invalid_api_key",
            }
        },
        headers={"WWW-Authenticate": "Bearer"},
    )
