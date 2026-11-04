"""
Viento Server Gateway Core Package.

Provides production-grade reverse tunnel gateway, worker registry, OpenAI-compatible
REST endpoints, and ephemeral token security.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

# Defensive workaround for Python 3.14 Windows ujson DLL load edge case
try:
    import ujson  # noqa: F401
except (ImportError, Exception):
    sys.modules["ujson"] = None

from viento.server.config import ServerConfig

if TYPE_CHECKING:
    from viento.server.app import create_app

__all__ = ["create_app", "ServerConfig"]


def __getattr__(name: str) -> Any:
    """Lazy load heavy server components on demand."""
    if name == "create_app":
        from viento.server.app import create_app

        return create_app
    if name == "app":
        import viento.server.app as app_mod

        return app_mod
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")


def __dir__() -> list[str]:
    return sorted(__all__)

