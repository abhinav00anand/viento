"""
Route modules for Viento Server Gateway.
"""

from viento.server.routes.chat import router as chat_router
from viento.server.routes.embeddings import router as embeddings_router
from viento.server.routes.health import router as health_router
from viento.server.routes.models import router as models_router
from viento.server.routes.ws import router as ws_router

__all__ = [
    "chat_router",
    "embeddings_router",
    "health_router",
    "models_router",
    "ws_router",
]
