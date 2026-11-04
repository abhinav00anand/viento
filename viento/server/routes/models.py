"""
OpenAI-Compatible Models Catalog Route for Viento Server Gateway.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, Request, status
from pydantic import BaseModel, ConfigDict, Field

from viento.server.auth import AuthContext, authenticate_request
from viento.server.errors import OpenAIHTTPException

logger = logging.getLogger("viento.server.routes.models")

router = APIRouter()


class ModelPermission(BaseModel):
    """OpenAI model permission object schema."""

    model_config = ConfigDict(extra="ignore")

    id: str = Field(default_factory=lambda: f"modelperm-{int(time.time())}")
    object: str = "model_permission"
    created: int = Field(default_factory=lambda: int(time.time()))
    allow_create_engine: bool = False
    allow_sampling: bool = True
    allow_logprobs: bool = True
    allow_search_indices: bool = False
    allow_view: bool = True
    allow_fine_tuning: bool = False
    organization: str = "*"
    group: Optional[str] = None
    is_blocking: bool = False


class ModelObject(BaseModel):
    """Standard OpenAI model object schema."""

    model_config = ConfigDict(extra="ignore")

    id: str
    object: str = "model"
    created: int
    owned_by: str = "viento"
    permission: List[ModelPermission] = Field(default_factory=list)
    root: str
    parent: Optional[str] = None


class ModelListResponse(BaseModel):
    """Standard OpenAI model list response schema."""

    model_config = ConfigDict(extra="ignore")

    object: str = "list"
    data: List[ModelObject]


@router.get(
    "/models",
    response_model=ModelListResponse,
    summary="List available models",
    tags=["Models"],
)
async def list_models(
    request: Request,
    auth: AuthContext = Depends(authenticate_request),
) -> Dict[str, Any]:
    """
    List all models currently provided by active edge workers.
    Complies with OpenAI GET /v1/models response structure.
    """
    registry = getattr(request.app.state, "registry", None)
    models = registry.get_available_models() if registry else []

    data: List[Dict[str, Any]] = []
    for model_name in models:
        workers = registry.get_workers_for_model(model_name) if registry else []
        created_epoch = int(min((w.connected_at for w in workers), default=time.time()))

        data.append(
            {
                "id": model_name,
                "object": "model",
                "created": created_epoch,
                "owned_by": "viento",
                "permission": [],
                "root": model_name,
                "parent": None,
            }
        )

    data.sort(key=lambda item: item["id"])

    return {
        "object": "list",
        "data": data,
    }


@router.get(
    "/models/{model:path}",
    response_model=ModelObject,
    summary="Retrieve model",
    tags=["Models"],
)
async def retrieve_model(
    model: str,
    request: Request,
    auth: AuthContext = Depends(authenticate_request),
) -> Dict[str, Any]:
    """
    Retrieve metadata for a specific model currently provided by the edge mesh.
    Complies with OpenAI GET /v1/models/{model} response structure.
    """
    registry = getattr(request.app.state, "registry", None)
    if not registry:
        raise OpenAIHTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            message=f"The model '{model}' does not exist or you do not have access to it.",
            param="model",
            code="model_not_found",
        )

    workers = registry.get_workers_for_model(model)
    if not workers:
        raise OpenAIHTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            message=f"The model '{model}' does not exist or you do not have access to it.",
            param="model",
            code="model_not_found",
        )

    available_models = registry.get_available_models()
    canonical_name = model
    if model not in available_models:
        if f"{model}:latest" in available_models:
            canonical_name = f"{model}:latest"
        elif model.endswith(":latest") and model[:-7] in available_models:
            canonical_name = model[:-7]

    created_epoch = int(min((w.connected_at for w in workers), default=time.time()))

    return {
        "id": canonical_name,
        "object": "model",
        "created": created_epoch,
        "owned_by": "viento",
        "permission": [],
        "root": canonical_name,
        "parent": None,
    }
