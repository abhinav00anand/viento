"""
OpenAI-Compatible Embeddings Route for Viento Server Gateway.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field

from viento.server.auth import AuthContext, authenticate_request
from viento.server.errors import OpenAIHTTPException

logger = logging.getLogger("viento.server.routes.embeddings")

router = APIRouter()


class EmbeddingRequest(BaseModel):
    """OpenAI-compatible embedding request schema."""

    model_config = ConfigDict(extra="ignore")

    model: str = Field(..., description="The ID of the model to use.")
    input: Union[str, List[str]] = Field(..., description="Input text or array of texts to embed.")
    encoding_format: Optional[str] = Field(
        "float", description="Format to return embeddings in ('float')."
    )
    dimensions: Optional[int] = Field(
        None, description="Number of dimensions for output embeddings."
    )
    user: Optional[str] = Field(None, description="Unique identifier representing end-user.")


class EmbeddingItem(BaseModel):
    """Individual embedding data item schema."""

    model_config = ConfigDict(extra="ignore")

    object: str = "embedding"
    index: int
    embedding: List[float]


class EmbeddingUsage(BaseModel):
    """Usage stats schema for embedding computation."""

    model_config = ConfigDict(extra="ignore")

    prompt_tokens: int = 0
    total_tokens: int = 0


class EmbeddingResponse(BaseModel):
    """OpenAI-compatible embedding response schema."""

    model_config = ConfigDict(extra="ignore")

    object: str = "list"
    data: List[EmbeddingItem]
    model: str
    usage: EmbeddingUsage


@router.post(
    "/embeddings",
    response_model=EmbeddingResponse,
    summary="Create embeddings",
    tags=["Embeddings"],
)
async def create_embeddings(
    request: Request,
    body: EmbeddingRequest,
    auth: AuthContext = Depends(authenticate_request),
) -> Dict[str, Any]:
    """
    Handle OpenAI embedding request.
    Validates input, normalizes strings to arrays, routes computation to active
    edge workers via RequestDispatcher, and returns standard OpenAI embeddings format.
    """
    # Input validation and normalization
    if not body.model or not body.model.strip():
        raise OpenAIHTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="Missing or empty required field 'model'.",
            param="model",
            code="missing_model",
        )

    # Normalize input: Union[str, List[str]] -> List[str]
    if isinstance(body.input, str):
        normalized_inputs = [body.input]
    elif isinstance(body.input, list):
        normalized_inputs = body.input
    else:
        raise OpenAIHTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="Invalid input: 'input' must be a string or array of strings.",
            param="input",
            code="invalid_input",
        )

    if len(normalized_inputs) == 0:
        raise OpenAIHTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            message="Invalid input: 'input' must not be empty.",
            param="input",
            code="invalid_input",
        )

    for idx, item in enumerate(normalized_inputs):
        if not isinstance(item, str):
            raise OpenAIHTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                message=f"Invalid input item at index {idx}: expected string, got {type(item).__name__}.",
                param=f"input[{idx}]",
                code="invalid_input_type",
            )

    # Verify worker availability
    registry = getattr(request.app.state, "registry", None)
    dispatcher = getattr(request.app.state, "dispatcher", None)

    if not registry or not dispatcher:
        raise OpenAIHTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            message="Server gateway components are not initialized.",
            code="gateway_uninitialized",
        )

    eligible_workers = registry.get_workers_for_model(body.model)
    if not eligible_workers:
        raise OpenAIHTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            message=f"No active worker available for model '{body.model}'.",
            param="model",
            code="model_not_available",
        )

    # Dispatch and execute job
    request_id = getattr(request.state, "request_id", None) or request.headers.get(
        "X-Request-ID", "req_embed"
    )

    try:
        result = await dispatcher.execute_embedding(
            model=body.model,
            input_texts=normalized_inputs,
            request_id=request_id,
        )
        return result
    except (OpenAIHTTPException, HTTPException):
        raise
    except Exception as exc:
        logger.exception("Unexpected error executing embedding request: %s", exc)
        raise OpenAIHTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            message=f"Internal error processing embedding: {str(exc)}",
            code="internal_server_error",
        )
