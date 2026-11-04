"""
OpenAI-Compliant Error Definitions, Formatters, and Exception Hierarchy for Viento Gateway.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Union

from fastapi import HTTPException, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict


class OpenAIErrorBody(BaseModel):
    """Canonical OpenAI error object structure."""

    model_config = ConfigDict(extra="ignore")

    message: str
    type: str
    param: Optional[str] = None
    code: Optional[Union[str, int]] = None


class OpenAIErrorEnvelope(BaseModel):
    """Top-level error wrapper."""

    model_config = ConfigDict(extra="ignore")

    error: OpenAIErrorBody


def format_openai_error(
    status_code: int,
    message: str,
    error_type: Optional[str] = None,
    param: Optional[str] = None,
    code: Optional[Union[str, int]] = None,
) -> Dict[str, Any]:
    """
    Constructs a standardized OpenAI-compliant error payload dictionary.
    Automatically infers error type and string code if not explicitly supplied.
    """
    if not error_type:
        if status_code in (
            status.HTTP_400_BAD_REQUEST,
            status.HTTP_401_UNAUTHORIZED,
            status.HTTP_404_NOT_FOUND,
            422,
        ):
            error_type = "invalid_request_error"
        elif status_code == status.HTTP_403_FORBIDDEN:
            error_type = "permission_error"
        elif status_code == status.HTTP_503_SERVICE_UNAVAILABLE:
            error_type = "service_unavailable"
        elif status_code == status.HTTP_504_GATEWAY_TIMEOUT:
            error_type = "timeout_error"
        else:
            error_type = "server_error"

    if code is None:
        code_map = {
            status.HTTP_400_BAD_REQUEST: "invalid_request",
            status.HTTP_401_UNAUTHORIZED: "invalid_api_key",
            status.HTTP_403_FORBIDDEN: "forbidden",
            status.HTTP_404_NOT_FOUND: "not_found",
            422: "validation_error",
            status.HTTP_500_INTERNAL_SERVER_ERROR: "internal_server_error",
            status.HTTP_502_BAD_GATEWAY: "bad_gateway",
            status.HTTP_503_SERVICE_UNAVAILABLE: "service_unavailable",
            status.HTTP_504_GATEWAY_TIMEOUT: "gateway_timeout",
        }
        code = code_map.get(status_code, status_code)

    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


class OpenAIHTTPException(HTTPException):
    """
    Custom HTTPException providing byte-for-byte OpenAI error compliance.
    """

    def __init__(
        self,
        status_code: int,
        message: str,
        error_type: Optional[str] = None,
        param: Optional[str] = None,
        code: Optional[Union[str, int]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        detail = format_openai_error(
            status_code=status_code,
            message=message,
            error_type=error_type,
            param=param,
            code=code,
        )
        super().__init__(status_code=status_code, detail=detail, headers=headers)


def openai_error_response(
    status_code: int,
    message: str,
    error_type: Optional[str] = None,
    param: Optional[str] = None,
    code: Optional[Union[str, int]] = None,
    headers: Optional[Dict[str, str]] = None,
) -> JSONResponse:
    """Helper returning a JSONResponse with an OpenAI error body."""
    payload = format_openai_error(
        status_code=status_code,
        message=message,
        error_type=error_type,
        param=param,
        code=code,
    )
    return JSONResponse(status_code=status_code, content=payload, headers=headers)
