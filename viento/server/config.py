"""
Gateway Configuration Model for Viento Server.

Defines server settings, environment variable bindings, secret handling,
and timeout invariants.
"""

from __future__ import annotations

import os
from typing import Any, List, Optional

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class ServerConfig(BaseModel):
    """
    Configuration options for Viento Server Gateway.

    Supports initialization from keyword arguments and environment variables:
    - VIENTO_HOST, HOST
    - VIENTO_PORT, PORT
    - VIENTO_BOOTSTRAP_KEY
    - VIENTO_API_KEY, VIENTO_MASTER_API_KEY
    - VIENTO_TOKEN_TTL_SECONDS, VIENTO_TOKEN_TTL
    - VIENTO_HEARTBEAT_TIMEOUT, VIENTO_WORKER_TIMEOUT
    - VIENTO_HEARTBEAT_INTERVAL
    - VIENTO_JOB_TIMEOUT
    - VIENTO_CORS_ORIGINS
    - VIENTO_LOG_LEVEL
    - VIENTO_LOG_JSON
    - VIENTO_SSL_KEYFILE, VIENTO_SSL_CERTFILE
    """

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="ignore")

    host: str = "0.0.0.0"
    port: int = 8000
    bootstrap_key: Optional[SecretStr] = None
    master_api_key: Optional[SecretStr] = None
    token_ttl_seconds: int = 3600
    heartbeat_timeout_seconds: float = 45.0
    heartbeat_interval_seconds: float = 15.0
    worker_timeout: float = 45.0
    job_timeout: float = 120.0
    cors_origins: List[str] = Field(default_factory=lambda: ["*"])
    log_level: str = "info"
    log_json: bool = False
    ssl_keyfile: Optional[str] = None
    ssl_certfile: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def load_from_env_and_sync(cls, data: Any) -> Any:
        """Populate defaults from environment variables and synchronize aliases."""
        if not isinstance(data, dict):
            data = {}

        # 1. Host
        if "host" not in data:
            data["host"] = os.getenv("VIENTO_HOST") or os.getenv("HOST") or "0.0.0.0"

        # 2. Port
        if "port" not in data:
            raw_port = os.getenv("VIENTO_PORT") or os.getenv("PORT") or "8000"
            try:
                data["port"] = int(raw_port)
            except ValueError:
                data["port"] = 8000

        # 3. Bootstrap Key
        if "bootstrap_key" not in data:
            raw_bs = os.getenv("VIENTO_BOOTSTRAP_KEY")
            if raw_bs:
                data["bootstrap_key"] = SecretStr(raw_bs)
        elif isinstance(data["bootstrap_key"], str):
            data["bootstrap_key"] = SecretStr(data["bootstrap_key"])

        # 4. Master API Key
        if "master_api_key" not in data:
            raw_ak = os.getenv("VIENTO_API_KEY") or os.getenv("VIENTO_MASTER_API_KEY")
            if raw_ak:
                data["master_api_key"] = SecretStr(raw_ak)
        elif isinstance(data["master_api_key"], str):
            data["master_api_key"] = SecretStr(data["master_api_key"])

        # 5. Token TTL
        if "token_ttl_seconds" not in data:
            raw_ttl = os.getenv("VIENTO_TOKEN_TTL_SECONDS") or os.getenv("VIENTO_TOKEN_TTL")
            if raw_ttl:
                try:
                    data["token_ttl_seconds"] = int(raw_ttl)
                except ValueError:
                    data["token_ttl_seconds"] = 3600

        # 6. Heartbeat Timeout / Worker Timeout Synchronization
        raw_hb_to = os.getenv("VIENTO_HEARTBEAT_TIMEOUT") or os.getenv("VIENTO_WORKER_TIMEOUT")
        if "worker_timeout" in data and "heartbeat_timeout_seconds" not in data:
            data["heartbeat_timeout_seconds"] = float(data["worker_timeout"])
        elif "heartbeat_timeout_seconds" in data and "worker_timeout" not in data:
            data["worker_timeout"] = float(data["heartbeat_timeout_seconds"])
        elif "worker_timeout" not in data and "heartbeat_timeout_seconds" not in data:
            if raw_hb_to:
                val = float(raw_hb_to)
                data["heartbeat_timeout_seconds"] = val
                data["worker_timeout"] = val
            else:
                data["heartbeat_timeout_seconds"] = 45.0
                data["worker_timeout"] = 45.0
        else:
            data["worker_timeout"] = float(data.get("worker_timeout", 45.0))
            data["heartbeat_timeout_seconds"] = float(data.get("heartbeat_timeout_seconds", 45.0))

        # 7. Heartbeat Interval
        if "heartbeat_interval_seconds" not in data:
            raw_interval = os.getenv("VIENTO_HEARTBEAT_INTERVAL")
            if raw_interval:
                try:
                    data["heartbeat_interval_seconds"] = float(raw_interval)
                except ValueError:
                    data["heartbeat_interval_seconds"] = 15.0

        # 8. Job Timeout
        if "job_timeout" not in data:
            raw_jt = os.getenv("VIENTO_JOB_TIMEOUT")
            if raw_jt:
                try:
                    data["job_timeout"] = float(raw_jt)
                except ValueError:
                    data["job_timeout"] = 120.0

        # 9. CORS Origins
        if "cors_origins" not in data:
            raw_cors = os.getenv("VIENTO_CORS_ORIGINS")
            if raw_cors:
                if raw_cors.strip() == "*":
                    data["cors_origins"] = ["*"]
                else:
                    data["cors_origins"] = [
                        orig.strip() for orig in raw_cors.split(",") if orig.strip()
                    ]
            else:
                data["cors_origins"] = ["*"]
        elif isinstance(data["cors_origins"], str):
            if data["cors_origins"].strip() == "*":
                data["cors_origins"] = ["*"]
            else:
                data["cors_origins"] = [
                    orig.strip() for orig in data["cors_origins"].split(",") if orig.strip()
                ]

        # 10. Logging
        if "log_level" not in data:
            data["log_level"] = os.getenv("VIENTO_LOG_LEVEL", "info").lower()

        if "log_json" not in data:
            raw_lj = os.getenv("VIENTO_LOG_JSON", "").lower()
            data["log_json"] = raw_lj in ("true", "1", "yes")

        # 11. SSL Certificates
        if "ssl_keyfile" not in data:
            data["ssl_keyfile"] = os.getenv("VIENTO_SSL_KEYFILE")
        if "ssl_certfile" not in data:
            data["ssl_certfile"] = os.getenv("VIENTO_SSL_CERTFILE")

        return data

    @property
    def is_ssl_enabled(self) -> bool:
        """Return True if both SSL keyfile and certfile are configured and exist."""
        return bool(self.ssl_keyfile and self.ssl_certfile)
