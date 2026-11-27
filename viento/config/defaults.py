"""
Viento SDK Default Configuration & Environment Variable Handling.

Defines canonical defaults for all configurable parameters, maps environment
variables to configuration keys, and provides a validation utility for
detecting misconfigured environments before connection attempts.
"""

import ipaddress
import logging
import os
from typing import TYPE_CHECKING, Any, Dict, List
from urllib.parse import urlsplit, urlunsplit

if TYPE_CHECKING:
    from viento.config.loader import VientoConfig

logger = logging.getLogger("viento.config.defaults")

# ---------------------------------------------------------------------------
# Canonical Defaults
# ---------------------------------------------------------------------------

DEFAULT_CONFIG: Dict[str, Any] = {
    # Cloud Gateway
    "server_url": "",
    "http_url": "",
    # Local Backend
    "ollama_url": "http://localhost:11434",
    # Node Identity
    "node_name": "viento-node",
    # Concurrency
    "max_concurrency": 2,
    # Heartbeat
    "heartbeat_interval": 15,  # seconds between heartbeat pings
    "heartbeat_deadline": 45,  # seconds before server marks node offline
    # Job Limits
    "job_timeout": 120,  # per-job deadline in seconds
    "max_queue_depth": 50,  # maximum jobs waiting per runtime
    # API Key
    "token_ttl": 3600,  # temporary key lifetime (1 hour)
    # Logging
    "log_level": "INFO",
    "log_json": False,  # if True, emit structured JSON logs
    # Reconnection
    "reconnect_base_delay": 1.0,  # seconds — first backoff interval
    "reconnect_max_delay": 30.0,  # seconds — upper cap on backoff
    "reconnect_jitter_factor": 0.2,  # fraction of current backoff to randomise
}

# ---------------------------------------------------------------------------
# Environment Variable Mapping
# ---------------------------------------------------------------------------

# Maps OS environment variable name -> VientoConfig attribute name
ENV_VAR_MAPPING: Dict[str, str] = {
    "VIENTO_BOOTSTRAP_KEY": "bootstrap_key",
    "VIENTO_SERVER_URL": "server_url",
    "VIENTO_HTTP_URL": "http_url",
    "VIENTO_MODEL_BACKEND": "model_backend",
    "VIENTO_OLLAMA_URL": "ollama_url",
    "VIENTO_VLLM_URL": "vllm_url",
    "VIENTO_LLAMACPP_URL": "llamacpp_url",
    "VIENTO_NODE_NAME": "node_name",
    "VIENTO_MAX_CONCURRENCY": "max_concurrency",
    "VIENTO_HEARTBEAT_INTERVAL": "heartbeat_interval",
    "VIENTO_HEARTBEAT_DEADLINE": "heartbeat_deadline",
    "VIENTO_JOB_TIMEOUT": "job_timeout",
    "VIENTO_MAX_QUEUE_DEPTH": "max_queue_depth",
    "VIENTO_TOKEN_TTL": "token_ttl",
    "VIENTO_LOG_LEVEL": "log_level",
    "VIENTO_LOG_JSON": "log_json",
    "VIENTO_RECONNECT_BASE_DELAY": "reconnect_base_delay",
    "VIENTO_RECONNECT_MAX_DELAY": "reconnect_max_delay",
}

# Numeric fields that should be cast to int
_INT_FIELDS = {
    "max_concurrency",
    "heartbeat_interval",
    "heartbeat_deadline",
    "job_timeout",
    "max_queue_depth",
    "token_ttl",
}

# Numeric fields that should be cast to float
_FLOAT_FIELDS = {
    "reconnect_base_delay",
    "reconnect_max_delay",
    "reconnect_jitter_factor",
}

# Boolean fields
_BOOL_FIELDS = {"log_json"}


def normalize_server_url(url: str, default_ws_path: str = "/ws/runtime") -> tuple[str, str]:
    """Normalize a server gateway URL into a pair of (ws_url, http_url).

    Accepts HTTP, HTTPS, WS, WSS, or schemeless URLs and produces:
    - ws_url: WebSocket URL with scheme 'ws' or 'wss' and endpoint path ending in '/ws/runtime'
    - http_url: HTTP base URL with scheme 'http' or 'https' and base path (without '/ws/runtime')

    Args:
        url: Raw server URL string (e.g. 'http://localhost:8000', 'https://gateway.example.com').
        default_ws_path: Canonical WebSocket endpoint path for edge worker tunnels.

    Returns:
        tuple[str, str]: (normalized_ws_url, normalized_http_url)

    Raises:
        ValueError: If url is empty, missing a hostname, or uses an unsupported scheme.

    Examples:
        >>> normalize_server_url("http://localhost:8000")
        ('ws://localhost:8000/ws/runtime', 'http://localhost:8000')
        >>> normalize_server_url("https://gateway.viento.ai")
        ('wss://gateway.viento.ai/ws/runtime', 'https://gateway.viento.ai')
        >>> normalize_server_url("localhost:8000")
        ('ws://localhost:8000/ws/runtime', 'http://localhost:8000')
        >>> normalize_server_url("[::1]:8000")
        ('ws://[::1]:8000/ws/runtime', 'http://[::1]:8000')
    """
    if not url or not isinstance(url, str) or not url.strip():
        raise ValueError("Server URL cannot be empty.")

    raw = url.strip()

    # Handle schemeless inputs (e.g. "localhost:8000", "[::1]:8000", "gateway.example.com/ws/runtime")
    if "://" not in raw:
        # Extract authority (prior to path, query, or fragment)
        authority = raw.split("/")[0].split("?")[0].split("#")[0]
        rest = raw[len(authority) :]
        if not authority:
            raise ValueError(f"Invalid server URL '{url}': missing hostname or network location.")

        # Extract userinfo if present
        userinfo = ""
        host_port = authority
        if "@" in authority:
            parts_at = authority.split("@")
            if len(parts_at) != 2:
                raise ValueError(f"Invalid server URL '{url}': invalid userinfo.")
            userinfo, host_port = parts_at
            if not userinfo or not userinfo.strip():
                raise ValueError(f"Invalid server URL '{url}': empty userinfo before '@'.")
            # Guard against schemes embedded in userinfo (e.g. mailto:user@example.com)
            scheme_candidate = userinfo.lower().split(":")[0]
            if scheme_candidate in (
                "mailto",
                "javascript",
                "data",
                "urn",
                "about",
                "file",
                "tel",
                "http",
                "https",
                "ws",
                "wss",
                "ftp",
                "ssh",
                "gopher",
            ):
                raise ValueError(
                    f"Invalid server URL '{url}': unsupported or non-hierarchical URI scheme."
                )

        if not host_port:
            raise ValueError(f"Invalid server URL '{url}': missing hostname or network location.")

        # Analyze host_port: bracketed IPv6, bare IPv6, or host[:port]
        is_bare_ipv6 = False
        if host_port.startswith("["):
            if "]" not in host_port:
                raise ValueError(f"Invalid server URL '{url}': malformed IPv6 address.")
            close_idx = host_port.index("]")
            ipv6_str = host_port[1:close_idx]
            try:
                ipaddress.IPv6Address(ipv6_str)
            except ValueError as e:
                raise ValueError(
                    f"Invalid server URL '{url}': invalid IPv6 address '{ipv6_str}'."
                ) from e
            port_part = host_port[close_idx + 1 :]
            if port_part:
                if not port_part.startswith(":"):
                    raise ValueError(
                        f"Invalid server URL '{url}': malformed port after IPv6 address."
                    )
                port_str = port_part[1:]
                if not port_str.isdigit() or not (1 <= int(port_str) <= 65535):
                    raise ValueError(f"Invalid server URL '{url}': invalid port '{port_str}'.")
            host_part = ipv6_str.lower()
        else:
            try:
                ip = ipaddress.ip_address(host_port)
                if ip.version == 6:
                    is_bare_ipv6 = True
                    host_part = str(ip).lower()
            except ValueError:
                is_bare_ipv6 = False

            if not is_bare_ipv6:
                if ":" in host_port:
                    parts = host_port.split(":")
                    if len(parts) != 2:
                        raise ValueError(
                            f"Invalid server URL '{url}': invalid host:port format or non-hierarchical URI."
                        )
                    hostname_cand, port_cand = parts
                    if not hostname_cand or not hostname_cand.strip():
                        raise ValueError(
                            f"Invalid server URL '{url}': missing hostname or network location."
                        )
                    if hostname_cand.lower() in (
                        "http",
                        "https",
                        "ws",
                        "wss",
                        "ftp",
                        "ssh",
                        "file",
                        "javascript",
                        "data",
                        "mailto",
                        "urn",
                        "about",
                    ):
                        raise ValueError(
                            f"Invalid server URL '{url}': scheme '{hostname_cand}' requires '://' delimiter."
                        )
                    if not port_cand.isdigit() or not (1 <= int(port_cand) <= 65535):
                        raise ValueError(
                            f"Invalid server URL '{url}': invalid port or non-hierarchical URI '{port_cand}'."
                        )
                    host_part = hostname_cand.lower()
                else:
                    host_part = host_port.lower()
                    if any(c in host_part for c in (" ", "\t", "\r", "\n", "'", '"', "<", ">")):
                        raise ValueError(f"Invalid server URL '{url}': malformed hostname.")

        is_local = (
            host_part in ("localhost", "127.0.0.1", "0.0.0.0", "::1", "[::1]")
            or host_part.endswith(".local")
            or host_part.endswith(".test")
        )
        default_scheme = "http://" if is_local else "https://"

        if is_bare_ipv6:
            user_prefix = f"{userinfo}@" if userinfo else ""
            raw = f"{default_scheme}{user_prefix}[{host_port}]{rest}"
        else:
            raw = default_scheme + raw

    parsed = urlsplit(raw)
    scheme = parsed.scheme.lower()
    if scheme not in ("http", "https", "ws", "wss"):
        raise ValueError(f"Invalid URL scheme '{scheme}'. Expected http, https, ws, or wss.")

    if not parsed.netloc or not parsed.hostname or not parsed.hostname.strip():
        raise ValueError(f"Invalid server URL '{url}': missing hostname or network location.")

    try:
        if parsed.port is not None and not (1 <= parsed.port <= 65535):
            raise ValueError(f"Port {parsed.port} out of range")
    except ValueError as e:
        raise ValueError(f"Invalid server URL '{url}': {e}") from e

    is_secure = scheme in ("https", "wss")
    ws_scheme = "wss" if is_secure else "ws"
    http_scheme = "https" if is_secure else "http"

    norm_ws_path = "/" + default_ws_path.strip("/")
    raw_path = parsed.path.rstrip("/")

    if not raw_path or raw_path == "/":
        ws_path = norm_ws_path
        base_http_path = ""
    elif raw_path == norm_ws_path or raw_path.endswith(norm_ws_path):
        ws_path = raw_path
        base_http_path = raw_path[: -len(norm_ws_path)].rstrip("/")
    elif raw_path in ("/ws", "/ws/") or raw_path in ("/v1", "/v1/"):
        ws_path = norm_ws_path
        base_http_path = ""
    else:
        ws_path = f"{raw_path}{norm_ws_path}"
        base_http_path = raw_path

    ws_url = urlunsplit((ws_scheme, parsed.netloc, ws_path, parsed.query, ""))
    http_url = urlunsplit((http_scheme, parsed.netloc, base_http_path, "", ""))
    return ws_url, http_url


def apply_env_overrides(config: "VientoConfig") -> "VientoConfig":
    """Read environment variables and override matching VientoConfig attributes.

    Environment variables always take precedence over values stored in
    ``~/.viento/config.toml``. This enables container-friendly deployment
    where all configuration is injected at runtime via env vars.

    Args:
        config: A loaded :class:`VientoConfig` instance to mutate in-place.

    Returns:
        The same ``config`` object with any env-var overrides applied.

    Example::

        os.environ["VIENTO_SERVER_URL"] = "wss://myhost.example.com/ws/runtime"
        cfg = apply_env_overrides(config_manager.load_config())
        # cfg.server_url == "wss://myhost.example.com/ws/runtime"
    """
    applied: List[str] = []

    for env_key, attr_name in ENV_VAR_MAPPING.items():
        raw = os.environ.get(env_key)
        if raw is None:
            continue

        try:
            if attr_name in _INT_FIELDS:
                value: Any = int(raw)
            elif attr_name in _FLOAT_FIELDS:
                value = float(raw)
            elif attr_name in _BOOL_FIELDS:
                value = raw.strip().lower() in ("1", "true", "yes", "on")
            else:
                value = raw.strip()

            setattr(config, attr_name, value)
            applied.append(f"{env_key}={raw!r} -> {attr_name}={value!r}")

        except (ValueError, TypeError) as exc:
            logger.warning(
                "Could not apply env override %s=%r for attribute '%s': %s",
                env_key,
                raw,
                attr_name,
                exc,
            )

    # Support VIENTO_BASE_URL fallback for http_url if not explicitly set
    if "VIENTO_BASE_URL" in os.environ and not os.environ.get("VIENTO_HTTP_URL"):
        base_url_raw = os.environ["VIENTO_BASE_URL"].strip()
        if base_url_raw:
            config.http_url = base_url_raw
            applied.append(f"VIENTO_BASE_URL={base_url_raw!r} -> http_url={base_url_raw!r}")

    # Automatically normalize server_url and derive http_url if server_url is configured
    if config.server_url and config.server_url.strip():
        try:
            ws_url, derived_http_url = normalize_server_url(config.server_url)
            config.server_url = ws_url
            if not config.http_url:
                config.http_url = derived_http_url
                applied.append(f"Derived http_url={derived_http_url!r} from server_url={ws_url!r}")
        except Exception as exc:
            logger.warning("Could not normalize server_url %r: %s", config.server_url, exc)

    if applied:
        logger.debug("Applied %d environment override(s): %s", len(applied), applied)

    return config


def validate_config(config: "VientoConfig") -> List[str]:
    """Validate a :class:`VientoConfig` instance and return a list of warnings.

    This is a non-blocking pre-flight check.  It returns warnings rather than
    raising exceptions so that the caller can decide how to surface them
    (e.g., printed by ``viento doctor`` or logged at startup).

    Args:
        config: The configuration to validate.

    Returns:
        A list of human-readable warning strings.  Empty list means no issues.

    Warnings are raised for:
    - ``server_url`` that is not configured or does not start with ``wss://`` or ``ws://``
    - ``ollama_url`` that does not start with ``http://`` or ``https://``
    - ``max_concurrency`` <= 0
    - ``heartbeat_interval`` >= ``heartbeat_deadline`` (will always time out)
    - ``job_timeout`` <= 0
    - ``token_ttl`` outside the range [60, 86400] seconds
    - ``reconnect_max_delay`` < ``reconnect_base_delay``
    """
    warnings: List[str] = []

    # server_url validation
    if not config.server_url or not config.server_url.strip():
        warnings.append(
            "server_url is not configured. An explicit server URL is required "
            "(via --server CLI option, VIENTO_SERVER_URL environment variable, "
            "or ~/.viento/config.toml) to connect to a Viento Gateway."
        )
    else:
        server_url_lower = config.server_url.lower()
        if "onrender.com" in server_url_lower:
            warnings.append(
                f"server_url '{config.server_url}' points to a deprecated Render gateway (onrender.com). "
                "The public Render gateway has been decommissioned. "
                "Please configure a self-hosted or dedicated Viento Gateway URL (e.g. ws://localhost:8000/ws/runtime)."
            )
        elif not config.server_url.startswith(("wss://", "ws://")):
            warnings.append(
                f"server_url '{config.server_url}' should start with 'wss://' (or 'ws://' for local dev). "
                "Using a non-WebSocket URL will cause connection failures."
            )

    # http_url validation
    if config.http_url and config.http_url.strip():
        http_url_lower = config.http_url.lower()
        if "onrender.com" in http_url_lower:
            warnings.append(
                f"http_url '{config.http_url}' points to a deprecated Render gateway (onrender.com). "
                "Please update to your self-hosted or dedicated Viento Gateway HTTP URL."
            )
        elif not config.http_url.startswith(("http://", "https://")):
            warnings.append(
                f"http_url '{config.http_url}' should start with 'http://' or 'https://'."
            )

    # ollama_url
    if not config.ollama_url.startswith(("http://", "https://")):
        warnings.append(
            f"ollama_url '{config.ollama_url}' should start with 'http://' or 'https://'. "
            "This URL is used for Ollama REST API calls."
        )

    # max_concurrency
    if config.max_concurrency <= 0:
        warnings.append(
            f"max_concurrency={config.max_concurrency} is invalid. Must be >= 1. "
            "Defaulting to 1 will be applied at runtime."
        )

    # heartbeat timing
    if hasattr(config, "heartbeat_interval") and hasattr(config, "heartbeat_deadline"):
        if config.heartbeat_interval >= config.heartbeat_deadline:
            warnings.append(
                f"heartbeat_interval ({config.heartbeat_interval}s) >= heartbeat_deadline "
                f"({config.heartbeat_deadline}s). The server will always evict this node before "
                "the next heartbeat is sent. Increase heartbeat_deadline or decrease heartbeat_interval."
            )

    # job_timeout
    if hasattr(config, "job_timeout") and config.job_timeout <= 0:
        warnings.append(
            f"job_timeout={config.job_timeout} is invalid. Must be a positive number of seconds."
        )

    # token_ttl
    if hasattr(config, "token_ttl"):
        if not (60 <= config.token_ttl <= 86400):
            warnings.append(
                f"token_ttl={config.token_ttl}s is outside the recommended range [60, 86400]. "
                "Very short TTLs cause frequent re-authentication; very long TTLs increase security risk."
            )

    # reconnect delays
    if hasattr(config, "reconnect_base_delay") and hasattr(config, "reconnect_max_delay"):
        if config.reconnect_max_delay < config.reconnect_base_delay:
            warnings.append(
                f"reconnect_max_delay ({config.reconnect_max_delay}s) < reconnect_base_delay "
                f"({config.reconnect_base_delay}s). Max delay must be >= base delay."
            )

    return warnings
