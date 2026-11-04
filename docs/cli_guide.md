# Viento CLI Complete User Guide & Reference

The `viento` command-line interface provides comprehensive control over local node execution, model registration, diagnostics, configuration, and job scheduling for the Viento AI mesh.

---

## Command Reference Summary

| Command | Summary | Key Options |
|---|---|---|
| `viento run` | Boots runtime, connects WSS, handshakes, issues 1-hr key, enters job loop | `--server`, `--standalone`, `--tunnel`, `--concurrency` |
| `viento serve` | Starts central Gateway server & reverse WebSocket mesh | `--host`, `--port`, `--api-key`, `--bootstrap-key`, `--tunnel` |
| `viento gateway` | Complete alias for `viento serve` | Same as `viento serve` |
| `viento status` | Inspects local state, active session ID, key TTL, and metrics | None |
| `viento models` | Lists local models discovered from Ollama | None |
| `viento doctor` | Runs health diagnostics on Ollama, hardware, and network | None |
| `viento config` | Views (`view`) or edits (`get`, `set`) local `config.toml` | `view`, `get KEY`, `set KEY VALUE` |
| `viento pull` | Pulls LLM model weights from Ollama registry with progress bar | `<model_name>` |
| `viento stop` | Gracefully drains active jobs, sends disconnect frame, and exits | None |

---

## Detailed Command Documentation

### 1. `viento run`

Boots the local runtime node. Auto-discovers locally installed models via Ollama (`http://localhost:11434/api/tags`), opens an outbound WebSocket connection to the Viento Cloud Gateway, sends a handshake frame, and receives a temporary 1-hour session API key (`vnt_tmp_...`).

Supports 1-command zero-config GPU sharing with `--standalone` and `--tunnel`!

#### Usage:
```bash
viento run [OPTIONS]
```

#### Options:
- `-s, --server TEXT`: Gateway WebSocket URL (e.g. `ws://localhost:8000/ws/runtime` or `wss://<host>/ws/runtime`). Required if not set in config/env.
- `--standalone`: Run in standalone mode: launch in-process gateway + Cloudflare tunnel + edge worker in 1 command.
- `--tunnel [cloudflare]`: Launch managed Cloudflare Quick Tunnel (`*.trycloudflare.com`).
- `--gateway-port INTEGER`: Local port for in-process gateway when running standalone (default: `8000`).
- `--api-key TEXT`: Master consumer API key for public OpenAI endpoint in standalone mode.
- `--auto-install-tunnel`: Automatically download `cloudflared` binary if missing.
- `-b, --backend [ollama|vllm|llamacpp]`: Select inference backend engine (default: `ollama`).
- `-o, --ollama-url TEXT`: Override default Ollama API endpoint (`http://localhost:11434`).
- `--vllm-url TEXT`: Override default vLLM API endpoint (`http://localhost:8000/v1`).
- `--llamacpp-url TEXT`: Override default llama.cpp API endpoint (`http://localhost:8080`).
- `-c, --concurrency INTEGER`: Set maximum concurrent inference jobs (default: `2`).
- `--name, --node-name TEXT`: Custom node identifier.

#### Examples:
```bash
# Standard boot connecting to central gateway
viento run --server ws://localhost:8000/ws/runtime

# 1-command instant GPU sharing to the public internet via Cloudflare Quick Tunnel:
viento run --standalone

# Connect to production gateway with vLLM engine and concurrency 4
viento run --server wss://gateway.example.com/ws/runtime --backend vllm --concurrency 4
```

---

### 2. `viento status`

Displays node status panel showing:
- Current state (`RUNNING`, `BUSY`, `BOOTING`, `RECONNECTING`, `STOPPED`)
- Active Session ID
- Active temporary API Key & remaining TTL (Time-To-Live in minutes/seconds)
- Configured endpoints
- List of registered models
- Cumulative jobs completed and failed
- Total node uptime

#### Usage:
```bash
viento status
```

---

### 3. `viento doctor`

Performs an automated environment diagnostic scan:
1. **Ollama Reachability**: Queries `http://localhost:11434/api/tags` and reports model count.
2. **CPU & RAM**: Measures active CPU load % and available system memory.
3. **GPU Diagnostics**: Detects NVIDIA GPUs, VRAM utilization, and PyNVML driver state.
4. **Cloud Network**: Tests HTTP GET reachability against Viento Cloud `/health`.

#### Usage:
```bash
viento doctor
```

---

### 4. `viento models`

Prints a formatted table of all LLM models currently installed in the local Ollama instance, detailing model name, total file size on disk (GB), model architecture family, quantization level (e.g. `Q4_K_M`), and last modified date.

#### Usage:
```bash
viento models
```

---

### 5. `viento config`

Manage local configuration stored in `~/.viento/config.toml`.

#### Subcommands:

##### View configuration file:
```bash
viento config view
```

##### Read single value:
```bash
viento config get max_concurrency
```

##### Set configuration value:
```bash
viento config set max_concurrency 2
viento config set server_url ws://localhost:8000/ws/runtime
```

---

### 6. `viento pull <model>`

Interacts with local Ollama service to download model weights from the registry while rendering real-time progress bars for each model layer.

#### Usage:
```bash
viento pull <model_name>
```

#### Example:
```bash
viento pull llama3:latest
```

---

### 7. `viento stop`

Gracefully halts the running node by draining active jobs, terminating the running node process (matching its PID), and updating the runtime status to `STOPPED`.

#### Usage:
```bash
viento stop
# or force termination:
viento stop --force
```

---

### 8. `viento serve` (and alias `viento gateway`)

Starts the central Viento Server Gateway and Reverse WebSocket Mesh. Hosts OpenAI-compatible REST endpoints (`/v1/chat/completions`, `/v1/models`, `/v1/embeddings`), Swagger documentation (`/docs`), health probes (`/healthz`), and the reverse WebSocket tunnel hub (`/ws/runtime`).

#### Usage:
```bash
viento serve [OPTIONS]
viento gateway [OPTIONS]
```

#### Options:
- `-h, --host TEXT`: Interface binding (e.g. `127.0.0.1` or `0.0.0.0`, default: `127.0.0.1`).
- `-p, --port INTEGER`: Gateway port number (default: `8000`).
- `--bootstrap-key TEXT`: Worker reverse tunnel bootstrap authentication key (`VIENTO_BOOTSTRAP_KEY`).
- `--api-key, --master-api-key TEXT`: Master consumer Bearer API key for REST endpoints (`VIENTO_API_KEY`).
- `--token-ttl INTEGER`: Ephemeral worker API token TTL in seconds (default: `3600`).
- `--worker-timeout, --heartbeat-timeout FLOAT`: Worker eviction deadline in seconds (default: `45.0`).
- `--job-timeout FLOAT`: Maximum inference execution timeout in seconds (default: `120.0`).
- `--cors-origins TEXT`: Allowed CORS origins (comma-separated or `*` for all, default: `*`).
- `--ssl-keyfile FILE`: Path to SSL private key file for HTTPS/WSS encryption.
- `--ssl-certfile FILE`: Path to SSL certificate file for HTTPS/WSS encryption.
- `--log-level [critical|error|warning|info|debug|trace]`: Logging verbosity level (default: `info`).
- `--log-json`: Output structured JSON logs instead of formatted text.
- `--reload`: Enable auto-reload on code changes (development).
- `--tunnel [cloudflare]`: Launch managed Cloudflare Quick Tunnel (`*.trycloudflare.com`).
- `--auto-install-tunnel`: Automatically download `cloudflared` binary if missing.

#### Examples:
```bash
# Standard local gateway
viento serve --port 8000

# Public gateway via Cloudflare Quick Tunnel:
viento serve --port 8000 --tunnel

# Secure production gateway with authentication:
viento serve --host 0.0.0.0 --port 8000 \
    --api-key "vnt_live_prod_master_key" \
    --bootstrap-key "vnt_boot_cluster_secret"
```

#### Troubleshooting Missing Server Dependencies:
If `fastapi` or `uvicorn` are not installed, `viento serve` displays a prominent Rich diagnostic panel and exits with status 1:
```
Error: Missing optional server dependency 'uvicorn', 'fastapi'.
Please install server dependencies using:
  pip install "viento[server]"
  or: pip install -e ".[server]"
```

---

## File System Locations

- Configuration: `~/.viento/config.toml`
- Runtime Session State: `~/.viento/runtime.json`
- Log Files: `~/.viento/logs/`
