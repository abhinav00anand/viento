# 🚀 How to Run Viento & Viento SDK: Complete Step-by-Step Guide

Welcome to the operator and execution guide for **Viento & Viento**. This document explains exactly what to run and how to run each component, step by step.

---

## 🌐 Mesh Network Gateway Endpoints

Viento connects to a Viento Gateway (self-hosted or dedicated instance):

| Component | Default Local / Gateway URL | Purpose |
| :--- | :--- | :--- |
| **OpenAI Chat Endpoint** | `POST http://localhost:8000/v1/chat/completions` | Direct HTTP / cURL chat completion endpoint |
| **SDK Base URL** | `http://localhost:8000/v1` | `base_url` for OpenAI Python/Node SDKs |
| **Models Discovery** | `GET http://localhost:8000/v1/models` | List active models across all connected mesh nodes |
| **Interactive Docs** | `http://localhost:8000/docs` | Swagger UI for exploring and testing API endpoints |
| **Health Probe** | `http://localhost:8000/healthz` | Cluster status & count of connected runtime nodes |
| **WebSocket Mesh Tunnel** | `ws://localhost:8000/ws/runtime` | Endpoint that local & cloud GPU worker nodes connect to |

---

## ⚡ Step 0: Starting the Gateway or Instant GPU Sharing

Viento provides two production modes to fit your workflow:

### Mode 1: Instant 1-Command GPU Sharing (`viento run --standalone` or `--tunnel`)
Share your local GPU instantly with teammates or apps across the internet with zero server setup:
```bash
# 1. Install Viento with server dependencies
pip install -e ".[server]"

# 2. Boot in-process gateway + Cloudflare Quick Tunnel + edge worker in 1 command
viento run --standalone
# or shortcut:
viento run --tunnel
```
Viento will:
- Spin up an in-process gateway and auto-generate a secure API key (`vnt_live_<hex>`)
- Automatically launch a managed Cloudflare Quick Tunnel (`https://<subdomain>.trycloudflare.com`)
- Connect your local GPU worker to the mesh and output ready-to-use cURL / OpenAI API commands

---

### Mode 2: Dedicated Central Gateway (`viento serve` / `viento gateway`)
Run a central control plane server for multiple edge GPU workers:
```bash
# Start local gateway (default: 127.0.0.1:8000)
viento serve --port 8000

# Start gateway with public Cloudflare Quick Tunnel:
viento serve --port 8000 --tunnel

# Start production gateway with master API key and bootstrap authentication:
viento serve \
    --host 0.0.0.0 \
    --port 8000 \
    --api-key "vnt_live_prod_master_key" \
    --bootstrap-key "vnt_boot_cluster_secret"
```

---

## ⚡ Step 1: Install Viento SDK
```bash
# Clone the repository
git clone https://github.com/abhinav00anand/viento.git
cd viento

# Install the lightweight worker SDK:
pip install -e .

# Or install with server gateway capabilities:
pip install -e ".[server]"
```

Verify installation:
```bash
viento --help
```

---

### Step 2: Start Your Local Inference Engine

Viento's lightweight architecture works with any existing inference engine:

#### Option A: Ollama (Easiest for Local Workstations & Laptops)
1. Install from [ollama.ai](https://ollama.ai) and start:
   ```bash
   ollama serve
   ```
2. Pull your favorite model:
   ```bash
   ollama pull llama3:latest
   # or small models for fast testing:
   ollama pull phi3:mini
   ollama pull qwen2.5:0.5b
   ```

#### Option B: vLLM (High Throughput for NVIDIA GPUs)
```bash
pip install vllm
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen2.5-0.5B-Instruct \
    --port 8000 \
    --dtype float16
```

#### Option C: llama.cpp Server
```bash
./llama-server -m models/llama-3-8b-instruct.Q4_K_M.gguf --port 8080
```

---

### Step 3: Run the Edge Worker Node

Connect your node to the gateway mesh (e.g. `http://localhost:8000` or your remote gateway):

```bash
# Export the cluster bootstrap key (contact cluster admin or use your configured secret)
export VIENTO_BOOTSTRAP_KEY=<your-bootstrap-key>

# Connect to the gateway (or use VIENTO_SERVER_URL)
viento run --server ws://localhost:8000/ws/runtime
```

*(On Windows PowerShell)*:
```powershell
$env:VIENTO_BOOTSTRAP_KEY="<your-bootstrap-key>"
viento run --server ws://localhost:8000/ws/runtime
```

Upon connection, Viento discovers your local models and prints your session banner:
```text
╔══════════════════════════════════════════════════════════════╗
║               ⚡  VIENTO NODE AUTHENTICATED  ⚡              ║
╠══════════════════════════════════════════════════════════════╣
║  Session ID  : vnt_sess_7a3d12c8                            ║
║  API Key     : vnt_tmp_9e8f1b2c4d5a... (1-hour TTL)         ║
║  Models      : llama3:latest, qwen2.5:0.5b                  ║
║  Gateway     : ws://localhost:8000/ws/runtime                ║
║  Status      : 🟢 Online — ready for streaming inference    ║
╚══════════════════════════════════════════════════════════════╝
```

---

## 📡 Querying the Live Mesh (OpenAI Compatible)

Once your worker is connected, anyone with your session key (or cluster API key) can send inference queries through `http://localhost:8000/v1`:

### 1. Python OpenAI SDK
```python
from openai import OpenAI

# Point client directly to the Viento gateway
client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="vnt_tmp_YOUR_SESSION_KEY"  # Or your cluster API key
)

# Stream tokens in real-time
stream = client.chat.completions.create(
    model="llama3:latest",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."}
        {"role": "user", "content": "Explain quantum computing in 2 sentences."}
    ],
    stream=True,
    temperature=0.7
)

for chunk in stream:
    token = chunk.choices[0].delta.content
    if token:
        print(token, end="", flush=True)
print()
```

### 2. cURL (Streaming Server-Sent Events)
```bash
curl -N http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer vnt_tmp_YOUR_SESSION_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama3:latest",
    "messages": [
      {"role": "user", "content": "Why is the sky blue?"}
    ],
    "stream": true
  }'
```

### 3. List Available Models Across the Mesh
```bash
curl http://localhost:8000/v1/models \
  -H "Authorization: Bearer vnt_tmp_YOUR_SESSION_KEY"
```

---

## ☁️ Running on Cloud GPUs (Lightning AI / Kaggle / Colab)

You can run worker nodes on free or low-cost cloud GPUs in just a few minutes.

### ⚡ Lightning AI (NVIDIA Tesla T4 / L4)

1. Save your credentials in `~/.lightning/credentials.json`:
   ```json
   {
     "auth_token": "sk-lit-YOUR_KEY",
     "user_id": "YOUR_USER_ID"
   }
   ```

2. Run the automated deployment script:
   ```bash
   python scripts/run_gpu_inference_benchmark.py
   ```

3. Or launch manually from inside your Lightning Studio terminal:
   ```bash
   git clone https://github.com/abhinav00anand/viento.git
   cd viento
   pip install -e .
   export VIENTO_BOOTSTRAP_KEY=<your-bootstrap-key>
   viento run --server ws://localhost:8000/ws/runtime
   ```

### 📓 Kaggle Notebook (Free 2x Tesla T4 GPUs)
In a Kaggle Python notebook with GPU enabled:
```python
!git clone https://github.com/abhinav00anand/viento.git
%cd viento
!pip install -q -e .

# Launch background node
import subprocess
import os

env = os.environ.copy()
env["VIENTO_BOOTSTRAP_KEY"] = "<your-bootstrap-key>"

proc = subprocess.Popen(
    ["viento", "run", "--server", "ws://localhost:8000/ws/runtime"],
    env=env
)
print("Viento worker launched on Kaggle GPU!")
```

---

## 🏢 Cloud Gateway Connectivity & Custom Relays

Viento edge nodes and OpenAI client applications connect to a Viento Gateway hosted locally (`http://localhost:8000`) or at your dedicated gateway host.

If you point nodes to a private enterprise relay or custom cluster:

```bash
# Configure custom cluster endpoint
export VIENTO_SERVER_URL=wss://your-gateway.example.com/ws/runtime
export VIENTO_BOOTSTRAP_KEY=<your-bootstrap-key>

# Run edge node against your custom gateway
viento run --server wss://your-gateway.example.com/ws/runtime
```

---

## 🧪 Running Diagnostic Tools & Test Suites

### Health Diagnostics
Check local environment and inference engine connectivity:
```bash
viento doctor
```

### Check Hardware & Mesh Status
```bash
viento status
```

### Run Unit & Integration Test Suites
```bash
# Full test suite (82/82 passing)
pytest tests/ -v
```

### Run Advanced Concurrency Stress Tests & Benchmarks
```bash
# Concurrency stress tests
pytest tests/test_concurrency_stress.py -v

# Generate benchmark visual report (saved to test_results/)
python scripts/run_stress_benchmark_suite.py
```

---

## 🛠️ CLI Reference Table (`viento`)

| Command | Arguments | Description |
| :--- | :--- | :--- |
| `viento run` | `--server <url>` | Connects node to WebSocket gateway and listens for jobs |
| `viento run` | `--standalone` | 1-command GPU sharing: in-process gateway + tunnel + edge worker |
| `viento run` | `--tunnel [cloudflare]` | Shortcut to enable public Cloudflare Quick Tunnel (*.trycloudflare.com) |
| `viento run` | `-b, --backend <ollama\|vllm\|llamacpp>` | Specifies inference backend (default: `ollama`) |
| `viento run` | `--ollama-url <url>` | Custom Ollama endpoint URL (default: `http://localhost:11434`) |
| `viento run` | `--vllm-url <url>` | Custom vLLM endpoint URL (default: `http://localhost:8000/v1`) |
| `viento run` | `--llamacpp-url <url>` | Custom llama.cpp endpoint URL (default: `http://localhost:8080`) |
| `viento run` | `-c, --concurrency <N>` | Maximum parallel generation jobs (default: 2) |
| `viento run` | `--name <name>` | Custom node identifier |
| `viento serve` | `-h, --host <ip>`, `-p, --port <port>` | Starts the Viento Central Gateway server (default: 127.0.0.1:8000) |
| `viento serve` | `--tunnel [cloudflare]` | Exposes gateway to public internet via Cloudflare Quick Tunnel |
| `viento serve` | `--api-key <key>`, `--bootstrap-key <key>` | Sets Master REST API key and worker bootstrap secret |
| `viento serve` | `--token-ttl <secs>`, `--worker-timeout <secs>` | Configures ephemeral token TTL and worker eviction deadline |
| `viento serve` | `--ssl-keyfile <key>`, `--ssl-certfile <cert>` | Enables HTTPS / WSS SSL encryption |
| `viento serve` | `--reload` | Auto-reloads server on code changes (development) |
| `viento gateway` | `[options]` | Complete alias for `viento serve` |
| `viento stop` | `[--force]` | Drains jobs, terminates running node process, and resets status |
| `viento doctor` | None | Validates backend reachability and model availability |
| `viento models` | None | Discovers and prints all locally loaded models |
| `viento status` | None | Displays CPU, RAM, and GPU telemetry |
| `viento config` | `get/set/list` | Inspects or modifies persistent configuration |
