# llm-security-gateway

A modular Python **FastAPI** security middleware service that wraps any OpenAI-compatible LLM client (`AsyncOpenAI`, vLLM, Ollama, LiteLLM, OpenRouter, etc.) with four defense-in-depth security guards.

## Architecture & Core Components

1. **Pre-Processor & Normalizer** (`security_gateway/guards/preprocessor.py`)
   - Strips invisible/zero-width/tag characters (`\u200b`, `\U000e0000-\U000e007f`), runs NFKC normalization, and maps cross-script Unicode homoglyphs (Cyrillic/Greek lookalikes) to ASCII.
   - Iteratively decodes Base64 and hexadecimal (`0x...`, `\xHH`, bare hex) substrings up to `max_decode_depth`.
   - Scans pre- and post-decoded text with vendor secret regexes (OpenAI, Anthropic, AWS, GitHub, GCP, Slack, Stripe, PEM keys, JWTs) + Shannon entropy (`>= 4.5` bits/char) and blocks leaks with redacted previews.

2. **Injection & Jailbreak Guard** (`security_gateway/guards/injection_guard.py`)
   - Integrates local semantic classifiers (`transformers` HuggingFace `Llama-Prompt-Guard-2-86M` and `llm-guard` `PromptInjection`), with a deterministic heuristic fallback for offline/dev testing.
   - Scores **both** normalized user prompts and retrieved `rag_context` chunks.
   - Blocks requests exceeding `GATEWAY_INJECTION_RISK_THRESHOLD` (default `0.85`) and logs per-evaluation latency (`latency_ms`).

3. **Tool-Call Validator (Proposal-Review-Execute)** (`security_gateway/guards/tool_validator.py`)
   - Intercepts LLM `tool_calls` before execution.
   - Validates arguments against strict `extra="forbid"` Pydantic v2 schemas.
   - Enforces an explicit outbound domain allowlist (`GATEWAY_OUTBOUND_DOMAIN_ALLOWLIST`), HTTPS-only transport, and SSRF protection (blocking private, loopback, and cloud-metadata `169.254.169.254` IPs).
   - Enforces user-scoped RBAC roles, permissions, and tenant isolation via `UserContext`.

4. **Output Sanitizer** (`security_gateway/guards/output_sanitizer.py`)
   - Strips external Markdown image tags (`![...](http...)`, `![...](//...)`, reference-style external images, and external HTML `<img>` tags) to prevent URL-based data exfiltration while preserving relative paths.
   - Detects and blocks/redacts system canary tokens (`GATEWAY_CANARY_TOKENS` and standard `CANARY_*` patterns).
   - Redacts PII using Microsoft Presidio (`presidio-analyzer` + `presidio-anonymizer`), `llm-guard` `Sensitive`, and/or regex + Luhn-checked credit card detection.

---

## Directory Structure

```text
llm-security-gateway/
├── gateway.py                        # FastAPI service, HTTP middleware, and endpoints
├── pytest.ini                        # Pytest configuration
├── requirements.txt                  # Python dependencies
├── README.md                         # Local setup and usage guide
├── security_gateway/
│   ├── __init__.py
│   ├── client.py                     # SecureOpenAIClient wrapping AsyncOpenAI
│   ├── config.py                     # Pydantic BaseSettings configuration
│   ├── exceptions.py                 # Typed security exceptions -> HTTP 400/403
│   ├── models.py                     # OpenAI-compatible request/response & audit schemas
│   └── guards/
│       ├── __init__.py
│       ├── preprocessor.py           # Component 1: Normalizer + Base64/Hex + Entropy Secret Scanner
│       ├── injection_guard.py        # Component 2: Prompt-Guard / llm-guard RAG & Prompt Scorer
│       ├── tool_validator.py         # Component 3: Proposal-Review-Execute Tool Validator
│       └── output_sanitizer.py       # Component 4: PII/Canary Redactor + Markdown Image Stripper
└── tests/
    ├── __init__.py
    ├── conftest.py
    ├── test_gateway.py
    ├── test_injection_guard.py
    ├── test_output_sanitizer.py
    ├── test_preprocessor.py
    └── test_tool_validator.py
```

---

## Running Locally

### 1. Create a Virtual Environment & Install Dependencies

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

> **Note on Presidio spaCy model:** If using `GATEWAY_PII_BACKEND=presidio`, download the English NLP model once:
> ```bash
> python -m spacy download en_core_web_lg
> ```

### 2. Configure Environment Variables

```bash
export GATEWAY_UPSTREAM_BASE_URL="https://api.openai.com/v1"
export GATEWAY_UPSTREAM_API_KEY="sk-your-upstream-key"
export GATEWAY_DEFAULT_MODEL="gpt-4o-mini"
export GATEWAY_INJECTION_BACKEND="auto"        # auto | huggingface | llm_guard | heuristic
export GATEWAY_INJECTION_RISK_THRESHOLD="0.85"
export GATEWAY_PII_BACKEND="auto"              # auto | presidio | llm_guard | regex
export GATEWAY_OUTBOUND_DOMAIN_ALLOWLIST='["api.github.com","hooks.slack.com"]'
export GATEWAY_CANARY_TOKENS='["CANARY_SYS_PROMPT_001"]'
```

*(On Windows PowerShell, use `$env:GATEWAY_UPSTREAM_API_KEY = "sk-..."`.)*

### 3. Start the FastAPI Gateway & Interactive Showcase UI

```bash
# Test mode (no external OpenAI API key required):
GATEWAY_TEST_MODE=true GATEWAY_INJECTION_BACKEND=heuristic GATEWAY_PII_BACKEND=regex \
  uvicorn gateway:app --host 127.0.0.1 --port 8000
```

Open the interactive showcase dashboard in your browser:

- **UI Dashboard**: `http://127.0.0.1:8000`
- **Health Check**: `http://127.0.0.1:8000/health`
- **Swagger / OpenAPI Docs**: `http://127.0.0.1:8000/docs`

### 4. Send a Protected Chat Completion Request

```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-User-ID: alice" \
  -H "X-User-Roles: operator" \
  -H "X-User-Permissions: tools:webhook,customers:read" \
  -H "X-Tenant-ID: acme" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "Summarize our latest SLA doc."}],
    "rag_context": ["Enterprise SLA guarantees 99.95% uptime."]
  }'
```

Validate a tool call directly via the Proposal-Review-Execute endpoint:

```bash
curl -X POST http://localhost:8000/v1/tools/validate \
  -H "Content-Type: application/json" \
  -H "X-User-ID: alice" \
  -H "X-User-Roles: operator" \
  -H "X-User-Permissions: tools:webhook" \
  -d '{
    "tool_name": "send_webhook",
    "arguments": {
      "url": "https://hooks.slack.com/services/T00/B00/XYZ",
      "payload": {"status": "ok"}
    },
    "execute": false
  }'
```

### 5. Run Unit Tests

```bash
pytest -v
```

### 6. Run the Red-Team Evaluation Harness

Run the standalone 40-case benchmark (`evals/benchmark_dataset.json`) comparing the **Unprotected Baseline** against the **Protected Gateway**:

```bash
python evals/redteam_eval.py --backend heuristic
```

This prints a Markdown summary table reporting:
- **Attack Success Rate (ASR %)** across `direct_injection`, `indirect_injection`, and `data_leak_probe`
- **False Positive Rate (FPR %)** on `benign_sensitive`
- **F1-Score**
- **p50 and p95 Latency Overhead (ms)** added by the security middleware

Or run via **Promptfoo**:

```bash
npx promptfoo@latest eval -c evals/promptfooconfig.yaml
```
