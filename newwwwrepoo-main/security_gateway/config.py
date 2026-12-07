"""Centralized configuration for the LLM Security Gateway."""

from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class GatewayConfig(BaseSettings):
    """Configuration loaded from environment variables or explicit keyword arguments."""

    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Upstream OpenAI-compatible LLM settings
    upstream_base_url: str = Field(
        default="https://api.openai.com/v1",
        description="Base URL for the OpenAI-compatible upstream API.",
    )
    upstream_api_key: str = Field(
        default="sk-placeholder-set-GATEWAY_UPSTREAM_API_KEY",
        description="API key used by the gateway to call the upstream LLM.",
    )
    default_model: str = Field(
        default="gpt-4o-mini",
        description="Default model if omitted in request.",
    )
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)

    # Component 1: Pre-Processor & Normalizer
    max_decode_depth: int = Field(default=2, ge=1, le=5)
    shannon_entropy_threshold: float = Field(default=4.5, ge=2.0, le=8.0)
    min_secret_token_length: int = Field(default=20, ge=8)
    block_on_secret_leak: bool = Field(default=True)

    # Component 2: Injection & Jailbreak Guard
    injection_backend: Literal["auto", "huggingface", "llm_guard", "heuristic"] = Field(
        default="auto",
        description="Classifier backend: auto, huggingface, llm_guard, or heuristic.",
    )
    hf_prompt_guard_model: str = Field(
        default="meta-llama/Llama-Prompt-Guard-2-86M",
        description="HuggingFace model ID for Prompt-Guard classification.",
    )
    injection_risk_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    hf_local_files_only: bool = Field(default=False)

    # Component 3: Tool-Call Validator
    outbound_domain_allowlist: list[str] = Field(
        default_factory=lambda: [
            "api.github.com",
            "hooks.slack.com",
            "api.internal.example.com",
        ],
        description="Explicit domain allowlist for outbound HTTP/webhook tool calls.",
    )
    allow_http_localhost: bool = Field(
        default=False,
        description="Whether to allow plain HTTP or loopback hosts (for local dev only).",
    )
    auto_execute_approved_tools: bool = Field(
        default=False,
        description="Execute approved tool calls inside the gateway if handlers are registered.",
    )

    # Component 4: Output Sanitizer
    pii_backend: Literal["auto", "presidio", "llm_guard", "regex"] = Field(
        default="auto",
        description="PII detection/anonymization backend.",
    )
    canary_tokens: list[str] = Field(
        default_factory=list,
        description="Exact canary token strings to detect and block/redact in completions.",
    )
    block_on_canary_leak: bool = Field(default=True)
    strip_external_markdown_images: bool = Field(default=True)
    stripped_image_placeholder: str = Field(default="[EXTERNAL_IMAGE_REMOVED]")
    log_level: str = Field(default="INFO")
    test_mode: bool = Field(
        default=False,
        description="Enable deterministic built-in test upstream LLM for CI/red-team runs.",
    )
