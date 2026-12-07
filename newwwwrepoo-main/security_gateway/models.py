"""Pydantic models for OpenAI-compatible traffic and security audit artifacts."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class UserContext(BaseModel):
    """Authenticated caller identity and RBAC attributes."""

    model_config = ConfigDict(extra="forbid")

    user_id: str = Field(default="anonymous", min_length=1)
    roles: set[str] = Field(default_factory=lambda: {"viewer"})
    permissions: set[str] = Field(default_factory=set)
    tenant_id: str | None = Field(default=None)


class ChatMessage(BaseModel):
    """OpenAI-compatible chat message."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    name: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request with optional RAG context."""

    model_config = ConfigDict(extra="allow")

    model: str | None = None
    messages: list[ChatMessage] = Field(..., min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    max_tokens: int | None = Field(default=None, gt=0)
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    rag_context: list[str] = Field(
        default_factory=list,
        description="Retrieved RAG chunks scored by the Injection Guard before LLM inference.",
    )

    def to_upstream_payload(self, default_model: str) -> dict[str, Any]:
        """Serialize request for the upstream OpenAI-compatible endpoint without gateway-only fields."""
        payload = self.model_dump(exclude={"rag_context"}, exclude_none=True)
        payload["model"] = self.model or default_model
        return payload


class ToolValidationAudit(BaseModel):
    """Summary of a single tool-call review/execution decision."""

    call_id: str
    tool_name: str
    approved: bool
    status: Literal["approved", "rejected", "executed"]
    reasons: list[str] = Field(default_factory=list)
    validated_arguments: dict[str, Any] | None = None
    execution_output: Any = None


class SecurityAuditMetadata(BaseModel):
    """Structured security telemetry attached to gateway responses."""

    request_id: str
    decoded_segments_count: int = 0
    homoglyphs_normalized_count: int = 0
    injection_max_score: float = 0.0
    injection_latency_ms: float = 0.0
    tool_validations: list[ToolValidationAudit] = Field(default_factory=list)
    pii_redactions_count: int = 0
    stripped_images_count: int = 0
    canary_leaks_count: int = 0


class GatewayErrorDetail(BaseModel):
    """OpenAI-compatible error payload."""

    message: str
    type: str
    code: str
    details: dict[str, Any] = Field(default_factory=dict)


class GatewayErrorResponse(BaseModel):
    """Envelope for HTTP error responses."""

    error: GatewayErrorDetail


class GatewayChatResponse(BaseModel):
    """OpenAI-compatible response augmented with security gateway metadata."""

    model_config = ConfigDict(extra="allow")

    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: list[dict[str, Any]]
    usage: dict[str, Any] | None = None
    security_audit: SecurityAuditMetadata | None = None
