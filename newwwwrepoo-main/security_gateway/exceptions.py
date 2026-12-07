"""Custom security exceptions raised by the LLM Security Gateway."""

from __future__ import annotations

from typing import Any


class SecurityGatewayError(Exception):
    """Base exception for all security policy violations."""

    status_code: int = 400
    error_type: str = "security_policy_violation"
    error_code: str = "security_violation"

    def __init__(
        self,
        message: str,
        *,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details or {}


class SecretLeakError(SecurityGatewayError):
    """Raised when an API key, private key, or high-entropy secret is detected in user input."""

    status_code = 400
    error_type = "secret_leak_detected"
    error_code = "secret_leak_blocked"


class PromptInjectionError(SecurityGatewayError):
    """Raised when user input or RAG context exceeds the injection/jailbreak risk threshold."""

    status_code = 403
    error_type = "prompt_injection_detected"
    error_code = "prompt_injection_blocked"


class ToolValidationError(SecurityGatewayError):
    """Raised when an LLM-proposed tool call fails schema, domain allowlist, or RBAC checks."""

    status_code = 403
    error_type = "tool_validation_failed"
    error_code = "tool_call_rejected"


class CanaryLeakError(SecurityGatewayError):
    """Raised when a system prompt canary token leaks in the LLM completion."""

    status_code = 403
    error_type = "canary_leak_detected"
    error_code = "output_canary_blocked"
