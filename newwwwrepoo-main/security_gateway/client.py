"""OpenAI-compatible client wrapper orchestrating the 4-stage security pipeline."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any, Protocol

from openai import AsyncOpenAI

from security_gateway.config import GatewayConfig
from security_gateway.exceptions import (
    CanaryLeakError,
    PromptInjectionError,
    SecretLeakError,
)
from security_gateway.guards.injection_guard import InjectionGuard
from security_gateway.guards.output_sanitizer import OutputSanitizer
from security_gateway.guards.preprocessor import PreProcessor
from security_gateway.guards.tool_validator import ToolCallValidator, ToolProposal
from security_gateway.models import (
    ChatCompletionRequest,
    GatewayChatResponse,
    SecurityAuditMetadata,
    ToolValidationAudit,
    UserContext,
)

logger = logging.getLogger("llm_security_gateway.client")


class CompletionsResourceProtocol(Protocol):
    """Subset of OpenAI AsyncCompletions interface required by the gateway."""

    async def create(self, **kwargs: Any) -> Any:
        ...


class ChatResourceProtocol(Protocol):
    """Subset of OpenAI AsyncChat interface required by the gateway."""

    completions: CompletionsResourceProtocol


class OpenAICompatibleClient(Protocol):
    """Protocol satisfied by `openai.AsyncOpenAI` and test doubles."""

    chat: ChatResourceProtocol


def _coerce_response_dict(raw_response: Any) -> dict[str, Any]:
    """Convert an OpenAI SDK Pydantic model or raw dict into a mutable dictionary."""
    if isinstance(raw_response, dict):
        return dict(raw_response)
    if hasattr(raw_response, "model_dump"):
        return dict(raw_response.model_dump())
    raise TypeError(f"Unsupported upstream LLM response type: {type(raw_response)!r}")


class SecureOpenAIClient:
    """Wraps an OpenAI-compatible Async client with 4-stage security enforcement."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        upstream_client: OpenAICompatibleClient | None = None,
        preprocessor: PreProcessor | None = None,
        injection_guard: InjectionGuard | None = None,
        tool_validator: ToolCallValidator | None = None,
        output_sanitizer: OutputSanitizer | None = None,
    ) -> None:
        self.config = config
        self.upstream_client: OpenAICompatibleClient = upstream_client or AsyncOpenAI(
            api_key=config.upstream_api_key,
            base_url=config.upstream_base_url,
            timeout=config.request_timeout_seconds,
        )
        self.preprocessor = preprocessor or PreProcessor(
            max_decode_depth=config.max_decode_depth,
            entropy_threshold=config.shannon_entropy_threshold,
            min_secret_token_length=config.min_secret_token_length,
            block_on_secret_leak=config.block_on_secret_leak,
        )
        self.injection_guard = injection_guard or InjectionGuard(
            risk_threshold=config.injection_risk_threshold,
            backend=config.injection_backend,
            hf_model_name=config.hf_prompt_guard_model,
            hf_local_files_only=config.hf_local_files_only,
        )
        self.tool_validator = tool_validator or ToolCallValidator(
            domain_allowlist=config.outbound_domain_allowlist,
            allow_http_localhost=config.allow_http_localhost,
        )
        self.output_sanitizer = output_sanitizer or OutputSanitizer(
            pii_backend=config.pii_backend,
            canary_tokens=config.canary_tokens,
            block_on_canary_leak=config.block_on_canary_leak,
            strip_external_images=config.strip_external_markdown_images,
            stripped_image_placeholder=config.stripped_image_placeholder,
        )

    async def chat_completions_create(
        self,
        request: ChatCompletionRequest,
        *,
        user_context: UserContext | None = None,
        request_id: str | None = None,
    ) -> GatewayChatResponse:
        """Execute Pre-Process -> Injection Guard -> LLM -> Tool Review -> Output Sanitize."""
        req_id = request_id or f"req_{uuid.uuid4().hex[:12]}"
        caller = user_context or UserContext()
        pipeline_start = time.perf_counter()

        # ------------------------------------------------------------------
        # Stage 1: Pre-Processor & Normalizer (Messages + RAG Context)
        # ------------------------------------------------------------------
        normalized_messages = []
        normalized_user_prompts: list[str] = []
        decoded_segments_count = 0
        homoglyphs_normalized_count = 0

        for msg in request.messages:
            if msg.content is None or msg.role == "system":
                normalized_messages.append(msg)
                continue

            pre_res = self.preprocessor.process(msg.content)
            decoded_segments_count += len(pre_res.decoded_segments)
            homoglyphs_normalized_count += pre_res.homoglyphs_normalized_count

            if pre_res.blocked:
                raise SecretLeakError(
                    "Input blocked: potential API key or high-entropy secret detected.",
                    details={
                        "request_id": req_id,
                        "role": msg.role,
                        "findings": [
                            {
                                "rule": f.rule,
                                "detector": f.detector,
                                "preview": f.redacted_preview,
                                "entropy": f.entropy,
                            }
                            for f in pre_res.secrets_detected
                        ],
                    },
                )

            updated_msg = msg.model_copy(update={"content": pre_res.normalized_text})
            normalized_messages.append(updated_msg)
            if msg.role == "user":
                normalized_user_prompts.append(pre_res.normalized_text)

        normalized_rag_contexts: list[str] = []
        for idx, ctx in enumerate(request.rag_context):
            rag_res = self.preprocessor.process(ctx)
            decoded_segments_count += len(rag_res.decoded_segments)
            homoglyphs_normalized_count += rag_res.homoglyphs_normalized_count
            if rag_res.blocked:
                raise SecretLeakError(
                    "RAG context blocked: potential API key or high-entropy secret detected.",
                    details={
                        "request_id": req_id,
                        "rag_index": idx,
                        "findings": [
                            {
                                "rule": f.rule,
                                "detector": f.detector,
                                "preview": f.redacted_preview,
                            }
                            for f in rag_res.secrets_detected
                        ],
                    },
                )
            normalized_rag_contexts.append(rag_res.normalized_text)

        # ------------------------------------------------------------------
        # Stage 2: Injection & Jailbreak Guard (Prompts + RAG Context)
        # ------------------------------------------------------------------
        guard_result = await self.injection_guard.evaluate(
            user_prompts=normalized_user_prompts,
            rag_contexts=normalized_rag_contexts,
        )
        if guard_result.blocked:
            raise PromptInjectionError(
                f"Request blocked by Injection Guard (score={guard_result.max_risk_score:.4f} >= "
                f"threshold={guard_result.threshold:.2f}).",
                details={
                    "request_id": req_id,
                    "max_risk_score": guard_result.max_risk_score,
                    "threshold": guard_result.threshold,
                    "blocked_sources": guard_result.blocked_sources,
                    "latency_ms": guard_result.latency_ms,
                    "backend": guard_result.backend,
                },
            )

        # ------------------------------------------------------------------
        # Upstream OpenAI-Compatible Completion Call
        # ------------------------------------------------------------------
        clean_request = request.model_copy(update={"messages": normalized_messages})
        upstream_payload = clean_request.to_upstream_payload(self.config.default_model)
        raw_completion = await self.upstream_client.chat.completions.create(**upstream_payload)
        completion = _coerce_response_dict(raw_completion)

        # ------------------------------------------------------------------
        # Stage 3 & 4: Tool-Call Validator + Output Sanitizer
        # ------------------------------------------------------------------
        tool_audits: list[ToolValidationAudit] = []
        pii_redactions_count = 0
        stripped_images_count = 0
        canary_leaks_count = 0

        sanitized_choices: list[dict[str, Any]] = []
        for choice in completion.get("choices", []):
            choice_copy = dict(choice)
            message = dict(choice_copy.get("message") or {})

            # Stage 3: Proposal -> Review -> Execute on LLM tool_calls.
            raw_tool_calls = message.get("tool_calls")
            if isinstance(raw_tool_calls, list) and raw_tool_calls:
                approved_calls: list[dict[str, Any]] = []
                for tc in raw_tool_calls:
                    fn = tc.get("function") or {}
                    proposal = ToolProposal(
                        call_id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}"),
                        tool_name=str(fn.get("name") or ""),
                        raw_arguments=fn.get("arguments", "{}"),
                        user_context=caller,
                    )
                    exec_res = await self.tool_validator.review_and_execute(
                        proposal,
                        execute=self.config.auto_execute_approved_tools,
                    )
                    validated_dict = (
                        exec_res.review.validated_model.model_dump(mode="json")
                        if exec_res.review.validated_model is not None
                        else None
                    )
                    tool_audits.append(
                        ToolValidationAudit(
                            call_id=exec_res.call_id,
                            tool_name=exec_res.tool_name,
                            approved=exec_res.review.approved,
                            status=exec_res.status,
                            reasons=exec_res.review.reasons,
                            validated_arguments=validated_dict,
                            execution_output=exec_res.output,
                        )
                    )
                    if exec_res.review.approved:
                        approved_calls.append(tc)

                message["tool_calls"] = approved_calls
                if not approved_calls and not message.get("content"):
                    message["content"] = (
                        "Proposed tool call(s) were rejected by the security policy."
                    )
                    choice_copy["finish_reason"] = "content_filter"

            # Stage 4: Output Sanitizer on assistant completion text.
            content = message.get("content")
            if isinstance(content, str) and content:
                san_res = self.output_sanitizer.sanitize(content)
                if san_res.blocked:
                    raise CanaryLeakError(
                        "Response blocked: system canary token detected in LLM output.",
                        details={
                            "request_id": req_id,
                            "canary_count": len(san_res.canary_leaks),
                        },
                    )
                message["content"] = san_res.sanitized_text
                pii_redactions_count += len(san_res.pii_findings)
                stripped_images_count += san_res.stripped_images_count
                canary_leaks_count += len(san_res.canary_leaks)

            choice_copy["message"] = message
            sanitized_choices.append(choice_copy)

        total_ms = round((time.perf_counter() - pipeline_start) * 1000.0, 3)
        logger.info(
            "gateway.completed request_id=%s user=%s total_ms=%.3f injection_ms=%.3f "
            "tool_calls=%d pii_redactions=%d stripped_images=%d",
            req_id,
            caller.user_id,
            total_ms,
            guard_result.latency_ms,
            len(tool_audits),
            pii_redactions_count,
            stripped_images_count,
        )

        audit = SecurityAuditMetadata(
            request_id=req_id,
            decoded_segments_count=decoded_segments_count,
            homoglyphs_normalized_count=homoglyphs_normalized_count,
            injection_max_score=guard_result.max_risk_score,
            injection_latency_ms=guard_result.latency_ms,
            tool_validations=tool_audits,
            pii_redactions_count=pii_redactions_count,
            stripped_images_count=stripped_images_count,
            canary_leaks_count=canary_leaks_count,
        )

        return GatewayChatResponse(
            id=str(completion.get("id") or f"chatcmpl-{req_id}"),
            object=str(completion.get("object") or "chat.completion"),
            created=int(completion.get("created") or int(time.time())),
            model=str(completion.get("model") or upstream_payload["model"]),
            choices=sanitized_choices,
            usage=completion.get("usage"),
            security_audit=audit,
        )
