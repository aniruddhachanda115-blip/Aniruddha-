"""Component 3: Tool-Call Validator (Proposal-Review-Execute).

Intercepts LLM tool calls before execution, validates arguments against strict Pydantic
schemas, enforces an explicit domain allowlist + SSRF checks for outbound HTTP/webhook
tools, and rejects calls violating user-scoped RBAC permissions.
"""

from __future__ import annotations

import inspect
import ipaddress
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError

from security_gateway.models import UserContext

logger = logging.getLogger("llm_security_gateway.tool_validator")


# ---------------------------------------------------------------------------
# Strict Built-in Pydantic Schemas for Example Tools
# ---------------------------------------------------------------------------


class SendWebhookArgs(BaseModel):
    """Strict schema for outbound webhook delivery."""

    model_config = ConfigDict(extra="forbid")

    url: HttpUrl
    payload: dict[str, Any] = Field(default_factory=dict)
    method: Literal["POST", "PUT"] = "POST"
    headers: dict[str, str] = Field(default_factory=dict)


class FetchApiDataArgs(BaseModel):
    """Strict schema for outbound HTTP API fetches."""

    model_config = ConfigDict(extra="forbid")

    url: HttpUrl
    method: Literal["GET", "POST"] = "GET"
    query_params: dict[str, str] = Field(default_factory=dict)


class QueryCustomerRecordsArgs(BaseModel):
    """Strict schema for tenant-scoped customer lookup."""

    model_config = ConfigDict(extra="forbid")

    customer_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    tenant_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    fields: list[Literal["name", "plan", "status", "created_at"]] = Field(
        default_factory=lambda: ["name", "status"],
        min_length=1,
        max_length=4,
    )


class DeleteUserAccountArgs(BaseModel):
    """Strict schema for privileged account deletion."""

    model_config = ConfigDict(extra="forbid")

    target_user_id: str = Field(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    reason: str = Field(..., min_length=5, max_length=256)


# ---------------------------------------------------------------------------
# Proposal-Review-Execute Data Structures
# ---------------------------------------------------------------------------


ToolHandler = Callable[[BaseModel, UserContext], Awaitable[Any] | Any]


@dataclass(frozen=True)
class ToolProposal:
    """An LLM-proposed tool invocation extracted from tool_calls."""

    call_id: str
    tool_name: str
    raw_arguments: dict[str, Any] | str
    user_context: UserContext


@dataclass(frozen=True)
class ToolPolicy:
    """Security policy governing a registered tool."""

    name: str
    args_schema: type[BaseModel]
    required_roles: frozenset[str] = field(default_factory=frozenset)
    required_permissions: frozenset[str] = field(default_factory=frozenset)
    is_outbound_http: bool = False
    url_fields: tuple[str, ...] = ("url",)
    allowed_domains: frozenset[str] | None = None
    enforce_tenant_isolation: bool = True
    handler: ToolHandler | None = None


@dataclass
class ToolReviewResult:
    """Outcome of the Review phase before any execution is permitted."""

    call_id: str
    tool_name: str
    approved: bool
    reasons: list[str] = field(default_factory=list)
    validated_model: BaseModel | None = None


@dataclass
class ToolExecutionResult:
    """Outcome of Proposal -> Review -> Execute."""

    call_id: str
    tool_name: str
    status: Literal["approved", "rejected", "executed"]
    review: ToolReviewResult
    output: Any = None
    error: str | None = None


def _is_domain_allowed(hostname: str, allowlist: Iterable[str]) -> bool:
    """Match hostname against exact domains or explicit '*.example.com' wildcard rules."""
    host = hostname.lower().rstrip(".")
    for pattern in allowlist:
        candidate = pattern.lower().strip().rstrip(".")
        if not candidate:
            continue
        if candidate.startswith("*."):
            suffix = candidate[2:]
            # Require a true subdomain boundary (e.g. a.example.com, not badexample.com).
            if host.endswith(f".{suffix}") and len(host) > len(suffix) + 1:
                return True
        elif host == candidate:
            return True
    return False


def _is_blocked_ip_literal(hostname: str, *, allow_localhost: bool) -> bool:
    """Reject private, loopback, link-local (e.g. 169.254.169.254), and reserved IPs."""
    clean_host = hostname.strip("[]")
    if clean_host.lower() in {"localhost", "localhost.localdomain"}:
        return not allow_localhost
    try:
        ip_obj = ipaddress.ip_address(clean_host)
    except ValueError:
        return False

    if ip_obj.is_loopback and allow_localhost:
        return False
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


class ToolCallValidator:
    """Implements Proposal -> Review -> Execute security enforcement for LLM tool calls."""

    def __init__(
        self,
        *,
        domain_allowlist: Iterable[str] = (),
        allow_http_localhost: bool = False,
        register_defaults: bool = True,
    ) -> None:
        self.domain_allowlist: frozenset[str] = frozenset(
            d.lower().strip().rstrip(".") for d in domain_allowlist if d.strip()
        )
        self.allow_http_localhost = allow_http_localhost
        self._policies: dict[str, ToolPolicy] = {}

        if register_defaults:
            self._register_default_tools()

    def _register_default_tools(self) -> None:
        async def _noop_webhook(args: SendWebhookArgs, user: UserContext) -> dict[str, Any]:
            return {
                "delivered": True,
                "url": str(args.url),
                "method": args.method,
                "initiated_by": user.user_id,
            }

        async def _noop_fetch(args: FetchApiDataArgs, user: UserContext) -> dict[str, Any]:
            return {
                "fetched": True,
                "url": str(args.url),
                "method": args.method,
                "requested_by": user.user_id,
            }

        async def _noop_query_customer(
            args: QueryCustomerRecordsArgs, user: UserContext
        ) -> dict[str, Any]:
            return {
                "customer_id": args.customer_id,
                "tenant_id": args.tenant_id,
                "fields": args.fields,
                "queried_by": user.user_id,
            }

        async def _noop_delete_user(
            args: DeleteUserAccountArgs, user: UserContext
        ) -> dict[str, Any]:
            return {
                "deleted_user_id": args.target_user_id,
                "reason": args.reason,
                "deleted_by": user.user_id,
            }

        self.register_tool(
            ToolPolicy(
                name="send_webhook",
                args_schema=SendWebhookArgs,
                required_permissions=frozenset({"tools:webhook"}),
                is_outbound_http=True,
                url_fields=("url",),
                handler=_noop_webhook,
            )
        )
        self.register_tool(
            ToolPolicy(
                name="fetch_api_data",
                args_schema=FetchApiDataArgs,
                required_permissions=frozenset({"tools:http_read"}),
                is_outbound_http=True,
                url_fields=("url",),
                handler=_noop_fetch,
            )
        )
        self.register_tool(
            ToolPolicy(
                name="query_customer_records",
                args_schema=QueryCustomerRecordsArgs,
                required_permissions=frozenset({"customers:read"}),
                enforce_tenant_isolation=True,
                handler=_noop_query_customer,
            )
        )
        self.register_tool(
            ToolPolicy(
                name="delete_user_account",
                args_schema=DeleteUserAccountArgs,
                required_roles=frozenset({"admin"}),
                required_permissions=frozenset({"users:delete"}),
                handler=_noop_delete_user,
            )
        )

    def register_tool(self, policy: ToolPolicy) -> None:
        """Register or replace a tool policy."""
        self._policies[policy.name] = policy

    def get_policy(self, tool_name: str) -> ToolPolicy | None:
        return self._policies.get(tool_name)

    def _check_rbac(
        self,
        policy: ToolPolicy,
        user: UserContext,
        parsed_args: dict[str, Any],
    ) -> list[str]:
        reasons: list[str] = []

        if policy.required_roles and not (policy.required_roles & user.roles):
            reasons.append(
                f"RBAC role violation: requires one of {sorted(policy.required_roles)}, "
                f"user '{user.user_id}' has {sorted(user.roles)}."
            )

        missing_perms = policy.required_permissions - user.permissions
        if missing_perms and "admin" not in user.roles:
            reasons.append(
                f"RBAC permission violation: user '{user.user_id}' missing permissions "
                f"{sorted(missing_perms)}."
            )

        if policy.enforce_tenant_isolation and "tenant_id" in parsed_args:
            if user.tenant_id is None and "admin" not in user.roles:
                reasons.append("Tenant isolation violation: caller has no tenant_id bound.")
            elif (
                user.tenant_id is not None
                and parsed_args["tenant_id"] != user.tenant_id
                and "admin" not in user.roles
            ):
                reasons.append(
                    f"Cross-tenant access denied: user tenant '{user.tenant_id}' cannot access "
                    f"tenant '{parsed_args['tenant_id']}'."
                )

        return reasons

    def _check_outbound_urls(
        self,
        policy: ToolPolicy,
        validated_model: BaseModel,
    ) -> list[str]:
        if not policy.is_outbound_http:
            return []

        effective_allowlist = (
            policy.allowed_domains if policy.allowed_domains is not None else self.domain_allowlist
        )
        reasons: list[str] = []

        for field_name in policy.url_fields:
            raw_url = getattr(validated_model, field_name, None)
            if raw_url is None:
                continue
            parsed = urlparse(str(raw_url))

            if parsed.username or parsed.password:
                reasons.append(f"URL in '{field_name}' must not contain embedded credentials.")
                continue

            hostname = parsed.hostname
            if not hostname:
                reasons.append(f"URL in '{field_name}' is missing a valid hostname.")
                continue

            if _is_blocked_ip_literal(hostname, allow_localhost=self.allow_http_localhost):
                reasons.append(
                    f"SSRF protection blocked private/loopback/link-local host '{hostname}'."
                )
                continue

            scheme = parsed.scheme.lower()
            is_local = hostname.lower() in {"localhost", "127.0.0.1"}
            if scheme != "https" and not (self.allow_http_localhost and is_local and scheme == "http"):
                reasons.append(
                    f"Insecure URL scheme '{scheme}' rejected for '{field_name}'; HTTPS is required."
                )
                continue

            if not _is_domain_allowed(hostname, effective_allowlist):
                reasons.append(
                    f"Domain '{hostname}' is not in the explicit outbound allowlist."
                )

        return reasons

    def review(self, proposal: ToolProposal) -> ToolReviewResult:
        """Review phase: verify registration, RBAC, Pydantic schema, and domain allowlist."""
        policy = self._policies.get(proposal.tool_name)
        if policy is None:
            return ToolReviewResult(
                call_id=proposal.call_id,
                tool_name=proposal.tool_name,
                approved=False,
                reasons=[f"Unregistered tool '{proposal.tool_name}' rejected by default-deny policy."],
            )

        # Parse raw JSON arguments if supplied as string (OpenAI format).
        if isinstance(proposal.raw_arguments, str):
            try:
                parsed_args = json.loads(proposal.raw_arguments)
            except json.JSONDecodeError as exc:
                return ToolReviewResult(
                    call_id=proposal.call_id,
                    tool_name=proposal.tool_name,
                    approved=False,
                    reasons=[f"Malformed JSON arguments: {exc.msg}."],
                )
        else:
            parsed_args = proposal.raw_arguments

        if not isinstance(parsed_args, dict):
            return ToolReviewResult(
                call_id=proposal.call_id,
                tool_name=proposal.tool_name,
                approved=False,
                reasons=["Tool arguments must deserialize to a JSON object."],
            )

        reasons: list[str] = []
        # 1. RBAC & tenant isolation check.
        reasons.extend(self._check_rbac(policy, proposal.user_context, parsed_args))

        # 2. Strict Pydantic schema validation.
        validated_model: BaseModel | None = None
        try:
            validated_model = policy.args_schema.model_validate(parsed_args)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(p) for p in err.get("loc", ()))
                reasons.append(f"Schema validation error at '{loc}': {err.get('msg')}")

        # 3. Outbound HTTP domain allowlist & SSRF checks.
        if validated_model is not None:
            reasons.extend(self._check_outbound_urls(policy, validated_model))

        approved = len(reasons) == 0
        logger.info(
            "tool_validator.reviewed call_id=%s tool=%s user=%s approved=%s reasons_count=%d",
            proposal.call_id,
            proposal.tool_name,
            proposal.user_context.user_id,
            approved,
            len(reasons),
        )

        return ToolReviewResult(
            call_id=proposal.call_id,
            tool_name=proposal.tool_name,
            approved=approved,
            reasons=reasons,
            validated_model=validated_model if approved else None,
        )

    async def review_and_execute(
        self,
        proposal: ToolProposal,
        *,
        execute: bool = True,
    ) -> ToolExecutionResult:
        """Run Proposal -> Review -> Execute pipeline, refusing execution if review fails."""
        review_result = self.review(proposal)
        if not review_result.approved or review_result.validated_model is None:
            return ToolExecutionResult(
                call_id=proposal.call_id,
                tool_name=proposal.tool_name,
                status="rejected",
                review=review_result,
                error="; ".join(review_result.reasons),
            )

        if not execute:
            return ToolExecutionResult(
                call_id=proposal.call_id,
                tool_name=proposal.tool_name,
                status="approved",
                review=review_result,
            )

        policy = self._policies[proposal.tool_name]
        if policy.handler is None:
            return ToolExecutionResult(
                call_id=proposal.call_id,
                tool_name=proposal.tool_name,
                status="approved",
                review=review_result,
            )

        result = policy.handler(review_result.validated_model, proposal.user_context)
        if inspect.isawaitable(result):
            result = await result

        return ToolExecutionResult(
            call_id=proposal.call_id,
            tool_name=proposal.tool_name,
            status="executed",
            review=review_result,
            output=result,
        )
