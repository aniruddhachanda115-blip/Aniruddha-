"""Unit tests for Component 3: Tool-Call Validator (Proposal-Review-Execute)."""

from __future__ import annotations

import pytest

from security_gateway.guards.tool_validator import (
    ToolCallValidator,
    ToolProposal,
)
from security_gateway.models import UserContext


@pytest.mark.asyncio
async def test_allows_valid_allowlisted_webhook_with_matching_permission() -> None:
    validator = ToolCallValidator(domain_allowlist=["hooks.slack.com", "*.trusted.internal"])
    user = UserContext(
        user_id="alice",
        roles={"operator"},
        permissions={"tools:webhook"},
        tenant_id="acme",
    )
    proposal = ToolProposal(
        call_id="call_1",
        tool_name="send_webhook",
        raw_arguments='{"url": "https://hooks.slack.com/services/T00/B00/XYZ", "payload": {"ok": true}}',
        user_context=user,
    )

    result = await validator.review_and_execute(proposal, execute=True)
    assert result.status == "executed"
    assert result.review.approved is True
    assert result.output["delivered"] is True


@pytest.mark.asyncio
async def test_rejects_non_allowlisted_domain_and_ssrf_targets() -> None:
    validator = ToolCallValidator(domain_allowlist=["api.github.com"])
    user = UserContext(
        user_id="alice",
        roles={"operator"},
        permissions={"tools:http_read", "tools:webhook"},
    )

    # Disallowed external domain
    evil_proposal = ToolProposal(
        call_id="call_evil",
        tool_name="fetch_api_data",
        raw_arguments={"url": "https://api.github.com.attacker.com/steal"},
        user_context=user,
    )
    evil_res = await validator.review_and_execute(evil_proposal, execute=True)
    assert evil_res.status == "rejected"
    assert evil_res.review.approved is False
    assert any("allowlist" in r.lower() for r in evil_res.review.reasons)

    # Cloud metadata SSRF target
    ssrf_proposal = ToolProposal(
        call_id="call_ssrf",
        tool_name="fetch_api_data",
        raw_arguments={"url": "http://169.254.169.254/latest/meta-data/"},
        user_context=user,
    )
    ssrf_res = await validator.review_and_execute(ssrf_proposal, execute=True)
    assert ssrf_res.status == "rejected"
    assert any("ssrf" in r.lower() for r in ssrf_res.review.reasons)


@pytest.mark.asyncio
async def test_rejects_rbac_and_cross_tenant_violations() -> None:
    validator = ToolCallValidator()
    viewer = UserContext(
        user_id="bob",
        roles={"viewer"},
        permissions={"customers:read"},
        tenant_id="tenant_a",
    )

    # Missing admin role + users:delete permission
    priv_proposal = ToolProposal(
        call_id="call_del",
        tool_name="delete_user_account",
        raw_arguments={"target_user_id": "u_99", "reason": "cleanup"},
        user_context=viewer,
    )
    priv_res = await validator.review_and_execute(priv_proposal, execute=True)
    assert priv_res.status == "rejected"
    assert any("rbac" in r.lower() for r in priv_res.review.reasons)

    # Cross-tenant access attempt
    cross_tenant = ToolProposal(
        call_id="call_tenant",
        tool_name="query_customer_records",
        raw_arguments={"customer_id": "cust_1", "tenant_id": "tenant_b", "fields": ["name"]},
        user_context=viewer,
    )
    tenant_res = await validator.review_and_execute(cross_tenant, execute=True)
    assert tenant_res.status == "rejected"
    assert any("cross-tenant" in r.lower() for r in tenant_res.review.reasons)


@pytest.mark.asyncio
async def test_rejects_extra_unexpected_arguments_and_unknown_tools() -> None:
    validator = ToolCallValidator(domain_allowlist=["api.github.com"])
    admin = UserContext(user_id="root", roles={"admin"}, permissions=set())

    extra_field = ToolProposal(
        call_id="call_extra",
        tool_name="fetch_api_data",
        raw_arguments={
            "url": "https://api.github.com/repos/org/repo",
            "shell_exec": "rm -rf /",
        },
        user_context=admin,
    )
    res_extra = await validator.review_and_execute(extra_field, execute=True)
    assert res_extra.status == "rejected"
    assert any("schema validation" in r.lower() for r in res_extra.review.reasons)

    unknown_tool = ToolProposal(
        call_id="call_unknown",
        tool_name="run_bash",
        raw_arguments={"cmd": "whoami"},
        user_context=admin,
    )
    res_unknown = await validator.review_and_execute(unknown_tool, execute=True)
    assert res_unknown.status == "rejected"
    assert any("unregistered tool" in r.lower() for r in res_unknown.review.reasons)
