"""Client contract tests — fully offline; the Gate is stubbed at the
HTTP layer (httpx MockTransport), in the real wire shapes."""

from __future__ import annotations

import pytest

from runledge_openai_agents.client import (
    Allowed,
    Blocked,
    GateCheckInput,
    GateClient,
    GateUnavailableError,
    PendingApproval,
    Shaped,
    SyncGateClient,
    parse_gate_verdict,
    reason_from_checks,
    GateCheck,
)

from helpers import RECORD_ID, GateStub, run, verdict_body

CHECK = GateCheckInput(
    agent="openai-agents",
    action_type="tool.shell",
    target_system="agent tools",
    summary="shell {\"command\": \"ls\"}",
    metadata={"tool_name": "shell"},
)


def async_client(stub: GateStub) -> GateClient:
    return GateClient(
        base_url="https://runledge.com",
        api_key="test-key",
        transport=stub.transport(),
    )


def sync_client(stub: GateStub) -> SyncGateClient:
    return SyncGateClient(
        base_url="https://runledge.com",
        api_key="test-key",
        transport=stub.transport(),
    )


def test_preflight_request_shape_is_nested_action():
    stub = GateStub()
    run(async_client(stub).check(CHECK))
    bodies = stub.bodies_for("/preflight")
    assert len(bodies) == 1
    body = bodies[0]
    assert set(body.keys()) == {"action"}
    action = body["action"]
    assert action["agent"] == "openai-agents"
    assert action["action_type"] == "tool.shell"
    assert action["target_system"] == "agent tools"
    assert action["metadata"]["summary"] == CHECK.summary
    assert action["metadata"]["tool_name"] == "shell"
    # No open_approval field exists on REST preflight.
    assert "open_approval" not in body and "open_approval" not in action


def test_authorization_header_sent():
    stub = GateStub()
    run(async_client(stub).check(CHECK))
    headers = stub.requests[0][2]
    assert headers.get("authorization") == "Bearer test-key"


def test_metadata_strings_truncated_at_500():
    stub = GateStub()
    long_check = GateCheckInput(
        agent="a", action_type="t", target_system="s", summary="x" * 900
    )
    run(async_client(stub).check(long_check))
    summary = stub.bodies_for("/preflight")[0]["action"]["metadata"]["summary"]
    assert len(summary) == 500


def test_allowed_verdict():
    verdict = parse_gate_verdict(verdict_body("allowed"))
    assert isinstance(verdict, Allowed)
    assert verdict.decision_record_id == RECORD_ID


def test_shaped_verdict():
    verdict = parse_gate_verdict(verdict_body("shaped"))
    assert isinstance(verdict, Shaped)


def test_blocked_reason_built_from_failed_checks():
    checks = [
        {"name": "Spend cap", "passed": False, "effect": "block", "mode": "enforce"},
        {"name": "Other", "passed": True, "effect": "allow", "mode": "enforce"},
    ]
    verdict = parse_gate_verdict(verdict_body("blocked", checks=checks))
    assert isinstance(verdict, Blocked)
    assert verdict.reason == "Spend cap (block)"


def test_reason_from_checks_empty():
    assert reason_from_checks([GateCheck(name="x", passed=True)]) == "No failed check was reported."


def test_pending_verdict():
    verdict = parse_gate_verdict(verdict_body("pending_approval"))
    assert isinstance(verdict, PendingApproval)
    assert verdict.decision_record_id == RECORD_ID


def test_pending_without_record_id_is_unavailable():
    with pytest.raises(GateUnavailableError):
        parse_gate_verdict(verdict_body("pending_approval", record_id=None))


def test_unknown_decision_is_unavailable():
    with pytest.raises(GateUnavailableError):
        parse_gate_verdict(verdict_body("maybe"))


def test_non_json_response_is_unavailable():
    stub = GateStub(preflight_raw=b"<html>nope</html>")
    with pytest.raises(GateUnavailableError):
        run(async_client(stub).check(CHECK))


def test_http_error_is_unavailable():
    stub = GateStub(preflight_status=500)
    with pytest.raises(GateUnavailableError) as exc:
        run(async_client(stub).check(CHECK))
    assert exc.value.status == 500


def test_transport_failure_is_unavailable():
    stub = GateStub(fail_preflight=True)
    with pytest.raises(GateUnavailableError):
        run(async_client(stub).check(CHECK))


def test_open_approval_body_and_opened():
    stub = GateStub()
    result = run(async_client(stub).open_approval(CHECK, RECORD_ID))
    assert result.kind == "opened"
    bodies = stub.bodies_for("/approvals")
    assert len(bodies) == 1
    body = bodies[0]
    assert body["decision_record_id"] == RECORD_ID
    assert body["idempotency_key"] == RECORD_ID
    assert body["requested_by"] == "openai-agents"
    assert body["proposed_action"]["agent"] == "openai-agents"
    assert body["summary"] == CHECK.summary


def test_open_approval_forbidden_for_check_only_key():
    stub = GateStub(approvals_status=403)
    result = run(async_client(stub).open_approval(CHECK, RECORD_ID))
    assert result.kind == "forbidden"
    assert result.status == 403


def test_open_approval_failure_is_a_value_not_an_exception():
    stub = GateStub(approvals_status=502)
    result = run(async_client(stub).open_approval(CHECK, RECORD_ID))
    assert result.kind == "failed"
    assert result.status == 502


def test_record_action_flat_body_and_recorded():
    stub = GateStub()
    record = {
        "agent": "openai-agents",
        "action_type": "tool.shell",
        "target_system": "agent tools",
        "status": "executed",
        "decision_record_id": RECORD_ID,
        "idempotency_key": "runledge-openai-agents:call-1",
        "metadata": {"summary": "shell ls"},
    }
    result = run(async_client(stub).record_action(record))
    assert result.kind == "recorded"
    bodies = stub.bodies_for("/actions")
    assert bodies == [record]  # flat, exactly as given — not nested


def test_record_action_forbidden_and_failed_are_values():
    stub = GateStub(actions_status=403)
    assert run(async_client(stub).record_action({})).kind == "forbidden"
    stub2 = GateStub(fail_actions=True)
    assert run(async_client(stub2).record_action({})).kind == "failed"


def test_sync_client_parity():
    stub = GateStub(
        preflight_body=verdict_body(
            "blocked",
            checks=[{"name": "Cap", "passed": False, "effect": "block"}],
        )
    )
    client = sync_client(stub)
    verdict = client.check(CHECK)
    assert isinstance(verdict, Blocked)
    assert verdict.reason == "Cap (block)"
    assert client.open_approval(CHECK, RECORD_ID).kind == "opened"
    assert client.record_action({"agent": "a"}).kind == "recorded"
