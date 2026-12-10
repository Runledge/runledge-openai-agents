"""Guardrail behaviour tests — fully offline; the Gate is stubbed at
the HTTP layer. Covers every verdict, shadow mode, outage postures,
and the recording of completed calls via the output guardrail."""

from __future__ import annotations

from typing import Any

from agents import Agent, FunctionTool
from agents.tool_context import ToolContext
from agents.tool_guardrails import (
    ToolInputGuardrailData,
    ToolOutputGuardrailData,
)

from runledge_openai_agents.client import GateClient
from runledge_openai_agents.config import RunledgeConfig
from runledge_openai_agents.guardrail import RunledgeGateDoor

from helpers import RECORD_ID, GateStub, run, verdict_body

BLOCKED_CHECKS = [
    {"name": "Spend cap", "passed": False, "effect": "block", "mode": "enforce"},
]

AGENT = Agent(name="test-agent")


def make_context(
    tool_name: str = "shell", arguments: str = '{"command": "ls"}', call_id: str = "call-1"
) -> ToolContext:
    return ToolContext(
        context=None,
        tool_name=tool_name,
        tool_call_id=call_id,
        tool_arguments=arguments,
    )


def make_door(stub: GateStub, **config_kwargs: Any) -> RunledgeGateDoor:
    config = RunledgeConfig(api_key="test-key", **config_kwargs)
    return RunledgeGateDoor(
        config=config,
        client=GateClient(
            base_url="https://runledge.com", api_key="test-key", transport=stub.transport()
        ),
    )


def check(door: RunledgeGateDoor, context: ToolContext = None):
    data = ToolInputGuardrailData(context=context or make_context(), agent=AGENT)
    return run(door.input_guardrail.guardrail_function(data))


def record(door: RunledgeGateDoor, context: ToolContext = None, output: Any = "did it"):
    data = ToolOutputGuardrailData(
        context=context or make_context(), agent=AGENT, output=output
    )
    return run(door.output_guardrail.guardrail_function(data))


def behavior(output) -> str:
    return output.behavior["type"]


def message(output) -> str:
    return output.behavior.get("message", "")


# -- enforce verdicts -------------------------------------------------------


def test_allowed_proceeds_and_records_via_output_guardrail():
    stub = GateStub(preflight_body=verdict_body("allowed"))
    door = make_door(stub)
    out = check(door)
    assert behavior(out) == "allow"
    ctx = make_context()
    out2 = record(door, ctx)
    assert behavior(out2) == "allow"
    records = stub.bodies_for("/actions")
    assert len(records) == 1
    record_body = records[0]
    assert record_body["status"] == "executed"
    assert record_body["decision_record_id"] == RECORD_ID
    assert record_body["action_type"] == "tool.shell"
    assert record_body["target_system"] == "agent tools"
    assert record_body["idempotency_key"] == "runledge-openai-agents:call-1"
    assert record_body["metadata"]["tool_name"] == "shell"


def test_shaped_proceeds_and_is_noted_on_the_record():
    stub = GateStub(preflight_body=verdict_body("shaped"))
    door = make_door(stub)
    assert behavior(check(door)) == "allow"
    record(door)
    record_body = stub.bodies_for("/actions")[0]
    assert record_body["metadata"]["gate_shaped"] == "true"


def test_blocked_rejects_with_reason_from_failed_checks():
    stub = GateStub(preflight_body=verdict_body("blocked", checks=BLOCKED_CHECKS))
    door = make_door(stub)
    out = check(door)
    assert behavior(out) == "reject_content"
    assert "Blocked by Runledge — Spend cap (block)" in message(out)
    assert stub.bodies_for("/actions") == []


def test_pending_opens_approval_and_rejects_with_held_line():
    stub = GateStub(preflight_body=verdict_body("pending_approval"))
    door = make_door(stub)
    out = check(door)
    assert behavior(out) == "reject_content"
    assert "Held by Runledge — a person must decide: https://runledge.com/app/approvals" in message(out)
    assert RECORD_ID in message(out)
    assert "The approval is open" in message(out)
    assert len(stub.bodies_for("/approvals")) == 1


def test_pending_with_check_only_key_says_so():
    stub = GateStub(preflight_body=verdict_body("pending_approval"), approvals_status=403)
    door = make_door(stub)
    out = check(door)
    assert behavior(out) == "reject_content"
    assert "needs Approvals or Full access" in message(out)


def test_pending_approval_open_failure_is_phrased():
    stub = GateStub(preflight_body=verdict_body("pending_approval"), approvals_status=502)
    door = make_door(stub)
    out = check(door)
    assert "The approval could not be opened" in message(out)


# -- shadow mode ---------------------------------------------------------------


def test_shadow_blocked_proceeds_and_records_the_would_be_verdict():
    stub = GateStub(preflight_body=verdict_body("blocked", checks=BLOCKED_CHECKS))
    door = make_door(stub, mode="shadow")
    assert behavior(check(door)) == "allow"
    record(door)
    record_body = stub.bodies_for("/actions")[0]
    assert record_body["metadata"]["shadow_decision"] == "blocked"


def test_shadow_pending_never_opens_approval():
    stub = GateStub(preflight_body=verdict_body("pending_approval"))
    door = make_door(stub, mode="shadow")
    assert behavior(check(door)) == "allow"
    assert stub.bodies_for("/approvals") == []
    record(door)
    record_body = stub.bodies_for("/actions")[0]
    assert record_body["metadata"]["shadow_decision"] == "pending_approval"


# -- outage postures --------------------------------------------------------------


def test_outage_allow_proceeds_and_records_nothing():
    stub = GateStub(fail_preflight=True)
    door = make_door(stub, on_outage="allow")
    assert behavior(check(door)) == "allow"
    assert stub.bodies_for("/actions") == []


def test_outage_block_rejects_with_local_fallback_label():
    stub = GateStub(fail_preflight=True)
    door = make_door(stub, on_outage="block")
    out = check(door)
    assert behavior(out) == "reject_content"
    assert "LOCAL fallback (not a Runledge decision)" in message(out)


def test_outage_ask_fails_closed():
    stub = GateStub(fail_preflight=True)
    door = make_door(stub, on_outage="ask")
    out = check(door)
    assert behavior(out) == "reject_content"
    assert "LOCAL fallback (not a Runledge decision)" in message(out)
    assert "no person to ask" in message(out)


def test_outage_in_shadow_proceeds():
    stub = GateStub(fail_preflight=True)
    door = make_door(stub, mode="shadow", on_outage="block")
    assert behavior(check(door)) == "allow"


# -- configuration -------------------------------------------------------------------


def test_unconfigured_enforce_rejects_with_setup_message():
    door = RunledgeGateDoor(config=RunledgeConfig(api_key=None))
    out = check(door)
    assert behavior(out) == "reject_content"
    assert "RUNLEDGE_API_KEY" in message(out)


def test_unconfigured_shadow_allows():
    door = RunledgeGateDoor(config=RunledgeConfig(api_key=None, mode="shadow"))
    assert behavior(check(door)) == "allow"


# -- redaction -------------------------------------------------------------------------


def test_secrets_in_arguments_are_redacted_from_the_summary():
    stub = GateStub()
    door = make_door(stub)
    secret = "sk-ant-abcdefghijklmnopqrstuvwxyz0123456789"
    ctx = make_context(arguments='{"command": "deploy --api-key ' + secret + '"}')
    check(door, ctx)
    body = stub.bodies_for("/preflight")[0]
    summary = body["action"]["metadata"]["summary"]
    assert secret not in summary
    assert "[REDACTED]" in summary


# -- wiring ---------------------------------------------------------------------


def test_guardrails_attach_to_a_function_tool():
    door = make_door(GateStub())

    async def on_invoke(ctx, args):  # noqa: ANN001, ANN202 - stub tool body
        return "ok"

    tool = FunctionTool(
        name="shell",
        description="run",
        params_json_schema={"type": "object", "properties": {}},
        on_invoke_tool=on_invoke,
        tool_input_guardrails=[door.input_guardrail],
        tool_output_guardrails=[door.output_guardrail],
    )
    assert tool.tool_input_guardrails == [door.input_guardrail]
    assert tool.tool_output_guardrails == [door.output_guardrail]
    ins, outs = door.guardrails()
    assert ins == [door.input_guardrail]
    assert outs == [door.output_guardrail]


# -- output guardrail without a prior check -----------------------------------------------


def test_output_guardrail_alone_records_from_context():
    stub = GateStub()
    door = make_door(stub)
    out = record(door)
    assert behavior(out) == "allow"
    records = stub.bodies_for("/actions")
    assert len(records) == 1
    assert records[0]["action_type"] == "tool.shell"
    assert "decision_record_id" not in records[0]
