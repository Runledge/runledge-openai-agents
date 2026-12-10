"""Runledge Gate guardrails for the OpenAI Agents SDK.

Tool guardrails that send each function-tool call to the
[Runledge Gate](https://runledge.com) as a check **before the tool
runs**, plus a companion tool-output guardrail that records the
completed call afterwards.

The guardrails are transport, not decision-makers. They carry the tool
call to the Gate and carry the Gate's verdict back. Every verdict comes
from the Gate and your rules; the guardrails make no decisions of their
own.

HONESTY BOUNDARY — what this door can and cannot see:

  The input guardrail sits on a function tool's invocation path: it
  sees the calls made to function tools that carry this guardrail —
  the tool name and its arguments — before the tool executes, and can
  stop the call there. It does NOT see calls to tools without the
  guardrail attached, hosted tools (web search, file search, code
  interpreter and the like run on the provider's side, not through
  your function tools), MCP tools, tools on agents built without it,
  or anything the model does that never becomes a function-tool call.
  Those are not checked and are not recorded by this door.

Mechanism (OpenAI Agents SDK tool guardrails): a
``ToolInputGuardrail`` function receives the tool context before the
tool runs and returns ``allow`` or ``reject_content`` — reject_content
stops the tool and hands the model the message instead of a tool
result. A ``ToolOutputGuardrail`` runs after the tool and is where
this door records the completed call (an input guardrail alone has no
post-execution hook — that is a property of the SDK's guardrail
shape, and it is why recording here needs the output guardrail wired
too).
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Optional

from agents.tool_context import ToolContext
from agents.tool_guardrails import (
    ToolGuardrailFunctionOutput,
    ToolInputGuardrail,
    ToolInputGuardrailData,
    ToolOutputGuardrail,
    ToolOutputGuardrailData,
)

from .client import (
    APPROVALS_QUEUE_URL,
    SOURCE,
    Allowed,
    Blocked,
    GateCheckInput,
    GateClient,
    GateUnavailableError,
    PendingApproval,
    Shaped,
)
from .config import RunledgeConfig
from .redact import build_summary

logger = logging.getLogger("runledge_openai_agents")


@dataclass
class _Outcome:
    proceed: bool
    stop_message: Optional[str] = None
    decision_record_id: Optional[str] = None
    shadow_decision: Optional[str] = None
    shaped: bool = False


def build_check_input(config: RunledgeConfig, tool_name: str, arguments: Any) -> GateCheckInput:
    """Build the Gate check for one tool call.

    The summary is the tool name plus its arguments, redacted and
    truncated by the same rules Runledge Guard applies (secret patterns
    never ride along). Action type follows the Guard's mapping shape:
    ``tool.<name>``. ``arguments`` is the SDK's raw arguments string;
    it is summarised as text, never parsed into the check beyond that.
    """
    name = tool_name if isinstance(tool_name, str) and tool_name else "unknown"
    args_text = arguments if isinstance(arguments, str) else json.dumps(arguments, default=str)
    summary = build_summary(f"{name} {args_text}")
    return GateCheckInput(
        agent=config.agent_name,
        action_type=f"tool.{name.lower()}",
        target_system="agent tools",
        summary=summary,
        metadata={"tool_name": name},
    )


def _setup_message() -> str:
    return (
        "Runledge door is not configured: set RUNLEDGE_API_KEY to a workspace "
        "API key (Check access to check, Approvals to open Holds, Record "
        "actions to record completed tool calls)."
    )


def _held_line(decision_record_id: str) -> str:
    return (
        f"Held by Runledge — a person must decide: {APPROVALS_QUEUE_URL} "
        f"(decision record: {decision_record_id})"
    )


def _outage_label(config: RunledgeConfig, err: GateUnavailableError) -> str:
    """The LOCAL fallback label. A fallback is a local choice made by
    configuration; it is never a Runledge decision, and nothing is
    recorded for a call the Gate never saw."""
    return (
        f"LOCAL fallback (not a Runledge decision): the Gate could not be "
        f"reached ({err}). The Runledge OpenAI Agents door applied your local "
        f'RUNLEDGE_ON_OUTAGE setting, "{config.on_outage}". '
        f"Nothing was recorded for this action."
    )


def _allow(info: Any = None) -> ToolGuardrailFunctionOutput:
    return ToolGuardrailFunctionOutput(output_info=info, behavior={"type": "allow"})


def _reject(message: str) -> ToolGuardrailFunctionOutput:
    return ToolGuardrailFunctionOutput(
        output_info=message, behavior={"type": "reject_content", "message": message}
    )


def _is_uuid(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        return False
    return True


class RunledgeGateDoor:
    """The Runledge Gate door for one OpenAI Agents SDK setup.

    Holds the config, the Gate client, and the per-call state the input
    guardrail hands to the output guardrail (the check's decision
    record id, keyed by tool call id). Wire both guardrails onto each
    function tool you connect to the Gate:

        door = RunledgeGateDoor()
        tool = FunctionTool(..., tool_input_guardrails=[door.input_guardrail],
                            tool_output_guardrails=[door.output_guardrail])
    """

    def __init__(
        self,
        config: Optional[RunledgeConfig] = None,
        client: Optional[GateClient] = None,
    ) -> None:
        self.config = config if config is not None else RunledgeConfig.from_env()
        self._client = client
        self._pending: dict[str, tuple[GateCheckInput, _Outcome]] = {}
        self.input_guardrail = ToolInputGuardrail(
            guardrail_function=self._run_input_guardrail,
            name="runledge-gate-input",
        )
        self.output_guardrail = ToolOutputGuardrail(
            guardrail_function=self._run_output_guardrail,
            name="runledge-gate-output",
        )

    @property
    def client(self) -> GateClient:
        if self._client is None:
            self._client = GateClient(
                base_url=self.config.base_url,
                api_key=self.config.api_key or "",
                timeout_seconds=self.config.timeout_seconds,
            )
        return self._client

    def guardrails(self) -> tuple[list[ToolInputGuardrail], list[ToolOutputGuardrail]]:
        """Both guardrail lists, ready to pass to a function tool."""
        return [self.input_guardrail], [self.output_guardrail]

    # -- input guardrail: the check ---------------------------------------

    async def _run_input_guardrail(
        self, data: ToolInputGuardrailData
    ) -> ToolGuardrailFunctionOutput:
        config = self.config
        context: ToolContext = data.context
        if not config.configured:
            message = _setup_message()
            if config.mode == "shadow":
                logger.error(message)
                return _allow()
            return _reject(message)

        check_input = build_check_input(config, context.tool_name, context.tool_arguments)
        try:
            verdict = await self.client.check(check_input)
        except GateUnavailableError as err:
            return self._from_outage(err)

        if isinstance(verdict, Allowed):
            self._stash(context, check_input, _Outcome(proceed=True, decision_record_id=verdict.decision_record_id))
            return _allow()
        if isinstance(verdict, Shaped):
            # The Gate shaped the action and the record carries the
            # shaped form. The tool call proceeds as issued: this door
            # cannot rewrite a tool call's arguments in v1.
            logger.info(
                "Runledge: the Gate shaped this tool call — the record carries "
                "the shaped form. The call runs as issued: the Runledge "
                "OpenAI Agents door v1 cannot rewrite tool call arguments."
            )
            self._stash(
                context,
                check_input,
                _Outcome(proceed=True, decision_record_id=verdict.decision_record_id, shaped=True),
            )
            return _allow()
        if isinstance(verdict, Blocked):
            if config.mode == "shadow":
                logger.info(
                    "Runledge (shadow): the Gate would have Blocked this tool call — %s",
                    verdict.reason,
                )
                self._stash(
                    context,
                    check_input,
                    _Outcome(
                        proceed=True,
                        decision_record_id=verdict.decision_record_id,
                        shadow_decision="blocked",
                    ),
                )
                return _allow()
            return _reject(f"Blocked by Runledge — {verdict.reason}")
        if isinstance(verdict, PendingApproval):
            if config.mode == "shadow":
                # Shadow never opens an approval (Runledge Guard parity):
                # it checks and records, and the call always proceeds.
                logger.info(
                    "Runledge (shadow): the Gate would have Held this tool call "
                    "(decision record: %s). No approval was opened.",
                    verdict.decision_record_id,
                )
                self._stash(
                    context,
                    check_input,
                    _Outcome(
                        proceed=True,
                        decision_record_id=verdict.decision_record_id,
                        shadow_decision="pending_approval",
                    ),
                )
                return _allow()
            opened = await self.client.open_approval(check_input, verdict.decision_record_id)
            held = _held_line(verdict.decision_record_id)
            if opened.kind == "opened":
                message = held + " The approval is open — the tool call can be retried once it is approved."
            elif opened.kind == "forbidden":
                message = (
                    held
                    + " This API key cannot open approvals — it needs Approvals or Full access."
                    " A Check-only key still receives Held verdicts; it just cannot open the approval."
                )
            else:
                message = held + f" The approval could not be opened ({opened.detail})."
            return _reject(message)
        return _allow()  # pragma: no cover - parse only returns the above

    def _from_outage(self, err: GateUnavailableError) -> ToolGuardrailFunctionOutput:
        config = self.config
        label = _outage_label(config, err)
        if config.mode == "shadow":
            logger.warning("%s Shadow mode: the tool call proceeds.", label)
            return _allow()
        if config.on_outage == "allow":
            logger.warning(label)
            return _allow()
        # "block", and "ask": a guardrail has no one to ask mid-tool-call,
        # so "ask" fails closed like "block" — see the README.
        logger.error(label)
        if config.on_outage == "ask":
            label += (
                ' The setting was "ask", but a guardrail has no person to ask '
                "mid-tool-call, so the call is stopped."
            )
        return _reject(label)

    def _stash(self, context: ToolContext, check_input: GateCheckInput, outcome: _Outcome) -> None:
        call_id = getattr(context, "tool_call_id", None)
        if isinstance(call_id, str) and call_id:
            self._pending[call_id] = (check_input, outcome)

    # -- output guardrail: the record ---------------------------------------

    async def _run_output_guardrail(
        self, data: ToolOutputGuardrailData
    ) -> ToolGuardrailFunctionOutput:
        # The tool call already happened. Recording must never break it,
        # and an output guardrail must not veto a result it only records:
        # this always allows, and swallows its own failures into the log.
        try:
            await self._record(data)
        except Exception:  # noqa: BLE001 - deliberate: see above
            logger.exception("Runledge: failed to record the completed tool call")
        return _allow()

    async def _record(self, data: ToolOutputGuardrailData) -> None:
        config = self.config
        if not config.configured:
            return
        context: ToolContext = data.context
        call_id = getattr(context, "tool_call_id", None)
        stashed = self._pending.pop(call_id, None) if isinstance(call_id, str) else None
        if stashed is not None:
            check_input, outcome = stashed
        else:
            # The output guardrail can run without this door's input
            # guardrail having stashed anything (e.g. only the output
            # guardrail was wired). Record what the context carries.
            check_input = build_check_input(config, context.tool_name, context.tool_arguments)
            outcome = _Outcome(proceed=True)
        metadata: dict[str, Any] = {
            "summary": check_input.summary,
            "source": SOURCE,
            "tool_name": check_input.metadata.get("tool_name"),
        }
        if outcome.shaped:
            metadata["gate_shaped"] = "true"
        if outcome.shadow_decision is not None:
            metadata["shadow_decision"] = outcome.shadow_decision
        record: dict[str, Any] = {
            "agent": check_input.agent,
            "action_type": check_input.action_type,
            "target_system": check_input.target_system,
            "status": "executed",
            "metadata": metadata,
        }
        if _is_uuid(outcome.decision_record_id):
            record["decision_record_id"] = outcome.decision_record_id
        if isinstance(call_id, str) and call_id:
            record["idempotency_key"] = f"{SOURCE}:{call_id}"[:200]
        result = await self.client.record_action(record)
        if result.kind == "recorded":
            logger.debug("Runledge: recorded completed tool call.")
        elif result.kind == "forbidden":
            logger.error(
                "Runledge: the completed tool call was NOT recorded — this API "
                "key cannot record actions; it needs Record actions or Full access."
            )
        else:
            logger.warning(
                "Runledge: the completed tool call was not recorded (%s).", result.detail
            )


#: A ready-made door wired from the environment at import, for the
#: common case. A missing key surfaces at call time (see the input
#: guardrail), never at import.
door = RunledgeGateDoor()

#: The guardrails from that door, for direct attachment to function tools.
tool_input_guardrail = door.input_guardrail
tool_output_guardrail = door.output_guardrail

__all__ = [
    "RunledgeGateDoor",
    "build_check_input",
    "door",
    "tool_input_guardrail",
    "tool_output_guardrail",
]
