"""Runledge Gate door for the OpenAI Agents SDK.

Checks each function-tool call with the Runledge Gate before the tool
runs, and records completed calls. See the README for the coverage
boundary: the Gate checks what connects to it; it does not claim what
never connects.
"""

from .client import (
    APPROVALS_QUEUE_URL,
    GateClient,
    GateUnavailableError,
    SyncGateClient,
)
from .config import RunledgeConfig
from .guardrail import (
    RunledgeGateDoor,
    door,
    tool_input_guardrail,
    tool_output_guardrail,
)

__all__ = [
    "APPROVALS_QUEUE_URL",
    "GateClient",
    "GateUnavailableError",
    "RunledgeConfig",
    "RunledgeGateDoor",
    "SyncGateClient",
    "door",
    "tool_input_guardrail",
    "tool_output_guardrail",
]

__version__ = "0.1.0"
