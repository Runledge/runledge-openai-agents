# Runledge OpenAI Agents Door

> **Coverage, stated plainly:** The Gate checks what connects to it; it
> does not claim what never connects. Tool calls that do not pass through
> a function tool carrying these guardrails are not checked and are not
> recorded by this door.

Tool guardrails for the [OpenAI Agents SDK](https://openai.github.io/openai-agents-python/)
that send each function-tool call to the [Runledge Gate](https://runledge.com)
as a check **before the tool runs**, and record the completed call
afterwards.

The guardrails are transport, not decision-makers. They carry the tool
call to the Gate and carry the Gate's verdict back. Every verdict comes
from the Gate and your rules; the guardrails make no decisions of their
own.

## What this door can and cannot see

This boundary is the whole design, so it is stated before anything else:

- The input guardrail sits on a function tool's invocation path. It
  sees the calls made to function tools that carry this guardrail —
  the tool name and its arguments — before the tool executes, and can
  stop the call there.
- It does **not** see calls to tools without the guardrail attached,
  hosted tools (web search, file search, code interpreter and similar
  run on the provider's side, not through your function tools), MCP
  tools, tools on agents built without it, or anything the model does
  that never becomes a function-tool call. Those are not checked and
  are not recorded by this door.

One wiring consequence of the SDK's guardrail shape: an input
guardrail runs before the tool and has no post-execution hook, so
recording a completed call needs this door's **output** guardrail
attached to the same tool. Wire both (below); with only the input
guardrail attached, calls are checked but not recorded by this door.

## Install

```sh
pip install git+https://github.com/Runledge/runledge-openai-agents
```

Wire both guardrails onto each function tool you connect to the Gate:

```python
from agents import FunctionTool
from runledge_openai_agents import RunledgeGateDoor

door = RunledgeGateDoor()

tool = FunctionTool(
    name="shell",
    description="Run a shell command.",
    params_json_schema={...},
    on_invoke_tool=run_shell,
    tool_input_guardrails=[door.input_guardrail],
    tool_output_guardrails=[door.output_guardrail],
)
```

(`door.guardrails()` returns the two lists ready to pass.) A
ready-made door configured from the environment is also exported as
`runledge_openai_agents.door`, with its guardrails as
`tool_input_guardrail` / `tool_output_guardrail`.

Requirements: Python ≥ 3.10, OpenAI Agents SDK ≥ 0.4 (the tool
guardrail API this door implements). Developed and tested against
openai-agents 0.27.0. The door adds one Gate check per tool call (an
HTTP round-trip to runledge.com); budget that latency into your tool
timeouts.

## Configure

Configuration is environment variables:

| Variable | Values | Default |
| --- | --- | --- |
| `RUNLEDGE_API_KEY` | A workspace API key (see below) | — required |
| `RUNLEDGE_AGENT_NAME` | The agent name sent with each check | `openai-agents` |
| `RUNLEDGE_MODE` | `enforce` · `shadow` | `enforce` |
| `RUNLEDGE_ON_OUTAGE` | `allow` · `block` · `ask` | `allow` |
| `RUNLEDGE_BASE_URL` | Gate base URL override | `https://runledge.com` |
| `RUNLEDGE_TIMEOUT_SECONDS` | Gate request timeout | `10` |

**The API key.** Create the key in your Runledge workspace's API key
settings. Access is per capability, and this door uses three of them:

- **Check** — lets the door check tool calls with the Gate.
- **Approvals** — lets a Held verdict open an approval for a person to
  decide. Check alone still checks and can be Held — the door just
  cannot open the approval, and its Held message will say so.
- **Record actions** — lets the door record completed tool calls.
  Without it, checks still run; completed calls are not recorded, and
  the door logs that.

A **Full** key covers all three. A key's access is fixed when the key
is created and cannot be changed later — if you need different access,
create a new key.

With no key configured, the door does not silently pass in enforce
mode: it rejects tool calls with a setup instruction naming the
missing variable. In shadow mode it logs the same instruction and lets
calls proceed.

## How it works

For each call to a guarded function tool, the input guardrail sends
one check to the Gate (`POST /api/public/v1/preflight`) with the action
nested in the request: the configured agent name (`openai-agents`
unless you set `RUNLEDGE_AGENT_NAME`), the action type
(`tool.<tool name>`, lowercased — the same mapping shape Runledge Guard
uses), the target system (`agent tools`), and a summary of the tool
name and its arguments. The summary is built with the same redaction
Runledge Guard applies: obvious secret patterns (API keys, tokens,
passwords, private keys) are replaced with `[REDACTED]` before
anything is sent, and the summary is truncated to the API's
500-character metadata limit.

The Gate's verdict decides what happens. Stops are expressed as the
SDK's `reject_content` guardrail behaviour: the tool does not run, and
the model receives the message as the tool's response.

- **Allowed** — the tool runs.
- **Shaped** — the Gate shaped the action, and the record carries the
  shaped form. The tool call proceeds as issued, and the door logs a
  note saying so: door v1 cannot rewrite a tool call's arguments.
- **Held** — the Gate returns `pending_approval`, and the door opens
  the approval (`POST /api/public/v1/approvals`, which needs an
  Approvals-capable key). The tool does not run; the model receives:
  *"Held by Runledge — a person must decide:
  https://runledge.com/app/approvals (decision record: \<id\>)"*. The
  approval is decided in the dashboard or by email, as usual; the call
  can be retried once it is approved. The door never polls or waits.
  If the key cannot open approvals, the same Held message adds that
  the key needs Approvals or Full access.
- **Blocked** — the tool does not run; the model receives the reason
  built from the checks that failed.

After a guarded tool call completes, the output guardrail records it
(`POST /api/public/v1/actions`): the same action, status `executed`,
linked to the check's decision record. Recording is best-effort by
design — the tool call has already happened, so a recording failure is
logged and never breaks the agent's run, and the output guardrail
never vetoes a result it only records.

### Shadow mode

With `RUNLEDGE_MODE=shadow`, checks are sent and completed calls are
recorded, but no tool call is ever stopped, whatever the verdict — and
no approval is opened for a Held verdict. The record notes what the
Gate would have done (`shadow_decision`). This is the on-ramp: install
in shadow mode, watch what your rules would have caught, then switch
to `enforce`.

### When the Gate cannot be reached

If the Gate is unreachable or its response cannot be understood, the
door applies your local `RUNLEDGE_ON_OUTAGE` setting and labels it in
its logs and rejection messages as a **LOCAL fallback**. A fallback
outcome is a local choice made by your configuration; it is not a
Runledge decision, and nothing is recorded for a call the Gate never
saw.

The default is `allow`, deliberately: this door sits in front of an
agent's tools, and a door that blocks by default would turn a Runledge
outage into a total tool outage for every agent behind it — the
fallback would do more damage than the gap it guards. So the shipped
default lets tool calls proceed, loudly logged as a local fallback. If
your deployment would rather fail closed, set
`RUNLEDGE_ON_OUTAGE=block`: tool calls are then rejected with the
LOCAL fallback label while the Gate is unreachable. `ask` is accepted
for parity with Runledge Guard's settings, but a guardrail has no
person to ask mid-tool-call, so `ask` behaves as `block` and its
message says exactly that.

## What this door does not do (v1)

- It does not see or check hosted tools, MCP tools, or any tool
  without the guardrails attached (see the boundary above). Use
  Runledge Guard for pre-tool-use coverage in Claude Code, and the
  Runledge LiteLLM callback for the LLM-call side.
- It cannot rewrite a tool call the Gate shaped; the record carries
  the shaped form and the call runs as issued.
- It does not poll or wait for approval decisions.
- The output guardrail records completed calls as `executed`; unlike
  the LangGraph door, it cannot see a tool-level error status in the
  output-guardrail data it receives, so it does not distinguish failed
  tool executions in v1.
- No telemetry anywhere beyond the Gate check and the record
  themselves.

## Development

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest   # fully offline; the Gate is stubbed at the HTTP layer
```

Layout: `src/runledge_openai_agents/guardrail.py` holds the door (the
input/output guardrails), `src/runledge_openai_agents/config.py` reads
the environment, `src/runledge_openai_agents/redact.py` is the summary
redaction (a port of Runledge Guard's), and
`src/runledge_openai_agents/client.py` is the Gate client (checks,
opening approvals, recording) — a contract port of the client that
ships with Runledge Guard: same request shapes, same fail posture.
