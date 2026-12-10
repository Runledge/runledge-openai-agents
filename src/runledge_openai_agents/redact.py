"""Secret-pattern redaction for action summaries.

Summaries are sent to the Runledge Gate and stored with the record, so
obvious secrets in a tool call's arguments (keys, tokens, passwords)
must never ride along. This is pattern redaction only — it is not
file-content scanning.

A direct port of ``src/redact.ts`` in Runledge Guard: same patterns,
same replacement, same summary limit.
"""

from __future__ import annotations

import re

REDACTED = "[REDACTED]"

#: Maximum length of a summary sent to the Gate.
MAX_SUMMARY_LENGTH = 500

_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # PEM private key blocks (may span lines).
    (
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL),
        REDACTED,
    ),
    # JSON Web Tokens.
    (re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"), REDACTED),
    # Authorization: Bearer <token>
    (re.compile(r"\bBearer\s+\S+", re.IGNORECASE), f"Bearer {REDACTED}"),
    # AWS access key ids.
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), REDACTED),
    # GitHub tokens.
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), REDACTED),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), REDACTED),
    # Slack tokens.
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9-]+\b"), REDACTED),
    # OpenAI / Anthropic style keys.
    (re.compile(r"\bsk-(?:ant-)?[A-Za-z0-9_-]{16,}\b"), REDACTED),
    # Runledge style keys (rl_…, rlvs_…, …).
    (re.compile(r"\brl[a-z]*_[A-Za-z0-9_-]{16,}\b"), REDACTED),
    # Credentials embedded in URLs: scheme://user:pass@host
    (re.compile(r"(\b[a-z][a-z0-9+.-]*://)[^/@\s]+@", re.IGNORECASE), rf"\g<1>{REDACTED}@"),
    # Sensitive flags with a separate value: --password hunter2
    (
        re.compile(r"(--(?:password|passwd|token|secret|api[-_]?key)\s+)(?:\"[^\"]*\"|'[^']*'|\S+)", re.IGNORECASE),
        rf"\g<1>{REDACTED}",
    ),
    # Sensitive assignments: API_KEY=…, token: …, "secret":"…"
    (
        re.compile(
            r"([A-Za-z0-9_-]*(?:api[_-]?key|secret|token|password|passwd|credential)[A-Za-z0-9_-]*[\"']?\s*[:=]\s*)"
            r"(?:\"[^\"]*\"|'[^']*'|\S+)",
            re.IGNORECASE,
        ),
        rf"\g<1>{REDACTED}",
    ),
]


def redact_secrets(text: str) -> str:
    """Replace obvious secret patterns in ``text`` with ``[REDACTED]``."""
    out = text
    for pattern, replacement in _PATTERNS:
        out = pattern.sub(replacement, out)
    return out


def build_summary(raw: str, max_length: int = MAX_SUMMARY_LENGTH) -> str:
    """Collapse whitespace, redact secrets, and truncate to the summary limit."""
    cleaned = redact_secrets(re.sub(r"\s+", " ", raw).strip())
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3] + "..."
