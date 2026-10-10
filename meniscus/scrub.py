"""Pattern-based secret redaction applied before any event is written.

Passive capture ingests whole agent-session transcripts, which WILL contain
printed API keys, ``.env`` contents, and tokens. Scrubbing happens in the
intake path, before chunking and hashing, so neither the ledger nor the LLM
provider ever sees the secret, and the dedup hash is of the scrubbed text
(hashing the raw text would leak information about the secret and make the
stored hash disagree with the stored content).

Patterns favour precision over recall: each targets a distinctive credential
shape. Scrubbing is best-effort defence; ``men forget --purge`` remains the
backstop for anything that slips through.
"""

from __future__ import annotations

import re
from typing import NamedTuple

REDACTION_TEMPLATE = "[REDACTED:{label}]"


class SecretPattern(NamedTuple):
    """One secret shape: its audit label, regex, and replacement text."""

    label: str
    pattern: re.Pattern[str]
    replacement: str


def _pattern(label: str, regex: str, *, flags: int = 0, replacement: str | None = None) -> SecretPattern:
    return SecretPattern(
        label=label,
        pattern=re.compile(regex, flags),
        replacement=replacement if replacement is not None else REDACTION_TEMPLATE.format(label=label),
    )


_AWS_ACCESS_KEY = _pattern("aws-key", r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_SK_STYLE_API_KEY = _pattern("api-key", r"\bsk-[A-Za-z0-9_-]{20,}\b")
_GITHUB_TOKEN = _pattern("github-token", r"\b(?:gh[pousr]_[A-Za-z0-9]{36,255}|github_pat_[A-Za-z0-9_]{22,255})\b")
_SLACK_TOKEN = _pattern("slack-token", r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")
_PRIVATE_KEY_BLOCK = _pattern(
    "private-key",
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    flags=re.DOTALL,
)
_JWT = _pattern("jwt", r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")
# Keep scheme, username, and host readable; redact only the password segment.
_URL_PASSWORD = _pattern(
    "url-password",
    r"(?<=://)([^/\s:@]+):([^/\s@]+)(?=@)",
    replacement=r"\1:" + REDACTION_TEMPLATE.format(label="url-password"),
)

# Order matters: the key block runs before JWT/api-key so a PEM body is
# replaced whole rather than piecemeal.
SECRET_PATTERNS: tuple[SecretPattern, ...] = (
    _PRIVATE_KEY_BLOCK,
    _AWS_ACCESS_KEY,
    _SK_STYLE_API_KEY,
    _GITHUB_TOKEN,
    _SLACK_TOKEN,
    _JWT,
    _URL_PASSWORD,
)


def scrub_secrets(text: str) -> str:
    """Replace recognizable secrets with stable ``[REDACTED:<label>]`` placeholders."""

    for secret in SECRET_PATTERNS:
        text = secret.pattern.sub(secret.replacement, text)
    return text
