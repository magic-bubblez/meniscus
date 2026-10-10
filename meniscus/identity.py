"""Content-derived record identity.

A uid is the lowercase-hex SHA-256 of a canonical byte serialization of the
record's identity tuple.  Canonical bytes are the concatenation of the
netstring encoding of each element — domain tag first, then the tuple fields
in fixed order.  Netstring encoding of a string: ASCII decimal byte-length of
its UTF-8 form, a ':', then the UTF-8 bytes.  Length-prefixing makes the
serialization injective, so no character is forbidden in field values.

Events are the exception: an event's uid IS its content_hash (already a
unique SHA-256 over content + source), copied verbatim.

This spec is normative for sync: two implementations must produce identical
uids.  Never change a shipped domain tag or field order — mint a new
``:v2`` tag instead.
"""

from __future__ import annotations

import hashlib

#: Lowercase-hex length of every uid (SHA-256).
UID_HEX_LENGTH: int = 64

#: Domain tags — distinct per record type so tuples can never collide across types.
EXTRACTION_UID_DOMAIN: str = "meniscus:extraction:v1"
FACT_UID_DOMAIN: str = "meniscus:fact:v1"

_LENGTH_SEPARATOR: bytes = b":"


def _netstring(value: str) -> bytes:
    """Encode one element: ASCII decimal UTF-8 byte-length, ':', UTF-8 bytes."""

    raw = value.encode("utf-8")
    return str(len(raw)).encode("ascii") + _LENGTH_SEPARATOR + raw


def canonical_uid(domain: str, fields: tuple[str, ...]) -> str:
    """Hash the canonical serialization of ``(domain, *fields)`` to a hex uid."""

    payload = b"".join(_netstring(element) for element in (domain, *fields))
    return hashlib.sha256(payload).hexdigest()


def event_uid(content_hash: str) -> str:
    """An event's uid is its content hash, verbatim (already globally unique)."""

    return content_hash


def extraction_uid(
    event_uid: str,
    provider: str,
    model: str,
    prompt_version: str,
    extracted_at: str,
) -> str:
    """uid of one extraction run: (event uid, provider, model, prompt version, time)."""

    return canonical_uid(
        EXTRACTION_UID_DOMAIN,
        (event_uid, provider, model, prompt_version, extracted_at),
    )


def fact_uid(extraction_uid: str, position: int, text: str) -> str:
    """uid of one fact: (owning extraction uid, position within it, exact text)."""

    return canonical_uid(FACT_UID_DOMAIN, (extraction_uid, str(position), text))
