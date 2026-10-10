from __future__ import annotations

import hashlib

from meniscus.identity import (
    EXTRACTION_UID_DOMAIN,
    FACT_UID_DOMAIN,
    UID_HEX_LENGTH,
    canonical_uid,
    event_uid,
    extraction_uid,
    fact_uid,
)


def _independent_netstring_hash(*elements: str) -> str:
    """Rebuild the canonical serialization from the spec, not from identity.py."""

    payload = b""
    for element in elements:
        raw = element.encode("utf-8")
        payload += str(len(raw)).encode("ascii") + b":" + raw
    return hashlib.sha256(payload).hexdigest()


def test_event_uid_is_the_content_hash_verbatim():
    assert event_uid("ab" * 32) == "ab" * 32


def test_extraction_uid_matches_spec_vector():
    uid = extraction_uid(
        "a" * 64,
        "openrouter",
        "test-model",
        "extract-v3-entities+facts-cacheable",
        "2026-01-01T00:00:00+00:00",
    )
    assert uid == _independent_netstring_hash(
        EXTRACTION_UID_DOMAIN,
        "a" * 64,
        "openrouter",
        "test-model",
        "extract-v3-entities+facts-cacheable",
        "2026-01-01T00:00:00+00:00",
    )
    assert len(uid) == UID_HEX_LENGTH
    assert uid == uid.lower()


def test_fact_uid_matches_spec_vector():
    run_uid = "b" * 64
    uid = fact_uid(run_uid, 17, "The person is learning Python.")
    assert uid == _independent_netstring_hash(
        FACT_UID_DOMAIN, run_uid, "17", "The person is learning Python."
    )


def test_length_prefixing_is_injective_across_field_boundaries():
    assert canonical_uid("d", ("ab", "c")) != canonical_uid("d", ("a", "bc"))
    assert canonical_uid("d", ("ab",)) != canonical_uid("da", ("b",))


def test_domains_separate_record_types():
    fields = ("x", "0", "same text")
    assert canonical_uid(EXTRACTION_UID_DOMAIN, fields) != canonical_uid(
        FACT_UID_DOMAIN, fields
    )


def test_position_distinguishes_otherwise_identical_facts():
    assert fact_uid("c" * 64, 0, "same") != fact_uid("c" * 64, 1, "same")


def test_unicode_text_is_hashed_over_utf8_bytes():
    uid = fact_uid("c" * 64, 0, "café → \U0001f4dd")
    assert uid == _independent_netstring_hash(
        FACT_UID_DOMAIN, "c" * 64, "0", "café → \U0001f4dd"
    )
