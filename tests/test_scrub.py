from __future__ import annotations

from meniscus.event_intake import compute_content_hash, ingest_event
from meniscus.scrub import REDACTION_TEMPLATE, scrub_secrets

_FAKE_AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
_FAKE_SK_KEY = "sk-abc123def456ghi789jkl012mno345"
_FAKE_GITHUB_TOKEN = "ghp_" + "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8"
_FAKE_JWT = (
    "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
    ".eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkZha2UifQ"
    ".SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJVadQssw5c"
)
_FAKE_KEY_BLOCK = (
    "-----BEGIN RSA PRIVATE KEY-----\n"
    "MIIFAKEFAKEFAKEFAKEFAKEFAKEFAKEFAKE\n"
    "-----END RSA PRIVATE KEY-----"
)
_FAKE_URL = "postgres://admin:hunter2@db.example.com:5432/app"


def _redacted(label: str) -> str:
    return REDACTION_TEMPLATE.format(label=label)


def test_scrubs_aws_key():
    out = scrub_secrets(f"creds: {_FAKE_AWS_KEY} ok")
    assert _FAKE_AWS_KEY not in out
    assert _redacted("aws-key") in out


def test_scrubs_sk_style_api_key():
    out = scrub_secrets(f"export OPENAI_API_KEY={_FAKE_SK_KEY}")
    assert _FAKE_SK_KEY not in out
    assert _redacted("api-key") in out


def test_scrubs_github_token():
    out = scrub_secrets(f"token {_FAKE_GITHUB_TOKEN} used")
    assert _FAKE_GITHUB_TOKEN not in out
    assert _redacted("github-token") in out


def test_scrubs_jwt():
    out = scrub_secrets(f"Authorization: Bearer {_FAKE_JWT}")
    assert _FAKE_JWT not in out
    assert _redacted("jwt") in out


def test_scrubs_private_key_block():
    out = scrub_secrets(f"cat id_rsa\n{_FAKE_KEY_BLOCK}\ndone")
    assert "MIIFAKE" not in out
    assert _redacted("private-key") in out
    assert "done" in out


def test_scrubs_password_in_url_keeps_username_and_host():
    out = scrub_secrets(f"DATABASE_URL={_FAKE_URL}")
    assert "hunter2" not in out
    assert "admin" in out
    assert "db.example.com" in out
    assert _redacted("url-password") in out


def test_plain_text_untouched():
    text = "we migrated the auth service; the sky is blue; ask eyJane about it"
    assert scrub_secrets(text) == text


def test_ingest_stores_scrubbed_content_and_hashes_it(conn):
    raw = f"the key is {_FAKE_AWS_KEY}"
    (event_id,) = ingest_event(conn, raw, "test", timestamp="2026-01-05T12:00:00+00:00")
    row = conn.execute(
        "SELECT content, content_hash FROM events WHERE id = ?", (event_id,)
    ).fetchone()
    assert _FAKE_AWS_KEY not in row["content"]
    assert _redacted("aws-key") in row["content"]
    # the hash is of the SCRUBBED content — hashing raw would leak and break dedup
    assert row["content_hash"] == compute_content_hash(row["content"], "test")
    # re-ingesting the same raw content dedups against the scrubbed hash
    assert ingest_event(conn, raw, "test", timestamp="2026-01-05T12:00:00+00:00") == []
