# Changelog

## 0.3.0 — unreleased

Forgetting and secret hygiene, plus a schema upgrade.

**Upgrading:** this release migrates the database to schema v3. Before migrating, Meniscus
snapshots your database next to it as `meniscus.db.pre-migration-v<N>.<timestamp>.bak`. Copy
`~/.meniscus/meniscus.db` yourself too if the memory matters to you.

### Added
- `men forget <id|phrase>` hides an event and everything derived from it, reversibly.
  `--undo` lifts a tombstone; `--purge` permanently destroys an event's content, facts, search
  entries, and embeddings, leaving a hash-only stub so the same content is not re-ingested.
- `men list forgotten` shows the audit trail of every tombstone, undo, and purge.
- Append-only `retractions` table and `events.retraction_state` (migration 3).
- Retracted events are excluded from every read path and from distillation.
- Secret scrubbing at capture: API keys, AWS, GitHub, and Slack tokens, JWTs, private keys, and
  URL passwords become `[REDACTED:<kind>]` before an event is stored, hashed, or sent to the
  model provider.
- Content-derived `uid` for events, extractions, and facts (migration 2).
- Automatic database snapshot before a schema migration.
- CI runs the test suite on Python 3.11, 3.12, and 3.13.

### Changed
- `meniscus.__version__` now reads the installed package version instead of a hard-coded copy.
- The Claude Code plugin manifest version matches the package.

### Removed
- The unused HTTP API stub.

Earlier releases are recorded in the git history.
