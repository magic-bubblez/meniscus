"""Shared enum types for Meniscus."""

from __future__ import annotations

from enum import StrEnum


class ExtractionStatus(StrEnum):
    """Processing status for an event."""

    PENDING = "pending"
    COMPLETED = "completed"


class RetractionKind(StrEnum):
    """One append-only retraction action recorded against an event."""

    TOMBSTONE = "tombstone"
    PURGE = "purge"
    UNDO = "undo"


class RetractionState(StrEnum):
    """Denormalized current visibility of an event, derived from its retractions."""

    ACTIVE = "active"
    TOMBSTONED = "tombstoned"
    PURGED = "purged"
