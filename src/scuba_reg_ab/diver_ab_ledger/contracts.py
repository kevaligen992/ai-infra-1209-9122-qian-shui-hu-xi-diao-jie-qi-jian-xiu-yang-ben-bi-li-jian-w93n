"""Contracts for SHA-256 hash-chained A/B decision ledger and atomic JSON export."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

GENESIS_HASH = "0" * 64

LedgerEventType = Literal[
    "DISPATCH_VERDICT",
    "BREAKER_TRIP",
    "AUTO_ROLLBACK",
    "CONFIG_PUBLISH",
    "UPLIFT_AUDIT",
]


class LedgerError(ValueError):
    """Raised when ledger arguments or tamper-verification constraints fail."""


@dataclass(frozen=True)
class LedgerEntry:
    """Single immutable SHA-256 hash-chained ledger entry."""

    seq_no: int
    entry_id: str
    event_type: str
    exp_id: str
    config_hash: str
    payload_json: str
    prev_hash: str
    entry_hash: str
    created_at_utc: str


@dataclass(frozen=True)
class ChainVerificationReport:
    """Integrity audit result across the full SHA-256 ledger chain."""

    valid: bool
    total_entries: int
    broken_seq_nos: tuple[int, ...]
    tamper_details: tuple[str, ...]
    latest_hash: str


@dataclass(frozen=True)
class AtomicExportReceipt:
    """Receipt returned after atomic JSON snapshot export."""

    export_path: str
    entry_count: int
    config_hash: str
    chain_head_hash: str
    file_sha256: str
    byte_size: int


@dataclass(frozen=True)
class LedgerCacheStats:
    """Cached summary state keyed by active config_hash."""

    active_config_hash: str
    cached_summary_valid: bool
    invalidations: int
