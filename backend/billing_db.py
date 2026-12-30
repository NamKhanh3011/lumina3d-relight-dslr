"""Thread-safe SQLite billing & VIP Pass store for Lumina3D."""

from __future__ import annotations

import hashlib
import hmac
import secrets
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "billing.db"

_DB_LOCK = threading.Lock()


def _connect() -> sqlite3.Connection:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    return conn


def init_db() -> None:
    """Initialize SQLite schema if not present."""
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS vip_passes (
                    token TEXT PRIMARY KEY,
                    email TEXT NOT NULL DEFAULT '',
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL,
                    amount_cents INTEGER NOT NULL DEFAULT 100,
                    mode TEXT NOT NULL DEFAULT 'sandbox',
                    exports_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            conn.commit()
        finally:
            conn.close()


def create_pass(
    email: str = "guest@lumina3d.app",
    mode: str = "sandbox",
    duration_seconds: int = 86400,
    amount_cents: int = 100,
    token: Optional[str] = None,
) -> Dict[str, Any]:
    """Issue a new 24-hour VIP Darkroom Pass and persist it."""
    now = int(time.time())
    expires_at = now + int(duration_seconds)
    pass_token = token or f"lumina_{secrets.token_urlsafe(24)}"
    clean_email = (email or "guest@lumina3d.app").strip()[:160]
    clean_mode = (mode or "sandbox").strip()[:32]

    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO vip_passes (token, email, created_at, expires_at, amount_cents, mode, exports_count)
                VALUES (?, ?, ?, ?, ?, ?, 0)
                """,
                (pass_token, clean_email, now, expires_at, int(amount_cents), clean_mode),
            )
            conn.commit()
        finally:
            conn.close()

    return {
        "token": pass_token,
        "email": clean_email,
        "created_at": now,
        "expires_at": expires_at,
        "remaining_seconds": int(duration_seconds),
        "amount_cents": int(amount_cents),
        "mode": clean_mode,
        "exports_count": 0,
    }


def verify_pass(token: Optional[str]) -> Dict[str, Any]:
    """Validate a VIP pass token and return remaining time & metadata."""
    if not token or not isinstance(token, str):
        return {
            "valid": False,
            "expires_at": None,
            "remaining_seconds": 0,
            "exports_count": 0,
            "email": None,
        }

    clean_token = token.strip()
    now = int(time.time())

    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT token, email, expires_at, exports_count, mode FROM vip_passes WHERE token = ?",
                (clean_token,),
            ).fetchone()
        finally:
            conn.close()

    if not row:
        return {
            "valid": False,
            "expires_at": None,
            "remaining_seconds": 0,
            "exports_count": 0,
            "email": None,
        }

    expires_at = int(row["expires_at"])
    remaining = max(0, expires_at - now)
    is_valid = remaining > 0

    return {
        "valid": is_valid,
        "expires_at": expires_at,
        "remaining_seconds": remaining,
        "exports_count": int(row["exports_count"]),
        "email": row["email"],
    }


def increment_export(token: str) -> int:
    """Increment 4K export counter for a VIP pass token."""
    clean_token = (token or "").strip()
    with _DB_LOCK:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE vip_passes SET exports_count = exports_count + 1 WHERE token = ?",
                (clean_token,),
            )
            conn.commit()
            row = conn.execute(
                "SELECT exports_count FROM vip_passes WHERE token = ?",
                (clean_token,),
            ).fetchone()
            return int(row["exports_count"]) if row else 0
        finally:
            conn.close()


def get_stats() -> Dict[str, Any]:
    """Return aggregate revenue and usage statistics."""
    now = int(time.time())
    with _DB_LOCK:
        conn = _connect()
        try:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_passes,
                    COALESCE(SUM(CASE WHEN expires_at > ? THEN 1 ELSE 0 END), 0) AS active_passes,
                    COALESCE(SUM(amount_cents), 0) AS total_cents,
                    COALESCE(SUM(exports_count), 0) AS total_vip_exports
                FROM vip_passes
                """,
                (now,),
            ).fetchone()
        finally:
            conn.close()

    return {
        "total_passes": int(row["total_passes"]),
        "active_passes": int(row["active_passes"]),
        "revenue_usd": round(int(row["total_cents"]) / 100.0, 2),
        "total_vip_exports": int(row["total_vip_exports"]),
    }


def verify_webhook_signature(raw_body: bytes, signature_header: str, secret: str) -> bool:
    """Verify HMAC-SHA256 webhook signature in constant time."""
    if not secret or not signature_header:
        return False

    provided = signature_header.strip()
    if provided.lower().startswith("sha256="):
        provided = provided[7:].strip()

    expected = hmac.new(
        secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest()

    return hmac.compare_digest(expected.lower(), provided.lower())
