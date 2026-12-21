"""Persistent SQLite memory store for Vedhi AI."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import config

logger = config.setup_logging()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class MemoryStore:
    def __init__(self, db_path: Path | str | None = None) -> None:
        raw_path = config.MEMORY_DB_PATH if db_path is None else db_path
        self._is_memory = str(raw_path) == ":memory:"
        self.db_path: Path | str = ":memory:" if self._is_memory else Path(raw_path)
        self._mem_conn: sqlite3.Connection | None = None

        if self._is_memory:
            self._mem_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._mem_conn.row_factory = sqlite3.Row
        else:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)

        self.init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        if self._is_memory and self._mem_conn is not None:
            try:
                yield self._mem_conn
                self._mem_conn.commit()
            except Exception:
                self._mem_conn.rollback()
                raise
        else:
            conn = sqlite3.connect(str(self.db_path))
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None

    def init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS facts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contacts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT UNIQUE COLLATE NOCASE NOT NULL,
                    alias TEXT NOT NULL DEFAULT '',
                    phone TEXT NOT NULL DEFAULT '',
                    app TEXT NOT NULL DEFAULT 'whatsapp',
                    notes TEXT NOT NULL DEFAULT '',
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS preferences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT UNIQUE NOT NULL,
                    value TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS command_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_text TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )

    def save_fact(self, key: str, value: str) -> None:
        norm_key = key.strip().lower()
        if not norm_key:
            raise ValueError("Fact key cannot be empty.")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO facts (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (norm_key, value.strip(), _utc_now()),
            )

    def get_fact(self, key: str) -> str | None:
        norm_key = key.strip().lower()
        if not norm_key:
            return None
        with self._conn() as conn:
            row = conn.execute(
                "SELECT value FROM facts WHERE key = ?",
                (norm_key,),
            ).fetchone()
        return str(row["value"]) if row else None

    def search_facts(self, query: str) -> list[dict[str, Any]]:
        q = query.strip().lower()
        if not q:
            return self.list_facts()
        pattern = f"%{q}%"
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT key, value, updated_at
                FROM facts
                WHERE key LIKE ? OR LOWER(value) LIKE ?
                ORDER BY key ASC
                """,
                (pattern, pattern),
            ).fetchall()
        return [dict(r) for r in rows]

    def list_facts(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT key, value, updated_at FROM facts ORDER BY key ASC"
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_fact(self, key: str) -> bool:
        norm_key = key.strip().lower()
        if not norm_key:
            return False
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM facts WHERE key = ?", (norm_key,))
        return cur.rowcount > 0

    def save_contact(
        self,
        name: str,
        alias: str = "",
        phone: str = "",
        app: str = "whatsapp",
        notes: str = "",
    ) -> None:
        clean_name = name.strip()
        if not clean_name:
            raise ValueError("Contact name cannot be empty.")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO contacts (name, alias, phone, app, notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    alias = excluded.alias,
                    phone = excluded.phone,
                    app = excluded.app,
                    notes = excluded.notes,
                    updated_at = excluded.updated_at
                """,
                (
                    clean_name,
                    alias.strip(),
                    phone.strip(),
                    app.strip().lower() or "whatsapp",
                    notes.strip(),
                    _utc_now(),
                ),
            )

    def find_contact(self, query: str) -> dict[str, Any] | None:
        q = query.strip()
        if not q:
            return None
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT name, alias, phone, app, notes, updated_at
                FROM contacts
                WHERE LOWER(name) = LOWER(?) OR (alias != '' AND LOWER(alias) = LOWER(?))
                LIMIT 1
                """,
                (q, q),
            ).fetchone()
            if row is None:
                pattern = f"%{q.lower()}%"
                row = conn.execute(
                    """
                    SELECT name, alias, phone, app, notes, updated_at
                    FROM contacts
                    WHERE LOWER(name) LIKE ? OR (alias != '' AND LOWER(alias) LIKE ?)
                    ORDER BY LENGTH(name) ASC
                    LIMIT 1
                    """,
                    (pattern, pattern),
                ).fetchone()
        return dict(row) if row else None

    def list_contacts(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT name, alias, phone, app, notes, updated_at
                FROM contacts
                ORDER BY name ASC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_contact(self, name: str) -> bool:
        clean_name = name.strip()
        if not clean_name:
            return False
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM contacts WHERE LOWER(name) = LOWER(?)",
                (clean_name,),
            )
        return cur.rowcount > 0

    def set_preference(self, key: str, value: str) -> None:
        norm_key = key.strip().lower()
        if not norm_key:
            raise ValueError("Preference key cannot be empty.")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO preferences (key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (norm_key, value.strip(), _utc_now()),
            )

    def get_preference(self, key: str, default: str | None = None) -> str | None:
        norm_key = key.strip().lower()
        if not norm_key:
            return default
        with self._conn() as conn:
            row = conn.execute(
                "SELECT value FROM preferences WHERE key = ?",
                (norm_key,),
            ).fetchone()
        return str(row["value"]) if row else default

    def log_command(self, user_text: str, intent: str, summary: str = "") -> None:
        max_rows = int(getattr(config, "MAX_HISTORY_ROWS", 20))
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO command_history (user_text, intent, summary, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (user_text.strip(), intent.strip(), summary.strip(), _utc_now()),
            )
            conn.execute(
                """
                DELETE FROM command_history
                WHERE id NOT IN (
                    SELECT id FROM command_history ORDER BY id DESC LIMIT ?
                )
                """,
                (max(max_rows, 20),),
            )

    def get_recent_history(self, limit: int = 10) -> list[dict[str, Any]]:
        safe_limit = max(1, int(limit))
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, user_text, intent, summary, created_at
                FROM command_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (safe_limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def build_memory_context(self) -> str:
        """Build the LLM context from facts and contacts.

        Phone numbers are deliberately omitted: this text is sent to a remote model.
        """
        lines: list[str] = []
        facts = self.list_facts()[:15]
        contacts = self.list_contacts()[:15]

        if facts:
            lines.append("Facts:")
            for f in facts:
                lines.append(f"- {f['key']}: {f['value']}")

        if contacts:
            lines.append("Contacts:")
            for c in contacts:
                alias_part = f" (alias: {c['alias']})" if c["alias"] else ""
                app_part = f" [{c['app']}]" if c["app"] else ""
                lines.append(f"- {c['name']}{alias_part}{app_part}")

        return "\n".join(lines) if lines else "No saved facts or contacts yet."
