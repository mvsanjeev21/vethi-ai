"""Persistent SQLite memory store for Vedhi AI."""

from __future__ import annotations

import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import config

logger = config.setup_logging()


_PHONE_RE = re.compile(r"\+?\d[\d\s().-]{7,}\d")
_PUNCT_RE = re.compile(r"[^\w\s]")
RULE_TYPES = ("preference", "correction", "path_default", "nickname")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def normalize_trigger(text: str) -> str:
    """Lowercase, strip punctuation and collapse spaces so triggers match speech."""
    return " ".join(_PUNCT_RE.sub(" ", str(text or "").lower()).split())


def scrub_phone_numbers(text: str) -> str:
    return _PHONE_RE.sub("[number]", str(text or ""))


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
            # Personal training layer. CREATE IF NOT EXISTS keeps existing rows.
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learned_rules (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trigger_or_topic TEXT NOT NULL,
                    rule_text TEXT NOT NULL,
                    rule_type TEXT NOT NULL DEFAULT 'preference',
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE UNIQUE INDEX IF NOT EXISTS idx_learned_rules_key
                ON learned_rules (trigger_or_topic, rule_type)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS custom_routines (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trigger_phrase TEXT UNIQUE NOT NULL,
                    instruction_or_steps TEXT NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS correction_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    wrong_action_or_text TEXT NOT NULL,
                    user_correction TEXT NOT NULL,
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

    # -- personal training: learned rules, routines, corrections ------------
    def save_learned_rule(
        self,
        trigger_or_topic: str,
        rule_text: str,
        rule_type: str = "preference",
    ) -> int:
        topic = normalize_trigger(trigger_or_topic)
        rule = str(rule_text or "").strip()
        kind = str(rule_type or "preference").strip().lower()
        if kind not in RULE_TYPES:
            kind = "preference"
        if not topic or not rule:
            raise ValueError("A learned rule needs a topic and a rule text.")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO learned_rules (trigger_or_topic, rule_text, rule_type, hit_count, updated_at)
                VALUES (?, ?, ?, 0, ?)
                ON CONFLICT(trigger_or_topic, rule_type) DO UPDATE SET
                    rule_text = excluded.rule_text,
                    updated_at = excluded.updated_at
                """,
                (topic, rule, kind, _utc_now()),
            )
            row = conn.execute(
                "SELECT id FROM learned_rules WHERE trigger_or_topic = ? AND rule_type = ?",
                (topic, kind),
            ).fetchone()
        return int(row["id"]) if row else 0

    def list_learned_rules(self, rule_type: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT id, trigger_or_topic, rule_text, rule_type, hit_count, updated_at FROM learned_rules"
        params: tuple[Any, ...] = ()
        if rule_type:
            query += " WHERE rule_type = ?"
            params = (str(rule_type).strip().lower(),)
        query += " ORDER BY updated_at DESC, id DESC"
        with self._conn() as conn:
            rows = conn.execute(query, params).fetchall()
        return [dict(r) for r in rows]

    def find_learned_rule(self, topic: str) -> dict[str, Any] | None:
        key = normalize_trigger(topic)
        if not key:
            return None
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT id, trigger_or_topic, rule_text, rule_type, hit_count, updated_at
                FROM learned_rules
                WHERE trigger_or_topic = ? OR trigger_or_topic LIKE ?
                ORDER BY (trigger_or_topic = ?) DESC, hit_count DESC
                LIMIT 1
                """,
                (key, f"%{key}%", key),
            ).fetchone()
        return dict(row) if row else None

    def delete_learned_rule(self, name: str) -> bool:
        key = normalize_trigger(name)
        if not key:
            return False
        with self._conn() as conn:
            cur = conn.execute(
                """
                DELETE FROM learned_rules
                WHERE trigger_or_topic = ? OR trigger_or_topic LIKE ? OR LOWER(rule_text) LIKE ?
                """,
                (key, f"%{key}%", f"%{key}%"),
            )
        return cur.rowcount > 0

    def bump_rule_hit(self, rule_id: int) -> None:
        with self._conn() as conn:
            conn.execute(
                "UPDATE learned_rules SET hit_count = hit_count + 1, updated_at = ? WHERE id = ?",
                (_utc_now(), int(rule_id)),
            )

    def save_custom_routine(self, trigger_phrase: str, instruction_or_steps: str) -> int:
        trigger = normalize_trigger(trigger_phrase)
        instruction = str(instruction_or_steps or "").strip()
        if not trigger or not instruction:
            raise ValueError("A routine needs a trigger phrase and an instruction.")
        with self._conn() as conn:
            conn.execute(
                """
                INSERT INTO custom_routines (trigger_phrase, instruction_or_steps, hit_count, updated_at)
                VALUES (?, ?, 0, ?)
                ON CONFLICT(trigger_phrase) DO UPDATE SET
                    instruction_or_steps = excluded.instruction_or_steps,
                    updated_at = excluded.updated_at
                """,
                (trigger, instruction, _utc_now()),
            )
            row = conn.execute(
                "SELECT id FROM custom_routines WHERE trigger_phrase = ?",
                (trigger,),
            ).fetchone()
        return int(row["id"]) if row else 0

    def list_custom_routines(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, trigger_phrase, instruction_or_steps, hit_count, updated_at
                FROM custom_routines
                ORDER BY hit_count DESC, updated_at DESC
                """
            ).fetchall()
        return [dict(r) for r in rows]

    def find_custom_routine(self, text: str) -> dict[str, Any] | None:
        trigger = normalize_trigger(text)
        if not trigger:
            return None
        with self._conn() as conn:
            row = conn.execute(
                """
                SELECT id, trigger_phrase, instruction_or_steps, hit_count, updated_at
                FROM custom_routines
                WHERE trigger_phrase = ?
                LIMIT 1
                """,
                (trigger,),
            ).fetchone()
        return dict(row) if row else None

    def delete_custom_routine(self, name: str) -> bool:
        trigger = normalize_trigger(name)
        if not trigger:
            return False
        with self._conn() as conn:
            cur = conn.execute(
                "DELETE FROM custom_routines WHERE trigger_phrase = ? OR trigger_phrase LIKE ?",
                (trigger, f"%{trigger}%"),
            )
        return cur.rowcount > 0

    def bump_routine_hit(self, trigger_phrase: str) -> None:
        trigger = normalize_trigger(trigger_phrase)
        with self._conn() as conn:
            conn.execute(
                "UPDATE custom_routines SET hit_count = hit_count + 1, updated_at = ? WHERE trigger_phrase = ?",
                (_utc_now(), trigger),
            )

    def log_correction(self, wrong_action_or_text: str, user_correction: str) -> int:
        wrong = str(wrong_action_or_text or "").strip()
        right = str(user_correction or "").strip()
        if not wrong or not right:
            raise ValueError("A correction needs both the wrong and the right text.")
        with self._conn() as conn:
            cur = conn.execute(
                "INSERT INTO correction_history (wrong_action_or_text, user_correction, created_at) VALUES (?, ?, ?)",
                (wrong, right, _utc_now()),
            )
        return int(cur.lastrowid or 0)

    def recent_corrections(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT id, wrong_action_or_text, user_correction, created_at
                FROM correction_history
                ORDER BY id DESC
                LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [dict(r) for r in rows]

    def build_learned_context(self, max_rules: int = 8, max_corrections: int = 3) -> str:
        """Compact, phone-scrubbed summary of what the user taught the assistant."""
        lines: list[str] = []
        rules = self.list_learned_rules()[:max_rules]
        if rules:
            lines.append("Learned rules:")
            for rule in rules:
                text = scrub_phone_numbers(str(rule["rule_text"]))[:160]
                lines.append(f"- [{rule['rule_type']}] {rule['trigger_or_topic']}: {text}")
        routines = self.list_custom_routines()[:max_rules]
        if routines:
            lines.append("Custom routines (say the trigger to run it):")
            for routine in routines:
                lines.append(f"- {routine['trigger_phrase']}")
        corrections = self.recent_corrections(max_corrections)
        if corrections:
            lines.append("Recent corrections:")
            for item in corrections:
                wrong = scrub_phone_numbers(str(item["wrong_action_or_text"]))[:80]
                right = scrub_phone_numbers(str(item["user_correction"]))[:80]
                lines.append(f"- '{wrong}' should have been '{right}'")
        if not lines:
            return ""
        return "\n".join(lines)[:1200]
