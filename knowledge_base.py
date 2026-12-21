"""Local personal knowledge base: your own files, searched offline.

Uses only the standard library's sqlite3 FTS5 (BM25 ranking) plus the document
readers the project already ships (pypdf, python-docx, openpyxl, csv). Nothing
leaves the machine and no new compiled dependency is required.

    python -c "import knowledge_base; print(knowledge_base.default_kb().index_folder('C:/Users/me/Notes'))"
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import config

logger = config.setup_logging()

CHUNK_CHARS = 1000
CHUNK_OVERLAP = 150
SNIPPET_CHARS = 240
MAX_QUERY_TERMS = 12

TEXT_SUFFIXES = {".txt", ".md", ".markdown", ".csv"}
DOC_SUFFIXES = {".pdf", ".docx", ".xlsx"}
SUPPORTED_SUFFIXES = TEXT_SUFFIXES | DOC_SUFFIXES

# Never indexed, whatever folder the user points at.
SENSITIVE_NAMES = {
    ".env",
    "keys.txt",
    "credentials.json",
    "token.json",
    "secrets.json",
    "id_rsa",
    "id_rsa.pub",
    ".netrc",
}
SENSITIVE_SUFFIXES = {".npy", ".db", ".log", ".pem", ".key", ".p12", ".pfx", ".sqlite", ".sqlite3", ".bak"}
SKIP_DIRS = {".git", "venv", ".venv", "__pycache__", "node_modules", "tts_cache", "models", ".idea"}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_sensitive(path: Path | str) -> bool:
    """True for secrets, databases, logs and anything inside a skipped folder."""
    candidate = Path(path)
    name = candidate.name.lower()
    if name in SENSITIVE_NAMES or name.startswith(".env."):
        return True
    if candidate.suffix.lower() in SENSITIVE_SUFFIXES:
        return True
    return any(part.lower() in SKIP_DIRS for part in candidate.parts[:-1])


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into ~size-character chunks on sentence boundaries."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(clean):
        end = min(len(clean), start + size)
        if end < len(clean):
            window = clean[start:end]
            cut = max(window.rfind(". "), window.rfind("! "), window.rfind("? "), window.rfind("; "))
            if cut >= int(size * 0.5):
                end = start + cut + 1
        piece = clean[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(clean):
            break
        start = max(0, end - overlap)
    return chunks


def _read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except (UnicodeDecodeError, LookupError):
            continue
    return ""


def _read_csv(path: Path) -> str:
    raw = _read_text_file(path)
    if not raw:
        return ""
    rows: list[str] = []
    for row in csv.reader(io.StringIO(raw)):
        cells = [cell.strip() for cell in row if cell and cell.strip()]
        if cells:
            rows.append(" | ".join(cells))
    return "\n".join(rows)


def _read_docx(path: Path) -> str:
    import docx  # local import: only needed when a .docx is indexed

    document = docx.Document(str(path))
    parts = [para.text.strip() for para in document.paragraphs if para.text.strip()]
    for table in document.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n".join(parts)


def _read_xlsx(path: Path) -> list[tuple[str, str]]:
    import openpyxl  # local import: only needed when a .xlsx is indexed

    workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    sheets: list[tuple[str, str]] = []
    try:
        for sheet in workbook.worksheets:
            lines: list[str] = []
            for row in sheet.iter_rows(values_only=True):
                cells = [str(cell).strip() for cell in row if cell not in (None, "")]
                if cells:
                    lines.append(" | ".join(cells))
            if lines:
                sheets.append((f"{path.name} [{sheet.title}]", "\n".join(lines)))
    finally:
        workbook.close()
    return sheets


def _read_pdf(path: Path) -> list[tuple[str, str]]:
    from pypdf import PdfReader  # local import: only needed when a .pdf is indexed

    reader = PdfReader(str(path))
    pages: list[tuple[str, str]] = []
    for number, page in enumerate(reader.pages, start=1):
        try:
            text = (page.extract_text() or "").strip()
        except Exception:  # pragma: no cover - malformed page
            text = ""
        if text:
            pages.append((f"{path.name} p.{number}", text))
    return pages


def extract_sections(path: Path) -> list[tuple[str, str]]:
    """(label, text) pairs for one file, with the source location in the label."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        text = _read_csv(path)
        return [(path.name, text)] if text else []
    if suffix in {".txt", ".md", ".markdown"}:
        text = _read_text_file(path)
        return [(path.name, text)] if text else []
    if suffix == ".docx":
        text = _read_docx(path)
        return [(path.name, text)] if text else []
    if suffix == ".xlsx":
        return _read_xlsx(path)
    if suffix == ".pdf":
        return _read_pdf(path)
    return []


def build_fts_query(text: str) -> str:
    """Turn free speech into a safe FTS5 OR query (never raw user syntax)."""
    words = re.findall(r"[A-Za-z0-9_]+", str(text or "").lower())
    terms: list[str] = []
    for word in words:
        if len(word) < 3 or word in {"the", "and", "for", "with", "what", "where", "when", "from", "that", "this"}:
            continue
        if word not in terms:
            terms.append(word)
        if len(terms) >= MAX_QUERY_TERMS:
            break
    return " OR ".join(terms)


class KnowledgeBase:
    """Incremental FTS5 index over the user's own documents."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path or getattr(config, "KNOWLEDGE_DB_PATH", Path("knowledge_base.db")))
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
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

    def init_db(self) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_sources (
                    path TEXT PRIMARY KEY,
                    mtime REAL NOT NULL,
                    sha256 TEXT NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    indexed_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS kb_chunks USING fts5(
                    path UNINDEXED,
                    label,
                    body,
                    tokenize='porter unicode61'
                )
                """
            )

    # -- indexing -----------------------------------------------------------
    def index_file(self, path: Path | str, force: bool = False) -> int:
        """Index one file; returns the number of chunks written (0 = skipped)."""
        target = Path(path)
        if is_sensitive(target) or target.suffix.lower() not in SUPPORTED_SUFFIXES:
            return 0
        try:
            stat = target.stat()
        except OSError:
            return 0
        if stat.st_size > int(getattr(config, "KNOWLEDGE_MAX_FILE_MB", 20)) * 1024 * 1024:
            logger.info("Skipping %s: larger than the indexing limit.", target.name)
            return 0
        key = str(target.resolve())
        digest = self._sha256(target)
        if digest is None:
            return 0

        with self._conn() as conn:
            row = conn.execute("SELECT mtime, sha256 FROM kb_sources WHERE path = ?", (key,)).fetchone()
        if row is not None and not force:
            if abs(float(row["mtime"]) - float(stat.st_mtime)) < 1e-6:
                return 0
            if str(row["sha256"]) == digest:
                with self._conn() as conn:
                    conn.execute("UPDATE kb_sources SET mtime = ? WHERE path = ?", (stat.st_mtime, key))
                return 0

        try:
            sections = extract_sections(target)
        except Exception as exc:
            logger.warning("Could not read %s: %s", target.name, exc)
            return 0

        rows: list[tuple[str, str, str]] = []
        for label, text in sections:
            for chunk in chunk_text(text):
                rows.append((key, label, chunk))

        with self._conn() as conn:
            conn.execute("DELETE FROM kb_chunks WHERE path = ?", (key,))
            if rows:
                conn.executemany(
                    "INSERT INTO kb_chunks (path, label, body) VALUES (?, ?, ?)",
                    rows,
                )
            conn.execute(
                """
                INSERT INTO kb_sources (path, mtime, sha256, chunk_count, indexed_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET
                    mtime = excluded.mtime,
                    sha256 = excluded.sha256,
                    chunk_count = excluded.chunk_count,
                    indexed_at = excluded.indexed_at
                """,
                (key, stat.st_mtime, digest, len(rows), _utc_now()),
            )
        logger.info("Indexed %s (%d chunks).", target.name, len(rows))
        return len(rows)

    def index_folder(self, folder: Path | str, force: bool = False) -> dict[str, int]:
        """Walk a folder, index what changed and prune files that disappeared."""
        root = Path(folder).expanduser()
        stats = {"indexed": 0, "skipped": 0, "pruned": 0, "rejected": 0, "chunks": 0}
        if not root.is_dir():
            logger.warning("Knowledge folder not found: %s", root)
            return stats
        seen: set[str] = set()
        for candidate in sorted(root.rglob("*")):
            if not candidate.is_file():
                continue
            if is_sensitive(candidate):
                stats["rejected"] += 1
                continue
            if candidate.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            key = str(candidate.resolve())
            chunks = self.index_file(candidate, force=force)
            seen.add(key)
            if chunks:
                stats["indexed"] += 1
                stats["chunks"] += chunks
            else:
                stats["skipped"] += 1
        stats["pruned"] = self._prune(root, seen)
        return stats

    def _prune(self, root: Path, seen: set[str]) -> int:
        prefix = str(root.resolve())
        with self._conn() as conn:
            rows = conn.execute("SELECT path FROM kb_sources").fetchall()
        removed = 0
        for row in rows:
            stored = str(row["path"])
            if not stored.startswith(prefix):
                continue
            if stored in seen:
                continue
            if Path(stored).exists():
                continue
            self.remove_source(stored)
            removed += 1
        return removed

    @staticmethod
    def _sha256(path: Path) -> str | None:
        digest = hashlib.sha256()
        try:
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(65536), b""):
                    digest.update(block)
        except OSError:
            return None
        return digest.hexdigest()

    # -- querying -----------------------------------------------------------
    def search(self, query: str, limit: int = 5) -> list[dict[str, Any]]:
        match = build_fts_query(query)
        if not match:
            return []
        with self._conn() as conn:
            try:
                rows = conn.execute(
                    """
                    SELECT path, label, body, bm25(kb_chunks) AS rank
                    FROM kb_chunks
                    WHERE kb_chunks MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (match, max(1, int(limit))),
                ).fetchall()
            except sqlite3.OperationalError as exc:
                logger.warning("Knowledge search failed: %s", exc)
                return []
        return [
            {
                "path": str(row["path"]),
                "source": Path(str(row["path"])).name,
                "label": str(row["label"]),
                "snippet": str(row["body"])[:SNIPPET_CHARS],
                "score": -float(row["rank"]),
            }
            for row in rows
        ]

    def build_context(self, query: str, limit: int = 3, max_chars: int = 700) -> str:
        """Compact snippets with source filenames for the agent prompt."""
        hits = self.search(query, limit=limit)
        if not hits:
            return ""
        lines = ["From the user's own files:"]
        for hit in hits:
            lines.append(f"- {hit['label']}: {hit['snippet']}")
        return "\n".join(lines)[:max_chars]

    def has_sources(self) -> bool:
        with self._conn() as conn:
            row = conn.execute("SELECT COUNT(*) AS total FROM kb_sources").fetchone()
        return bool(row and int(row["total"]) > 0)

    def list_sources(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                """
                SELECT path, mtime, sha256, chunk_count, indexed_at
                FROM kb_sources
                ORDER BY indexed_at DESC
                """
            ).fetchall()
        return [
            {
                "path": str(row["path"]),
                "source": Path(str(row["path"])).name,
                "chunk_count": int(row["chunk_count"]),
                "indexed_at": str(row["indexed_at"]),
            }
            for row in rows
        ]

    def remove_source(self, name_or_path: str) -> bool:
        target = str(name_or_path or "").strip()
        if not target:
            return False
        with self._conn() as conn:
            rows = conn.execute("SELECT path FROM kb_sources").fetchall()
            matches = [
                str(row["path"])
                for row in rows
                if str(row["path"]) == target
                or Path(str(row["path"])).name.lower() == target.lower()
            ]
            for path in matches:
                conn.execute("DELETE FROM kb_chunks WHERE path = ?", (path,))
                conn.execute("DELETE FROM kb_sources WHERE path = ?", (path,))
        return bool(matches)


_KB_SINGLETON: KnowledgeBase | None = None
_KB_LOCK = threading.Lock()


def default_kb() -> KnowledgeBase:
    """Process-wide index used by the tools, the agent prompt and the tray."""
    global _KB_SINGLETON
    with _KB_LOCK:
        if _KB_SINGLETON is None:
            _KB_SINGLETON = KnowledgeBase()
        return _KB_SINGLETON
