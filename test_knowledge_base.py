"""Tests for Pillar 3: the local knowledge base ("train on my files").

Everything runs in temp folders with a temp SQLite file: no network, no
Windows, no real user data.

    python -m unittest test_knowledge_base -v
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import test_support  # noqa: F401  (headless stubs before the app imports)

import agent_tools
import brain
import knowledge_base


class KnowledgeBaseTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name) / "docs"
        self.root.mkdir()
        self.kb = knowledge_base.KnowledgeBase(db_path=Path(self._tmp.name) / "kb.db")

    def write(self, name: str, text: str) -> Path:
        path = self.root / name
        path.write_text(text, encoding="utf-8")
        return path


class SensitiveFileTests(KnowledgeBaseTestCase):
    def test_secret_and_binary_names_are_rejected(self) -> None:
        for name in (
            ".env",
            "credentials.json",
            "token.json",
            "owner_voice.npy",
            "vedhi_memory.db",
            "vethi.log",
            "server.pem",
            "private.key",
            "id_rsa",
        ):
            with self.subTest(name=name):
                self.assertTrue(knowledge_base.is_sensitive(self.root / name))

    def test_dependency_and_git_folders_are_rejected(self) -> None:
        for rel in (".git/config", "venv/lib/notes.txt", "__pycache__/x.txt", "models/hey.txt"):
            with self.subTest(path=rel):
                self.assertTrue(knowledge_base.is_sensitive(self.root / rel))

    def test_normal_documents_are_allowed(self) -> None:
        for name in ("notes.txt", "report.docx", "budget.xlsx", "invoices.csv", "manual.pdf"):
            with self.subTest(name=name):
                self.assertFalse(knowledge_base.is_sensitive(self.root / name))

    def test_indexing_skips_private_files(self) -> None:
        self.write("notes.txt", "Quarterly plan")
        (self.root / ".env").write_text("GROQ_API_KEY=placeholder\n", encoding="utf-8")
        (self.root / "owner_voice.npy").write_bytes(b"\x00\x01")
        (self.root / "vedhi_memory.db").write_bytes(b"sqlite")

        stats = self.kb.index_folder(self.root)
        self.assertEqual(stats["indexed"], 1)
        self.assertGreaterEqual(stats["rejected"], 3)
        sources = {item["source"] for item in self.kb.list_sources()}
        self.assertEqual(sources, {"notes.txt"})


class IndexingTests(KnowledgeBaseTestCase):
    def test_txt_and_md_are_indexed(self) -> None:
        self.write("notes.txt", "The plumber comes on Tuesday.")
        self.write("ideas.md", "# Ideas\n\nBuild a greenhouse.")
        stats = self.kb.index_folder(self.root)
        self.assertEqual(stats["indexed"], 2)
        self.assertGreaterEqual(stats["chunks"], 2)

    def test_csv_is_indexed_row_by_row(self) -> None:
        self.write("budget.csv", "item,amount\nrent,12000\ngroceries,4500\n")
        self.kb.index_folder(self.root)
        hits = self.kb.search("groceries")
        self.assertTrue(hits)
        self.assertIn("4500", hits[0]["snippet"])

    def test_xlsx_sheets_are_indexed_with_labels(self) -> None:
        import openpyxl

        workbook = openpyxl.Workbook()
        sheet = workbook.active
        sheet.title = "January"
        sheet.append(["client", "amount"])
        sheet.append(["Acme Corp", 25000])
        workbook.save(self.root / "sales.xlsx")

        self.kb.index_folder(self.root)
        hits = self.kb.search("Acme")
        self.assertTrue(hits)
        self.assertIn("January", hits[0]["label"])

    def test_docx_paragraphs_and_tables_are_indexed(self) -> None:
        import docx

        document = docx.Document()
        document.add_paragraph("Meeting notes about the new warehouse.")
        table = document.add_table(rows=1, cols=2)
        table.rows[0].cells[0].text = "owner"
        table.rows[0].cells[1].text = "Sundar"
        document.save(self.root / "notes.docx")

        self.kb.index_folder(self.root)
        self.assertTrue(self.kb.search("warehouse"))
        self.assertTrue(self.kb.search("Sundar"))

    def test_unsupported_suffixes_are_ignored(self) -> None:
        (self.root / "photo.jpg").write_bytes(b"\xff\xd8\xff")
        stats = self.kb.index_folder(self.root)
        self.assertEqual(stats["indexed"], 0)

    def test_missing_folder_is_reported_not_raised(self) -> None:
        stats = self.kb.index_folder(self.root / "nope")
        self.assertEqual(stats["indexed"], 0)


class IncrementalTests(KnowledgeBaseTestCase):
    def test_unchanged_files_are_skipped(self) -> None:
        self.write("notes.txt", "First version of the plan.")
        first = self.kb.index_folder(self.root)
        self.assertEqual(first["indexed"], 1)

        second = self.kb.index_folder(self.root)
        self.assertEqual(second["indexed"], 0)
        self.assertEqual(second["skipped"], 1)

    def test_changed_content_is_reindexed(self) -> None:
        path = self.write("notes.txt", "First version of the plan.")
        self.kb.index_folder(self.root)
        path.write_text("Second version mentions a greenhouse.", encoding="utf-8")
        stats = self.kb.index_folder(self.root)
        self.assertEqual(stats["indexed"], 1)
        self.assertTrue(self.kb.search("greenhouse"))
        self.assertFalse(self.kb.search("plan"))

    def test_deleted_files_are_pruned(self) -> None:
        keep = self.write("keep.txt", "Keep this document.")
        gone = self.write("gone.txt", "Temporary document.")
        self.kb.index_folder(self.root)
        self.assertEqual(len(self.kb.list_sources()), 2)

        gone.unlink()
        stats = self.kb.index_folder(self.root)
        self.assertEqual(stats["pruned"], 1)
        sources = {item["source"] for item in self.kb.list_sources()}
        self.assertEqual(sources, {keep.name})

    def test_chunk_count_is_tracked(self) -> None:
        self.write("long.txt", "Sentence about invoices. " * 400)
        self.kb.index_folder(self.root)
        source = self.kb.list_sources()[0]
        self.assertGreater(source["chunk_count"], 1)


class SearchTests(KnowledgeBaseTestCase):
    def test_bm25_prefers_the_document_that_mentions_the_term_more(self) -> None:
        self.write("strong.txt", "invoice " * 20)
        self.write("weak.txt", "invoice once, then lots of unrelated words about weather.")
        self.kb.index_folder(self.root)
        hits = self.kb.search("invoice")
        self.assertGreaterEqual(len(hits), 2)
        self.assertEqual(hits[0]["source"], "strong.txt")

    def test_stopwords_and_punctuation_are_dropped(self) -> None:
        self.assertEqual(knowledge_base.build_fts_query("what is the ?!!"), "")
        self.assertEqual(knowledge_base.build_fts_query("find my invoice"), "find OR invoice")

    def test_query_terms_are_capped(self) -> None:
        query = knowledge_base.build_fts_query(" ".join(f"term{index}" for index in range(40)))
        self.assertLessEqual(query.count(" OR "), knowledge_base.MAX_QUERY_TERMS - 1)

    def test_no_match_returns_nothing(self) -> None:
        self.write("notes.txt", "The plumber comes on Tuesday.")
        self.kb.index_folder(self.root)
        self.assertEqual(self.kb.search("astrophysics"), [])

    def test_context_includes_the_source_filename(self) -> None:
        self.write("invoice.txt", "Invoice 42 for Acme Corp is unpaid.")
        self.kb.index_folder(self.root)
        context = self.kb.build_context("unpaid invoice")
        self.assertIn("invoice.txt", context)
        self.assertIn("Acme", context)
        self.assertLessEqual(len(context), 700)

    def test_empty_index_has_no_context(self) -> None:
        self.assertFalse(self.kb.has_sources())
        self.assertEqual(self.kb.build_context("anything"), "")


class RemovalTests(KnowledgeBaseTestCase):
    def test_remove_by_filename(self) -> None:
        self.write("notes.txt", "Notes about the garden.")
        self.kb.index_folder(self.root)
        self.assertTrue(self.kb.remove_source("notes.txt"))
        self.assertFalse(self.kb.has_sources())
        self.assertEqual(self.kb.search("garden"), [])

    def test_remove_by_full_path(self) -> None:
        path = self.write("notes.txt", "Notes about the garden.")
        self.kb.index_folder(self.root)
        self.assertTrue(self.kb.remove_source(str(path.resolve())))

    def test_remove_unknown_source_is_false(self) -> None:
        self.assertFalse(self.kb.remove_source("nope.txt"))
        self.assertFalse(self.kb.remove_source(""))


class ChunkingTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self) -> None:
        self.assertEqual(len(knowledge_base.chunk_text("short note")), 1)

    def test_long_text_splits_into_bounded_chunks(self) -> None:
        text = "This is a sentence. " * 300
        chunks = knowledge_base.chunk_text(text)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertLessEqual(len(chunk), knowledge_base.CHUNK_CHARS + 50)

    def test_empty_text_has_no_chunks(self) -> None:
        self.assertEqual(knowledge_base.chunk_text("   "), [])


class AgentIntegrationTests(KnowledgeBaseTestCase):
    def test_tools_are_registered(self) -> None:
        for name in (
            "index_knowledge_folder",
            "search_knowledge",
            "list_indexed_sources",
            "remove_indexed_source",
        ):
            with self.subTest(tool=name):
                self.assertIn(name, agent_tools.TOOL_NAMES)

    def test_my_files_phrasing_is_recognised(self) -> None:
        self.assertTrue(brain._wants_own_files("what did I write in my notes about the plumber"))
        self.assertTrue(brain._wants_own_files("search my files for invoices"))
        self.assertFalse(brain._wants_own_files("open notepad"))

    def test_agent_prompt_carries_a_snippet_when_the_index_has_a_hit(self) -> None:
        from unittest import mock

        import config

        self.write("invoice.txt", "Invoice 42 for Acme Corp is unpaid.")
        self.kb.index_folder(self.root)
        with mock.patch.object(knowledge_base, "default_kb", lambda: self.kb), \
                mock.patch.object(config, "KNOWLEDGE_DB_PATH", self.kb.db_path):
            content = brain._agent_system_content(None, "what does my notes say about Acme")
        self.assertIn("From the user's own files", content)
        self.assertIn("invoice.txt", content)

    def test_agent_prompt_is_unchanged_without_a_hit(self) -> None:
        import config

        with unittest.mock.patch.object(knowledge_base, "default_kb", lambda: self.kb), \
                unittest.mock.patch.object(config, "KNOWLEDGE_DB_PATH", self.kb.db_path):
            content = brain._agent_system_content(None, "open notepad")
        self.assertNotIn("From the user's own files", content)


import unittest.mock  # noqa: E402  (used by the integration fixtures above)


if __name__ == "__main__":
    unittest.main(verbosity=2)
