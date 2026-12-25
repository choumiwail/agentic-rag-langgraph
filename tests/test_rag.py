"""Tests sans CV personnel, clé réelle ni requête OpenAI."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from langchain_core.embeddings import DeterministicFakeEmbedding
from pypdf import PdfWriter

import rag_agentic_app as app


class RagTests(unittest.TestCase):
    def setUp(self):
        folder = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(folder)
        self.enterContext(patch.object(app, "ROOT", self.root))
        self.enterContext(patch.dict(os.environ, {"CV_PATH": "", "OPENAI_API_KEY": ""}))
        self.addCleanup(app._index.cache_clear)

    def test_graph_requires_key_and_defers_indexing(self):
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            app.rag_agentic_agent()
        os.environ["OPENAI_API_KEY"] = "test"
        (self.root / ".env").write_text("OPENAI_API_KEY=other")
        graph = app.rag_agentic_agent()
        self.assertIn("tools", graph.nodes)
        self.assertEqual(os.environ["OPENAI_API_KEY"], "test")

    def test_file_selection(self):
        with self.assertRaises(ValueError):
            app.cv_path()
        path = self.root / "a.pdf"
        path.touch()
        self.assertEqual(app.cv_path(), path)
        (self.root / "b.pdf").touch()
        with self.assertRaises(ValueError):
            app.cv_path()
        os.environ["CV_PATH"] = path.name
        self.assertEqual(app.cv_path(), path)

    def test_invalid_and_blank_pdf(self):
        path = self.root / "blank.pdf"
        path.touch()
        with self.assertRaisesRegex(ValueError, "illisible"):
            app.load_chunks(path)
        writer = PdfWriter()
        writer.add_blank_page(width=100, height=100)
        writer.write(path)
        with self.assertRaisesRegex(ValueError, "OCR"):
            app.load_chunks(path)

    def test_unknown_encoding(self):
        with (
            patch.object(app.tiktoken, "encoding_name_for_model", side_effect=KeyError),
            patch.object(app.RecursiveCharacterTextSplitter, "from_tiktoken_encoder") as make,
        ):
            app.make_splitter()
        self.assertEqual(make.call_args.kwargs["encoding_name"], "o200k_base")

    def test_chroma_isolation_and_limit(self):
        model = DeterministicFakeEmbedding(size=16)
        docs = [app.Document(page_content=str(i)) for i in range(12)]
        first = app.build_retriever(docs, model)
        second = app.build_retriever([app.Document(page_content="other")], model)
        self.assertEqual(len(first.invoke("1")), 10)
        self.assertEqual([d.page_content for d in second.invoke("1")], ["other"])

    def test_cache_invalidation(self):
        path = self.root / "a.pdf"
        path.touch()
        with (
            patch.object(app, "load_chunks"),
            patch.object(app, "OpenAIEmbeddings"),
            patch.object(app, "build_retriever") as build,
        ):
            app.get_retriever()
            app.get_retriever()
            self.assertEqual(build.call_count, 1)
            path.write_bytes(b"changed")
            app.get_retriever()
            self.assertEqual(build.call_count, 2)

    def test_tools(self):
        with patch.object(app, "get_retriever") as get:
            app.retriever_tool.invoke({"query": " "})
            get.assert_not_called()
            get.return_value.invoke.return_value = [app.Document(page_content="CV")]
            self.assertEqual(app.retriever_tool.invoke({"query": "test"}), "CV")
        result = app.get_company_infos.invoke({"company_name": "Example"})
        self.assertIn("fictives", result["source"])
