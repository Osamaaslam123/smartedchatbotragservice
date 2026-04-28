"""
Unit tests for chatbot.py pipeline helpers.

Tests cover the pure-Python helpers that do not require an API token or GPU.
The LLM and vector-store creation steps are mocked so the test suite runs
fully offline without any external dependencies.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

# Ensure the project root is on the path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from chatbot import (
    EMBEDDING_MODEL,
    LLM_REPO_ID,
    PROMPT_TEMPLATE,
    _format_docs,
    get_answer,
    split_documents,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_document(content: str, page: int = 0):
    """Create a minimal LangChain-like Document stub."""
    doc = MagicMock()
    doc.page_content = content
    doc.metadata = {"page": page}
    return doc


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFormatDocs(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(_format_docs([]), "")

    def test_single_doc(self):
        doc = _make_document("Hello world")
        self.assertEqual(_format_docs([doc]), "Hello world")

    def test_multiple_docs(self):
        docs = [_make_document("First"), _make_document("Second")]
        result = _format_docs(docs)
        self.assertIn("First", result)
        self.assertIn("Second", result)
        self.assertEqual(result, "First\n\nSecond")


class TestSplitDocuments(unittest.TestCase):
    def _make_real_doc(self, content: str):
        from langchain_core.documents import Document

        return Document(page_content=content, metadata={"page": 0})

    def test_splits_long_text(self):
        long_text = "word " * 300  # ~1500 chars
        doc = self._make_real_doc(long_text)
        chunks = split_documents([doc], chunk_size=200, chunk_overlap=20)
        self.assertGreater(len(chunks), 1)

    def test_short_text_single_chunk(self):
        doc = self._make_real_doc("Short text.")
        chunks = split_documents([doc], chunk_size=500, chunk_overlap=50)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].page_content, "Short text.")


class TestGetAnswer(unittest.TestCase):
    def test_returns_answer_and_sources(self):
        source_doc = _make_document("Relevant context.", page=1)
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {
            "answer": "42",
            "source_documents": [source_doc],
        }

        result = get_answer(mock_chain, "What is the answer?")

        mock_chain.invoke.assert_called_once_with("What is the answer?")
        self.assertEqual(result["answer"], "42")
        self.assertEqual(len(result["source_documents"]), 1)

    def test_missing_keys_default_to_empty(self):
        mock_chain = MagicMock()
        mock_chain.invoke.return_value = {}

        result = get_answer(mock_chain, "question")

        self.assertEqual(result["answer"], "")
        self.assertEqual(result["source_documents"], [])


class TestGetLlmMissingToken(unittest.TestCase):
    def test_raises_when_token_missing(self):
        with patch.dict(os.environ, {}, clear=True):
            from chatbot import get_llm

            with self.assertRaises(EnvironmentError):
                get_llm()


class TestConstants(unittest.TestCase):
    def test_embedding_model_is_set(self):
        self.assertIsInstance(EMBEDDING_MODEL, str)
        self.assertTrue(len(EMBEDDING_MODEL) > 0)

    def test_llm_repo_id_is_set(self):
        self.assertIsInstance(LLM_REPO_ID, str)
        self.assertTrue(len(LLM_REPO_ID) > 0)

    def test_prompt_contains_placeholders(self):
        self.assertIn("{context}", PROMPT_TEMPLATE)
        self.assertIn("{question}", PROMPT_TEMPLATE)


if __name__ == "__main__":
    unittest.main()
