import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from grounded_kb import (
    DEFAULT_KB, DEFAULT_QUESTIONS, KnowledgeIndex, evaluate, load_documents, tokens, features
)


class IndexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = KnowledgeIndex(load_documents())

    def test_tokens_accent_and_stopwords(self):
        self.assertEqual(tokens("A conexão de VPN está indisponível"), ["conexao", "vpn", "indisponivel"])

    def test_features_capture_typo_fragments(self):
        self.assertTrue(set(features("printer")) & set(features("printng")))

    def test_source_grounded_bm25(self):
        response = self.index.search("HTTP 429 retry after", "bm25")
        self.assertEqual(response["answer_source"], "KB-03")
        self.assertEqual(response["answer"], response["sources"][0]["excerpt"])
        self.assertFalse(response["abstained"])

    def test_vector_typo(self):
        response = self.index.search("Printng device queu stalled", "vector")
        self.assertEqual(response["answer_source"], "KB-06")

    def test_unsupported_abstains(self):
        for mode in ("bm25", "vector"):
            with self.subTest(mode=mode):
                response = self.index.search("What is the orbit of Neptune?", mode)
                self.assertTrue(response["abstained"])
                self.assertEqual(response["sources"], [])
                self.assertNotIn("answer_source", response)

    def test_top_k_validation(self):
        for k in (0, 11, True, False, 2.5, "2", None):
            with self.assertRaises(ValueError):
                self.index.search("VPN", top_k=k)
        with self.assertRaises(ValueError):
            self.index.search("VPN", mode="invalid")

    def test_query_length_validation(self):
        for q in (" ", "a" * 501):
            with self.assertRaises(ValueError):
                self.index.search(q)

    def test_rank_order(self):
        result = self.index.search("Backup file verification integrity", top_k=2)
        scores = [item["score"] for item in result["sources"]]
        self.assertLessEqual(len(scores), 2)
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_benchmark_real_counts(self):
        questions = json.loads(DEFAULT_QUESTIONS.read_text(encoding="utf-8"))
        bm25 = evaluate(self.index, questions, "bm25")
        vector = evaluate(self.index, questions, "vector")
        self.assertEqual((bm25["questions"], bm25["answerable"], bm25["unanswerable"]), (32, 24, 8))
        self.assertEqual((bm25["top1_correct"], bm25["recall_at_3_count"], bm25["unanswerable_abstained"]), (22, 22, 5))
        self.assertEqual((vector["top1_correct"], vector["recall_at_3_count"], vector["unanswerable_abstained"]), (24, 24, 5))
        self.assertEqual(vector["unsupported_answers"], 3)

    def test_unknown_expected_source(self):
        for expected in ("unknown", ["KB-01"], {"source": "KB-01"}):
            with self.subTest(expected=expected), self.assertRaises(ValueError):
                evaluate(self.index, [{"question": "VPN issue", "expected": expected}], "vector")

    def test_corpus_duplicate_rejected(self):
        docs = json.loads(DEFAULT_KB.read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "kb.json"
            path.write_text(json.dumps([docs[0], docs[0]]), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                load_documents(path)

    def test_cli_json(self):
        script = DEFAULT_KB.parent.parent / "grounded_kb.py"
        result = subprocess.run([sys.executable, str(script), "search", "restore backup checksum"],
                                check=True, capture_output=True, text=True)
        data = json.loads(result.stdout)
        self.assertEqual(data["answer_source"], "KB-04")


if __name__ == "__main__":
    unittest.main()
