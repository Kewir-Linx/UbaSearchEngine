import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.feedback import RocchioFeedbackRanker
from src.ranking import BM25Ranker


def make_index():
    """Same tiny collection as test_ranking (already preprocessed)."""
    return {
        "wing":   {"1": {"positions": [0, 1], "frequency": 2},
                   "2": {"positions": [0],    "frequency": 1}},
        "design": {"1": {"positions": [2],    "frequency": 1}},
        "engine": {"3": {"positions": [0],    "frequency": 1}},
    }


class TestRocchioFeedback(unittest.TestCase):

    def setUp(self):
        self.ranker = BM25Ranker(make_index(), num_docs=3)

    def test_weighted_search_matches_plain_search(self):
        weighted = self.ranker.search_weighted(
            {"wing": 1.0, "design": 1.0}, top_k=2)
        plain = self.ranker.search("wing design", use_stemming=False, top_k=2)
        self.assertEqual([d for d, _ in weighted], [d for d, _ in plain])
        for (_, w), (_, p) in zip(weighted, plain):
            self.assertAlmostEqual(w, p)

    def test_expansion_adds_terms_from_feedback_documents(self):
        feedback = RocchioFeedbackRanker(
            self.ranker, feedback_docs=2, expansion_terms=10)
        expanded = feedback.expand_query("wing", use_stemming=False)
        # Top-2 feedback docs are 2 (wing) and 1 (wing, design).
        self.assertIn("wing", expanded)
        self.assertIn("design", expanded)
        self.assertGreater(expanded["wing"], expanded["design"])
        self.assertNotIn("engine", expanded)

    def test_search_returns_same_shape_as_bm25(self):
        feedback = RocchioFeedbackRanker(
            self.ranker, feedback_docs=2, expansion_terms=10)
        results = feedback.search("wing", use_stemming=False)
        self.assertEqual([d for d, _ in results], ["1", "2"])
        self.assertEqual(feedback.search("", use_stemming=False), [])


if __name__ == "__main__":
    unittest.main()
