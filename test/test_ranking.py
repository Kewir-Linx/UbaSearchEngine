import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.ranking import BM25Ranker, rank_bm25


def make_index():
    """
    Tiny collection (already preprocessed, so use_stemming=False in tests):
        doc 1: wing wing design   (length 3)
        doc 2: wing               (length 1)
        doc 3: engine             (length 1)
    N = 3, total tokens = 5, avgdl = 5/3
    """
    return {
        "wing":   {"1": {"positions": [0, 1], "frequency": 2},
                   "2": {"positions": [0],    "frequency": 1}},
        "design": {"1": {"positions": [2],    "frequency": 1}},
        "engine": {"3": {"positions": [0],    "frequency": 1}},
    }


def bm25_by_hand(f, doc_len, df, N=3, avgdl=5 / 3, k1=1.5, b=0.75):
    idf = math.log(1 + (N - df + 0.5) / (df + 0.5))
    return idf * f * (k1 + 1) / (f + k1 * (1 - b + b * doc_len / avgdl))


class TestBM25(unittest.TestCase):

    def setUp(self):
        self.ranker = BM25Ranker(make_index(), num_docs=3)

    def test_statistics(self):
        self.assertEqual(self.ranker.N, 3)
        self.assertEqual(self.ranker.doc_len["1"], 3)
        self.assertAlmostEqual(self.ranker.avgdl, 5 / 3)

    def test_score_matches_hand_calculation(self):
        results = dict(self.ranker.search("wing", use_stemming=False))
        self.assertAlmostEqual(results["1"], bm25_by_hand(2, 3, 2))
        self.assertAlmostEqual(results["2"], bm25_by_hand(1, 1, 2))

    def test_only_matching_documents_returned(self):
        results = self.ranker.search("engine", use_stemming=False)
        self.assertEqual([d for d, _ in results], ["3"])

    def test_sorted_descending(self):
        results = self.ranker.search("wing design", use_stemming=False)
        scores = [s for _, s in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertEqual(results[0][0], "1")   # matches both terms

    def test_rare_term_weighs_more(self):
        self.assertGreater(self.ranker.idf("design"), self.ranker.idf("wing"))

    def test_longer_document_penalised(self):
        # Same term frequency, longer document => lower score.
        idx = {"wing": {"1": {"positions": [0], "frequency": 1},
                        "2": {"positions": [0], "frequency": 1}},
               "pad":  {"2": {"positions": [1, 2, 3, 4], "frequency": 4}}}
        r = BM25Ranker(idx, num_docs=2)
        scores = dict(r.search("wing", use_stemming=False))
        self.assertGreater(scores["1"], scores["2"])

    def test_empty_and_unknown_queries(self):
        self.assertEqual(self.ranker.search("", use_stemming=False), [])
        self.assertEqual(self.ranker.search("   ", use_stemming=False), [])
        self.assertEqual(self.ranker.search("zzzz", use_stemming=False), [])

    def test_top_k(self):
        self.assertEqual(len(self.ranker.search("wing", use_stemming=False, top_k=1)), 1)

    def test_rank_bm25_wrapper(self):
        results = rank_bm25("wing", make_index(), num_docs=3, use_stemming=False)
        # Doc 2 is much shorter, so length normalisation ranks it first
        # (see test_score_matches_hand_calculation for the exact numbers).
        self.assertEqual([d for d, _ in results], ["2", "1"])


if __name__ == "__main__":
    unittest.main()
