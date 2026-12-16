import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.evaluation import (average_precision, dcg_at_k, evaluate_query,
                            evaluate_system, ndcg_at_k, precision_at_k,
                            summarise, to_doc_ids)
from src.tfidf import TFIDFRanker


class TestMetrics(unittest.TestCase):

    def test_precision_at_k(self):
        ranked = [1, 2, 3, 4, 5]
        self.assertAlmostEqual(precision_at_k(ranked, {1, 3, 9}, k=5), 2 / 5)
        self.assertAlmostEqual(precision_at_k(ranked, {1, 3}, k=2), 1 / 2)

    def test_precision_divides_by_k_when_few_results(self):
        self.assertAlmostEqual(precision_at_k([1, 2], {1, 2}, k=10), 0.2)

    def test_precision_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            precision_at_k([1], {1}, k=0)

    def test_average_precision_hand_example(self):
        # relevant {1,3,6}; hits at ranks 1 and 3 -> (1/1 + 2/3) / 3
        self.assertAlmostEqual(average_precision([1, 2, 3, 4, 5], {1, 3, 6}),
                               (1 + 2 / 3) / 3)

    def test_average_precision_perfect_and_empty(self):
        self.assertAlmostEqual(average_precision([1, 2, 3], {1, 2, 3}), 1.0)
        self.assertEqual(average_precision([1, 2], set()), 0.0)
        self.assertEqual(average_precision([], {1}), 0.0)

    def test_dcg(self):
        self.assertAlmostEqual(dcg_at_k([3, 2, 1], 3),
                               3 + 2 / math.log2(3) + 1 / 2)

    def test_ndcg_perfect_ranking_is_one(self):
        judgments = {10: 1, 11: 2, 12: 4}          # gains 4, 3, 1
        self.assertAlmostEqual(ndcg_at_k([10, 11, 12], judgments, k=10), 1.0)

    def test_ndcg_hand_example(self):
        judgments = {10: 1, 11: 2}                  # gains 4, 3
        ranked = [99, 11, 10]                       # 0, 3, 4
        dcg = 3 / math.log2(3) + 4 / math.log2(4)
        idcg = 4 + 3 / math.log2(3)
        self.assertAlmostEqual(ndcg_at_k(ranked, judgments, k=10), dcg / idcg)

    def test_ndcg_minus_one_is_top_grade(self):
        # -1 and 1 both mean "complete answer".
        self.assertAlmostEqual(ndcg_at_k([5], {5: -1, 6: 1}, k=1), 1.0)

    def test_ndcg_cutoff_ignores_deeper_results(self):
        judgments = {1: 1}
        self.assertEqual(ndcg_at_k([9, 9, 1], judgments, k=2), 0.0)

    def test_string_ids_are_normalised(self):
        self.assertEqual(to_doc_ids([("12", 1.0), ("3", 0.5)]), [12, 3])
        m = evaluate_query([("1", 2.0), ("2", 1.0)], {1: 1}, k=10)
        self.assertAlmostEqual(m["AP"], 1.0)
        self.assertAlmostEqual(m["P@10"], 0.1)

    def test_summarise_and_evaluate_system(self):
        queries = {1: "wing", 2: "engine"}
        qrels = {1: {1: 1}, 2: {3: 1}}
        runs = {"wing": [("1", 1.0)], "engine": [("2", 1.0), ("3", 0.5)]}
        per_query = evaluate_system(lambda q: runs[q], queries, qrels, k=10)
        self.assertAlmostEqual(per_query[1]["AP"], 1.0)
        self.assertAlmostEqual(per_query[2]["AP"], 0.5)
        self.assertAlmostEqual(summarise(per_query)["MAP"], 0.75)


class TestTFIDF(unittest.TestCase):

    def setUp(self):
        self.index = {
            "wing":   {"1": {"positions": [0, 1], "frequency": 2},
                       "2": {"positions": [0], "frequency": 1}},
            "design": {"1": {"positions": [2], "frequency": 1}},
            "engine": {"3": {"positions": [0], "frequency": 1}},
        }
        self.ranker = TFIDFRanker(self.index, num_docs=3)

    def test_scores_sorted_and_bounded(self):
        results = self.ranker.search("wing design", use_stemming=False)
        scores = [s for _, s in results]
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertTrue(all(0 < s <= 1.0 + 1e-9 for s in scores))
        self.assertEqual(results[0][0], "1")

    def test_unknown_and_empty_queries(self):
        self.assertEqual(self.ranker.search("", use_stemming=False), [])
        self.assertEqual(self.ranker.search("zzzz", use_stemming=False), [])


if __name__ == "__main__":
    unittest.main()
