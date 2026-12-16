import copy
import unittest
from pathlib import Path

from src.boolean import search_and, search_not, search_or, search_phrase
from src.indexer import load_index
from src.textproc import preprocess


def make_index():
    """Tiny collection (already preprocessed, so tests pass use_stemming=False).

    doc 1: aircraft wing design
    doc 2: aircraft engine
    doc 3: wing engine design
    doc 4: wing wing design
    """
    return {
        "aircraft": {
            "1": {"positions": [0], "frequency": 1},
            "2": {"positions": [0], "frequency": 1},
        },
        "wing": {
            "1": {"positions": [1], "frequency": 1},
            "3": {"positions": [0], "frequency": 1},
            "4": {"positions": [0, 1], "frequency": 2},
        },
        "design": {
            "1": {"positions": [2], "frequency": 1},
            "3": {"positions": [2], "frequency": 1},
            "4": {"positions": [2], "frequency": 1},
        },
        "engine": {
            "2": {"positions": [1], "frequency": 1},
            "3": {"positions": [1], "frequency": 1},
        },
    }


class TestAndSearch(unittest.TestCase):
    def setUp(self):
        self.index = make_index()

    def test_intersection_of_terms(self):
        self.assertEqual(
            search_and("aircraft wing", self.index, use_stemming=False), ["1"]
        )

    def test_single_term(self):
        self.assertEqual(
            search_and("wing", self.index, use_stemming=False), ["1", "3", "4"]
        )

    def test_unknown_term_returns_empty(self):
        self.assertEqual(
            search_and("aircraft zzz", self.index, use_stemming=False), []
        )

    def test_empty_query_returns_empty(self):
        self.assertEqual(search_and("", self.index, use_stemming=False), [])
        self.assertEqual(search_and("the of", self.index, use_stemming=False), [])

    def test_does_not_mutate_index(self):
        before = copy.deepcopy(self.index)
        search_and("aircraft wing", self.index, use_stemming=False)
        self.assertEqual(self.index, before)


class TestOrSearch(unittest.TestCase):
    def setUp(self):
        self.index = make_index()

    def test_union_of_terms(self):
        self.assertEqual(
            search_or("aircraft engine", self.index, use_stemming=False),
            ["1", "2", "3"],
        )

    def test_single_term(self):
        self.assertEqual(
            search_or("engine", self.index, use_stemming=False), ["2", "3"]
        )

    def test_unknown_term_ignored(self):
        self.assertEqual(
            search_or("aircraft zzz", self.index, use_stemming=False), ["1", "2"]
        )

    def test_empty_query_returns_empty(self):
        self.assertEqual(search_or("", self.index, use_stemming=False), [])


class TestNotSearch(unittest.TestCase):
    def setUp(self):
        self.index = make_index()

    def test_excludes_matching_documents(self):
        # wing: {1, 3, 4} minus engine: {2, 3} -> {1, 4}
        self.assertEqual(
            search_not("wing", "engine", self.index, use_stemming=False), ["1", "4"]
        )

    def test_multiple_include_terms_use_and(self):
        # aircraft AND wing -> {1}; excluding design removes it.
        self.assertEqual(
            search_not("aircraft wing", "design", self.index, use_stemming=False),
            [],
        )

    def test_multiple_exclude_terms_use_or(self):
        # include wing AND design -> {1, 3, 4}; exclude engine OR aircraft
        # -> {1, 2, 3}; the difference leaves only document 4.
        self.assertEqual(
            search_not("wing design", "engine aircraft", self.index, use_stemming=False),
            ["4"],
        )

    def test_unknown_exclude_keeps_results(self):
        self.assertEqual(
            search_not("wing", "zzz", self.index, use_stemming=False), ["1", "3", "4"]
        )

    def test_empty_include_returns_empty(self):
        self.assertEqual(
            search_not("", "wing", self.index, use_stemming=False), []
        )


class TestPhraseSearch(unittest.TestCase):
    def setUp(self):
        self.index = make_index()

    def test_consecutive_terms_in_order(self):
        self.assertEqual(
            search_phrase("aircraft wing", self.index, use_stemming=False), ["1"]
        )

    def test_terms_must_be_adjacent(self):
        # doc 4 has wing at 0/1 and design at 2, so "wing design" matches
        # through the wing at position 1, while doc 1 matches at 1-2.
        self.assertEqual(
            search_phrase("wing design", self.index, use_stemming=False), ["1", "4"]
        )

    def test_wrong_order_does_not_match(self):
        self.assertEqual(
            search_phrase("wing aircraft", self.index, use_stemming=False), []
        )

    def test_non_adjacent_terms_do_not_match(self):
        # aircraft and design both occur in doc 1 but not next to each other.
        self.assertEqual(
            search_phrase("aircraft design", self.index, use_stemming=False), []
        )

    def test_single_term_phrase_matches_postings(self):
        self.assertEqual(
            search_phrase("engine", self.index, use_stemming=False), ["2", "3"]
        )

    def test_unknown_term_returns_empty(self):
        self.assertEqual(
            search_phrase("aircraft zzz", self.index, use_stemming=False), []
        )

    def test_empty_phrase_returns_empty(self):
        self.assertEqual(search_phrase("", self.index, use_stemming=False), [])

    def test_stemming_is_applied_to_phrase(self):
        # "wings designed" -> "wing design", which matches docs 1 and 4.
        self.assertEqual(
            search_phrase("wings designed", self.index, use_stemming=True), ["1", "4"]
        )


class TestDocumentOrdering(unittest.TestCase):
    def test_numeric_ids_are_sorted_numerically(self):
        index = {
            "term": {
                "10": {"positions": [0], "frequency": 1},
                "2": {"positions": [0], "frequency": 1},
                "1": {"positions": [0], "frequency": 1},
            }
        }
        self.assertEqual(
            search_or("term", index, use_stemming=False), ["1", "2", "10"]
        )


class TestAgainstCranfieldIndex(unittest.TestCase):
    """Integration checks against the saved 1,400-document index."""

    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parents[1] / "Data" / "inverted_index.json"
        if not path.exists():
            raise unittest.SkipTest("saved Cranfield index not available")
        cls.index = load_index(str(path))

    def test_and_returns_only_documents_with_all_terms(self):
        first, second = preprocess("aircraft wing")
        results = set(search_and("aircraft wing", self.index))
        expected = set(self.index[first]) & set(self.index[second])
        self.assertTrue(results)
        self.assertEqual(results, expected)

    def test_or_is_union_of_both_terms(self):
        first, second = preprocess("aircraft wing")
        results = set(search_or("aircraft wing", self.index))
        expected = set(self.index[first]) | set(self.index[second])
        self.assertEqual(results, expected)

    def test_not_removes_excluded_documents(self):
        included_term, excluded_term = preprocess("wing engine")
        results = set(search_not("wing", "engine", self.index))
        expected = set(self.index[included_term]) - set(self.index[excluded_term])
        self.assertEqual(results, expected)

    def test_phrase_uses_positions(self):
        terms = preprocess("boundary layer control")
        results = search_phrase("boundary layer control", self.index)
        self.assertIn("1", results)
        # Every returned document really stores the terms consecutively.
        for doc_id in results:
            positions = [set(self.index[term][doc_id]["positions"]) for term in terms]
            self.assertTrue(
                any(
                    start + 1 in positions[1] and start + 2 in positions[2]
                    for start in positions[0]
                )
            )


if __name__ == "__main__":
    unittest.main()
