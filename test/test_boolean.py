import copy
import unittest
from pathlib import Path

from src.boolean import (
    BooleanQueryError,
    BooleanSearcher,
    and_query,
    or_query,
    phrase_pair_query,
    search_and,
    search_not,
    search_or,
    search_phrase,
    terms_of,
)
from src.indexer import load_documents, load_index
from src.textproc import STOP_WORDS, stemmer, tokenize


def make_index():
    """Tiny collection (already preprocessed, so tests pass use_stemming=False).

    doc 1: aircraft wing design
    doc 2: aircraft engine
    doc 3: wing engine design
    doc 4: wing wing design
    doc 5: rate of change   (positions 0 and 2: "of" is a stop word)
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
        "rate": {
            "5": {"positions": [0], "frequency": 1},
        },
        "change": {
            "5": {"positions": [2], "frequency": 1},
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

    def test_empty_include_without_universe_returns_empty(self):
        self.assertEqual(
            search_not("", "wing", self.index, use_stemming=False), []
        )

    def test_standalone_not_with_universe(self):
        # universe {1..5} minus wing {1, 3, 4} -> {2, 5}
        self.assertEqual(
            search_not(
                "", "wing", self.index, use_stemming=False,
                all_doc_ids=range(1, 6),
            ),
            ["2", "5"],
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

    def test_stop_word_gap_is_respected(self):
        # "rate of change" has a gap of two between rate and change.
        self.assertEqual(
            search_phrase("rate of change", self.index, use_stemming=False), ["5"]
        )

    def test_phrase_without_stop_word_does_not_match_across_gap(self):
        # "rate change" needs positions one apart, but the gap is two.
        self.assertEqual(
            search_phrase("rate change", self.index, use_stemming=False), []
        )

    def test_leading_stop_word_is_ignored(self):
        self.assertEqual(
            search_phrase("of change", self.index, use_stemming=False), ["5"]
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


class TestBooleanSearcher(unittest.TestCase):
    def setUp(self):
        self.index = make_index()
        self.s = BooleanSearcher(
            self.index, all_doc_ids=range(1, 6), use_stemming=False
        )

    def ids(self, query):
        return sorted(self.s.search_set(query), key=int)

    def test_single_term(self):
        self.assertEqual(self.ids("wing"), ["1", "3", "4"])

    def test_stemming_switch(self):
        stemmed = BooleanSearcher(
            self.index, all_doc_ids=range(1, 6), use_stemming=True
        )
        self.assertEqual(sorted(stemmed.search_set("wings"), key=int), ["1", "3", "4"])
        self.assertEqual(sorted(stemmed.search_set("designs"), key=int), ["1", "3", "4"])

    def test_and_or_not(self):
        self.assertEqual(self.ids("wing AND design"), ["1", "3", "4"])
        self.assertEqual(self.ids("wing AND engine"), ["3"])
        self.assertEqual(self.ids("wing OR engine"), ["1", "2", "3", "4"])
        self.assertEqual(self.ids("wing NOT design"), [])
        self.assertEqual(self.ids("NOT wing"), ["2", "5"])

    def test_implicit_and_and_precedence(self):
        self.assertEqual(self.ids("aircraft wing"), ["1"])
        # AND binds tighter than OR: engine OR (wing AND design).
        self.assertEqual(self.ids("engine OR wing AND design"), ["1", "2", "3", "4"])
        self.assertEqual(self.ids("(engine OR wing) AND design"), ["1", "3", "4"])

    def test_phrase_requires_adjacency_and_order(self):
        self.assertEqual(self.ids('"aircraft wing"'), ["1"])
        self.assertEqual(self.ids('"wing aircraft"'), [])
        self.assertEqual(self.ids('"rate of change"'), ["5"])
        self.assertEqual(self.ids('"rate change"'), [])

    def test_stop_words_and_unknown_terms(self):
        self.assertEqual(self.ids("the"), [])
        self.assertEqual(self.ids("the AND wing"), ["1", "3", "4"])
        self.assertEqual(self.ids("zzzz"), [])
        self.assertEqual(self.ids(""), [])

    def test_malformed_queries(self):
        for bad in ("(wing", "wing AND", "AND wing", "wing )"):
            with self.assertRaises(BooleanQueryError, msg=bad):
                self.s.search_set(bad)

    def test_search_output_shape(self):
        self.assertEqual(
            self.s.search("wing"), [("1", 1.0), ("3", 1.0), ("4", 1.0)]
        )
        self.assertEqual(len(self.s.search("wing", top_k=1)), 1)

    def test_universe_defaults_to_indexed_documents(self):
        searcher = BooleanSearcher(self.index, use_stemming=False)
        self.assertEqual(sorted(searcher.search_set("NOT wing"), key=int), ["2", "5"])


class TestQueryBuilders(unittest.TestCase):
    def test_terms_of(self):
        text = "what is the boundary layer of the wings"
        self.assertEqual(terms_of(text), ["boundari", "layer", "wing"])

    def test_and_or_builders(self):
        text = "what is the boundary layer of the wings"
        self.assertEqual(and_query(text), "boundari AND layer AND wing")
        self.assertEqual(or_query(text), "boundari OR layer OR wing")

    def test_phrase_pair_builder(self):
        text = "what is the boundary layer of the wings"
        self.assertEqual(phrase_pair_query(text), '"boundary layer"')

    def test_empty_text(self):
        self.assertEqual(and_query("the of"), "")
        self.assertEqual(or_query("the of"), "")
        self.assertEqual(phrase_pair_query("the of"), "")


class TestPhraseAgainstBruteForce(unittest.TestCase):
    """Cross-check phrase search on the real collection with a naive scan."""

    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1]
        index_path = root / "Data" / "inverted_index.json"
        documents_path = root / "Data" / "cran.all.1400"
        if not index_path.exists() or not documents_path.exists():
            raise unittest.SkipTest("Cranfield data not available")
        cls.documents = load_documents(str(documents_path))
        cls.searcher = BooleanSearcher(
            load_index(str(index_path)), all_doc_ids=cls.documents.keys()
        )

    def brute(self, phrase):
        wanted = [stemmer.stem(token) for token in tokenize(phrase)]
        found = set()
        for doc_id, document in self.documents.items():
            tokens = tokenize(document["title"] + " " + document["text"])
            stems = [stemmer.stem(token) for token in tokens]
            for start in range(len(stems) - len(wanted) + 1):
                if all(
                    stems[start + offset] == wanted[offset]
                    for offset in range(len(wanted))
                ):
                    found.add(doc_id)
                    break
        return found

    def test_real_collection(self):
        for phrase in ("boundary layer", "heat conduction", "mach number",
                       "supersonic flow"):
            self.assertEqual(
                self.searcher.search_set('"{}"'.format(phrase)),
                self.brute(phrase),
                phrase,
            )

    def test_stop_word_phrase_against_brute_force(self):
        phrase = "rate of change"
        self.assertEqual(
            self.searcher.search_set('"{}"'.format(phrase)),
            self.brute(phrase),
        )


if __name__ == "__main__":
    unittest.main()
