"""Boolean and phrase search over the UBaSearch inverted index (Stage 3).

The module works with the inverted-index format produced by ``indexer.py``:

    index[term][doc_id] = {"positions": [int, ...], "frequency": int}

``doc_id`` values are strings. Query text is passed through the same
preprocessing as the documents (lower-case, tokenise, remove stop words,
optional Porter stemming) so query terms match the indexed terms.

Two APIs are provided.

Simple function API
-------------------
search_and(query, index, use_stemming=True)
    Documents containing every query term (set intersection).
search_or(query, index, use_stemming=True)
    Documents containing at least one query term (set union).
search_not(include_query, exclude_query, index, use_stemming=True,
           all_doc_ids=None)
    Documents matching the include query minus documents matching the
    exclude query (``aircraft NOT engine``). When ``include_query`` is empty
    and ``all_doc_ids`` is supplied, the whole collection is the positive set,
    which allows a standalone ``NOT``.
search_phrase(phrase, index, use_stemming=True)
    Documents where the phrase terms occur consecutively and in order.

Query-language API
------------------
BooleanSearcher(index, all_doc_ids=None, use_stemming=True)
    Parses a Boolean query string with ``AND``, ``OR``, ``NOT``, implicit
    AND, parentheses and quoted phrases. Operators must be upper-case;
    precedence is ``NOT > AND > OR``.

Every function returns a list of document IDs sorted in numeric order when
the IDs are numeric strings. ``BooleanSearcher.search`` returns
``[(doc_id, 1.0), ...]`` so it has the same shape as the ranked systems.
"""

import re
from typing import Dict, Iterable, List, Optional, Set, Union

try:  # when imported as part of the package
    from .textproc import STOP_WORDS, stemmer, tokenize
except ImportError:  # when src/ is on sys.path
    from textproc import STOP_WORDS, stemmer, tokenize


QueryInput = Union[str, Iterable[str]]
Index = Dict[str, Dict[str, dict]]

_TOKEN = re.compile(r'"[^"]*"|\(|\)|[^\s()"]+')
_OPERATORS = {"AND", "OR", "NOT"}


class BooleanQueryError(ValueError):
    """Raised for a malformed Boolean query (e.g. unbalanced brackets)."""


def _sort_doc_ids(doc_ids: Iterable[str]) -> List[str]:
    """Sort numeric document IDs numerically, others lexicographically."""
    def key(doc_id: str):
        text = str(doc_id)
        if text.isdigit():
            return (0, int(text))
        return (1, text)

    return sorted(doc_ids, key=key)


def _stem_terms(text: str, use_stemming: bool = True) -> List[str]:
    """Tokenise, drop stop words and optionally stem a piece of text."""
    return [
        stemmer.stem(token) if use_stemming else token
        for token in tokenize(text)
        if token not in STOP_WORDS
    ]


def _terms(query: QueryInput, use_stemming: bool) -> List[str]:
    """Turn a raw query (or an already-tokenised one) into search terms."""
    if isinstance(query, str):
        return _stem_terms(query, use_stemming)
    return list(query)


def _docs_for(term: str, index: Index) -> Set[str]:
    """Return the set of document IDs containing ``term``."""
    return set(index.get(term, {}))


def _phrase_parts(phrase: str, use_stemming: bool):
    """Return ``(offset, term)`` pairs for the indexable words of ``phrase``.

    Offsets are token positions in the original phrase, so a stop word inside
    the phrase leaves a gap that the phrase matcher must reproduce.
    """
    parts = []
    for offset, token in enumerate(tokenize(phrase)):
        if token in STOP_WORDS:
            continue
        term = stemmer.stem(token) if use_stemming else token
        parts.append((offset, term))
    return parts


def _phrase_match(
    phrase: str, index: Index, use_stemming: bool
) -> Optional[Set[str]]:
    """Return matching documents, or ``None`` when the phrase has no term."""
    parts = _phrase_parts(phrase, use_stemming)
    if not parts:
        return None

    candidates = None
    for _, term in parts:
        documents = _docs_for(term, index)
        candidates = documents if candidates is None else candidates & documents
        if not candidates:
            return set()

    first_offset, first_term = parts[0]
    matches = set()
    for doc_id in candidates:
        later = [
            (offset - first_offset, set(index[term][doc_id]["positions"]))
            for offset, term in parts[1:]
        ]
        for start in index[first_term][doc_id]["positions"]:
            if all(start + shift in positions for shift, positions in later):
                matches.add(doc_id)
                break
    return matches


def search_and(
    query: QueryInput,
    index: Index,
    use_stemming: bool = True,
) -> List[str]:
    """Return documents that contain every term in ``query``."""
    terms = _terms(query, use_stemming)
    if not terms:
        return []

    document_sets = [_docs_for(term, index) for term in terms]
    if any(not documents for documents in document_sets):
        return []

    result = document_sets[0].intersection(*document_sets[1:])
    return _sort_doc_ids(result)


def search_or(
    query: QueryInput,
    index: Index,
    use_stemming: bool = True,
) -> List[str]:
    """Return documents that contain at least one term in ``query``."""
    terms = _terms(query, use_stemming)
    if not terms:
        return []

    result = set()
    for term in terms:
        result.update(index.get(term, {}))
    return _sort_doc_ids(result)


def search_not(
    include_query: QueryInput,
    exclude_query: QueryInput,
    index: Index,
    use_stemming: bool = True,
    all_doc_ids: Optional[Iterable[str]] = None,
) -> List[str]:
    """Return documents matching ``include_query`` but not ``exclude_query``.

    Multiple include terms use AND semantics (all must be present), while
    multiple exclude terms use OR semantics (any one excludes the document).
    When ``include_query`` has no searchable term and ``all_doc_ids`` is
    given, every document is considered, so a standalone NOT is possible.
    """
    if _terms(include_query, use_stemming):
        included = set(search_and(include_query, index, use_stemming=use_stemming))
    elif all_doc_ids is not None:
        included = {str(doc_id) for doc_id in all_doc_ids}
    else:
        return []

    if not included:
        return []

    excluded = set(search_or(exclude_query, index, use_stemming=use_stemming))
    return _sort_doc_ids(included - excluded)


def search_phrase(
    phrase: QueryInput,
    index: Index,
    use_stemming: bool = True,
) -> List[str]:
    """Return documents where ``phrase`` terms are consecutive and in order.

    Positions recorded by the indexer are token positions in the original
    token stream, before stop words are removed. The matcher reproduces those
    offsets, so ``"rate of change"`` matches even though ``of`` is not indexed,
    while ``"rate change"`` does not (its gap is two, not one).
    """
    if not isinstance(phrase, str):
        phrase = " ".join(str(term) for term in phrase)
    result = _phrase_match(phrase, index, use_stemming)
    return [] if result is None else _sort_doc_ids(result)


class BooleanSearcher:
    """Boolean/phrase searcher with a small query language.

    Operators (upper-case): ``AND``, ``OR``, ``NOT``. Adjacent operands are
    joined with an implicit AND, ``( ... )`` groups expressions and
    ``"quoted text"`` performs an exact phrase search. Precedence is
    ``NOT > AND > OR``.
    """

    def __init__(
        self,
        index: Index,
        all_doc_ids: Optional[Iterable[str]] = None,
        use_stemming: bool = True,
    ):
        self.index = index
        self.use_stemming = use_stemming
        if all_doc_ids is None:
            self.universe = {
                doc_id for postings in index.values() for doc_id in postings
            }
        else:
            self.universe = {str(doc_id) for doc_id in all_doc_ids}
        self._tokens: List[str] = []
        self._pos = 0

    def term_docs(self, term: str) -> Set[str]:
        return _docs_for(term, self.index)

    def phrase_docs(self, phrase: str) -> Optional[Set[str]]:
        return _phrase_match(phrase, self.index, self.use_stemming)

    def search_set(self, query: str) -> Set[str]:
        """Return the matching document IDs for a Boolean query string."""
        tokens = _TOKEN.findall(query)
        if not tokens:
            return set()
        self._tokens, self._pos = tokens, 0
        result = self._parse_or()
        if self._pos != len(tokens):
            raise BooleanQueryError(
                "unexpected {!r}".format(tokens[self._pos])
            )
        return set() if result is None else result

    def search(self, query: str, top_k: Optional[int] = None):
        """Return ``[(doc_id, 1.0), ...]`` ordered by document number."""
        docs = _sort_doc_ids(self.search_set(query))
        ranked = [(doc_id, 1.0) for doc_id in docs]
        return ranked[:top_k] if top_k else ranked

    def _peek(self):
        return self._tokens[self._pos] if self._pos < len(self._tokens) else None

    def _parse_or(self):
        left = self._parse_and()
        while self._peek() == "OR":
            self._pos += 1
            left = self._combine(left, self._parse_and(), "or")
        return left

    def _parse_and(self):
        left = self._parse_not()
        while True:
            nxt = self._peek()
            if nxt == "AND":
                self._pos += 1
            elif nxt is None or nxt in ("OR", ")"):
                return left
            left = self._combine(left, self._parse_not(), "and")

    def _parse_not(self):
        if self._peek() == "NOT":
            self._pos += 1
            operand = self._parse_not()
            return None if operand is None else self.universe - operand
        return self._parse_atom()

    def _parse_atom(self):
        token = self._peek()
        if token is None or token in _OPERATORS or token == ")":
            raise BooleanQueryError(
                "operand expected near {!r}".format(token)
            )
        self._pos += 1
        if token == "(":
            inner = self._parse_or()
            if self._peek() != ")":
                raise BooleanQueryError("missing closing bracket")
            self._pos += 1
            return inner
        if token.startswith('"'):
            return self.phrase_docs(token.strip('"'))

        terms = _stem_terms(token, self.use_stemming)
        if not terms:
            return None  # stop word: ignored
        documents = _docs_for(terms[0], self.index)
        for extra in terms[1:]:  # e.g. "high-speed" -> both words
            documents &= _docs_for(extra, self.index)
        return documents

    @staticmethod
    def _combine(left, right, op):
        if left is None:
            return right
        if right is None:
            return left
        return left & right if op == "and" else left | right


def terms_of(text: str, use_stemming: bool = True) -> List[str]:
    """Unique stemmed non-stop-word terms of a natural-language query."""
    return list(dict.fromkeys(_stem_terms(text, use_stemming)))


def and_query(text: str, use_stemming: bool = True) -> str:
    """Build an AND query from natural-language text."""
    return " AND ".join(terms_of(text, use_stemming))


def or_query(text: str, use_stemming: bool = True) -> str:
    """Build an OR query from natural-language text."""
    return " OR ".join(terms_of(text, use_stemming))


def phrase_pair_query(text: str) -> str:
    """OR of every adjacent word pair as an exact phrase.

    ``"boundary layer" OR "layer flow" ...`` uses the original word order and
    keeps only pairs whose words are both non-stop-words.
    """
    words = tokenize(text)
    pairs = [
        '"{} {}"'.format(first, second)
        for first, second in zip(words, words[1:])
        if first not in STOP_WORDS and second not in STOP_WORDS
    ]
    return " OR ".join(dict.fromkeys(pairs))


if __name__ == "__main__":
    # Run from the project root with:  python -m src.boolean
    from .indexer import load_documents, load_index

    documents = load_documents("Data/cran.all.1400")
    index = load_index("Data/inverted_index.json")
    searcher = BooleanSearcher(index, all_doc_ids=documents.keys())

    examples = [
        ("AND", lambda: search_and("boundary layer flow", index)),
        ("OR", lambda: search_or("aircraft wing", index)),
        ("NOT", lambda: search_not("wing", "engine", index)),
        ("PHRASE", lambda: search_phrase("boundary layer", index)),
        ("PHRASE (stop-word gap)", lambda: search_phrase("rate of change", index)),
        ("QUERY", lambda: sorted(searcher.search_set("wing AND NOT engine"), key=int)),
        ("NOT (standalone)", lambda: sorted(searcher.search_set("NOT wing"), key=int)),
    ]
    for label, run in examples:
        doc_ids = run()
        print(f"{label}: {len(doc_ids)} document(s), first: {doc_ids[:10]}")
        for doc_id in doc_ids[:3]:
            print(f"  [{doc_id}] {documents[doc_id]['title'].strip()}")
