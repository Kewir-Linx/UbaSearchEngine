"""Boolean and phrase search over the UBaSearch inverted index (Stage 3).

The module works with the inverted-index format produced by ``indexer.py``:

    index[term][doc_id] = {"positions": [int, ...], "frequency": int}

``doc_id`` values are strings. Query text is passed through the shared
``preprocess`` pipeline (lowercase, tokenise, remove stop words, optional
stemming) so query terms match the indexed terms.

Public API
----------
search_and(query, index, use_stemming=True)
    Documents containing every query term (set intersection).

search_or(query, index, use_stemming=True)
    Documents containing at least one query term (set union).

search_not(include_query, exclude_query, index, use_stemming=True)
    Documents matching the include query minus documents matching the
    exclude query (``aircraft NOT engine``).

search_phrase(phrase, index, use_stemming=True)
    Documents where the phrase terms occur consecutively and in order,
    checked with the stored term positions.

Every function returns a list of document IDs sorted in numeric order
when the IDs are numeric strings.
"""

from typing import Dict, Iterable, List, Union

try:  # when imported as part of the package
    from .textproc import preprocess
except ImportError:  # when src/ is on sys.path
    from textproc import preprocess


QueryInput = Union[str, Iterable[str]]


def _terms(query: QueryInput, use_stemming: bool) -> List[str]:
    """Turn a raw query (or an already-tokenised one) into search terms."""
    if isinstance(query, str):
        return preprocess(query, use_stemming=use_stemming)
    return list(query)


def _sort_doc_ids(doc_ids: Iterable[str]) -> List[str]:
    """Sort numeric document IDs numerically, others lexicographically."""
    def key(doc_id: str):
        text = str(doc_id)
        if text.isdigit():
            return (0, int(text))
        return (1, text)

    return sorted(doc_ids, key=key)


def _docs_for(term: str, index: Dict[str, Dict[str, dict]]) -> set:
    """Return the set of document IDs containing ``term``."""
    return set(index.get(term, {}))


def search_and(
    query: QueryInput,
    index: Dict[str, Dict[str, dict]],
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
    index: Dict[str, Dict[str, dict]],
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
    index: Dict[str, Dict[str, dict]],
    use_stemming: bool = True,
) -> List[str]:
    """Return documents matching ``include_query`` but not ``exclude_query``.

    Multiple include terms use AND semantics (all must be present), while
    multiple exclude terms use OR semantics (any one excludes the document).
    """
    included = set(search_and(include_query, index, use_stemming=use_stemming))
    if not included:
        return []

    excluded = set(search_or(exclude_query, index, use_stemming=use_stemming))
    return _sort_doc_ids(included - excluded)


def search_phrase(
    phrase: QueryInput,
    index: Dict[str, Dict[str, dict]],
    use_stemming: bool = True,
) -> List[str]:
    """Return documents where ``phrase`` terms are consecutive and in order.

    Positions recorded by the indexer are token positions in the original
    token stream, so a term that follows another immediately must occupy the
    next position. Stop words are not indexed, therefore a phrase only matches
    when its (preprocessed) terms are directly adjacent in the source text.
    """
    terms = _terms(phrase, use_stemming)
    if not terms:
        return []

    for term in terms:
        if term not in index:
            return []

    candidates = set(index[terms[0]])
    for term in terms[1:]:
        candidates.intersection_update(index[term])
        if not candidates:
            return []

    matches = []
    for doc_id in candidates:
        position_sets = [
            set(index[term][doc_id]["positions"]) for term in terms
        ]
        for start in position_sets[0]:
            if all(
                (start + offset) in position_sets[offset]
                for offset in range(1, len(terms))
            ):
                matches.append(doc_id)
                break

    return _sort_doc_ids(matches)


if __name__ == "__main__":
    # Run from the project root with:  python -m src.boolean
    from .indexer import load_documents, load_index

    documents = load_documents("Data/cran.all.1400")
    index = load_index("Data/inverted_index.json")

    examples = [
        ("AND", lambda: search_and("boundary layer flow", index)),
        ("OR", lambda: search_or("aircraft wing", index)),
        ("NOT", lambda: search_not("wing", "engine", index)),
        ("PHRASE", lambda: search_phrase("boundary layer", index)),
    ]
    for label, run in examples:
        doc_ids = run()
        print(f"{label}: {len(doc_ids)} document(s), first: {doc_ids[:10]}")
        for doc_id in doc_ids[:3]:
            print(f"  [{doc_id}] {documents[doc_id]['title'].strip()}")
