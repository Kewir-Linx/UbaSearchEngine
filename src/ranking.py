"""
BM25 ranked retrieval for UBaSearch (Stage 4).

Written to work with the group's inverted-index format (indexer.py):

    index[term][doc_id] = {"positions": [...], "frequency": int}

where doc_id is a string such as "1".

BM25 formula used:

    score(D, Q) = sum over unique query terms t of
        IDF(t) * f(t,D) * (k1 + 1)
                / ( f(t,D) + k1 * (1 - b + b * |D| / avgdl) )

    IDF(t) = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )

    f(t,D) = frequency of term t in document D
    |D|    = length of D in indexed tokens (after stop-word removal)
    avgdl  = average document length over the collection
    N      = number of documents in the collection
    df(t)  = number of documents containing t

Default parameters: k1 = 1.5, b = 0.75.

Output format (shared with TF-IDF so both can be evaluated the same way):
    [(doc_id, score), ...] sorted from highest to lowest score,
    where doc_id is a string and score is a float.
"""

import math
from collections import defaultdict

try:                                   # when imported as part of the package
    from .textproc import preprocess
except ImportError:                    # when src/ is on sys.path
    from textproc import preprocess

DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


class BM25Ranker:
    """BM25 ranker built once from a loaded inverted index."""

    def __init__(self, index, num_docs=None, k1=DEFAULT_K1, b=DEFAULT_B):
        """
        index    : inverted index {term: {doc_id: {"positions", "frequency"}}}
        num_docs : total number of documents in the collection (N).
                   Pass len(documents). If None, N is the number of
                   documents that appear in the index.
        k1, b    : BM25 parameters.
        """
        self.index = index
        self.k1 = k1
        self.b = b

        # Document lengths: sum of term frequencies per document.
        self.doc_len = defaultdict(int)
        for postings in index.values():
            for doc_id, entry in postings.items():
                self.doc_len[doc_id] += entry["frequency"]

        self.N = num_docs if num_docs is not None else len(self.doc_len)
        total_tokens = sum(self.doc_len.values())
        self.avgdl = total_tokens / self.N if self.N > 0 else 0.0

    def idf(self, term):
        """Inverse document frequency of a term (0 if the term is unknown)."""
        postings = self.index.get(term)
        if not postings:
            return 0.0
        df = len(postings)
        return math.log(1 + (self.N - df + 0.5) / (df + 0.5))

    def search(self, query, use_stemming=True, top_k=None):
        """Rank documents for a query. Returns [(doc_id, score), ...]."""
        if not query or not query.strip():
            return []
        if self.N == 0 or self.avgdl == 0:
            return []

        # Same preprocessing as the documents; each unique term counted once.
        terms = list(dict.fromkeys(preprocess(query, use_stemming=use_stemming)))
        return self.search_weighted({term: 1.0 for term in terms}, top_k=top_k)

    def search_weighted(self, term_weights, top_k=None):
        """Rank documents for a weighted term query {term: weight}.

        Used by pseudo-relevance feedback (Rocchio), where the expanded
        query gives every term its own weight. Each term keeps the BM25
        contribution of search(); the weight multiplies that contribution.
        Returns [(doc_id, score), ...].
        """
        if self.N == 0 or self.avgdl == 0:
            return []

        scores = defaultdict(float)
        for term, weight in term_weights.items():
            if weight <= 0:
                continue
            postings = self.index.get(term)
            if not postings:
                continue                      # unknown term: skip safely
            idf = self.idf(term)
            for doc_id, entry in postings.items():
                f = entry["frequency"]
                length_norm = 1 - self.b + self.b * self.doc_len[doc_id] / self.avgdl
                scores[doc_id] += (weight * idf * f * (self.k1 + 1)
                                   / (f + self.k1 * length_norm))

        # Highest score first; ties broken by document number for stable output.
        ranked = sorted(scores.items(), key=lambda item: (-item[1], int(item[0])))
        return ranked[:top_k] if top_k else ranked


# Cache so repeated calls (e.g. 225 queries) do not rebuild the statistics.
_RANKER_CACHE = {}


def rank_bm25(query, index, num_docs=None, k1=DEFAULT_K1, b=DEFAULT_B,
              use_stemming=True, top_k=None):
    """
    Convenience function used by the evaluation runner and the interface.

    Returns [(doc_id, score), ...] sorted best to worst.
    """
    key = (id(index), num_docs, k1, b)
    if key not in _RANKER_CACHE:
        _RANKER_CACHE[key] = BM25Ranker(index, num_docs, k1, b)
    return _RANKER_CACHE[key].search(query, use_stemming=use_stemming, top_k=top_k)


if __name__ == "__main__":
    # Run from the project root with:  python -m src.ranking
    from .indexer import load_documents, load_index

    documents = load_documents("Data/cran.all.1400")
    index = load_index("Data/inverted_index.json")

    query = "boundary layer flow over a flat plate"
    print("Query:", query)
    for rank, (doc_id, score) in enumerate(
            rank_bm25(query, index, num_docs=len(documents), top_k=10), start=1):
        print(f"{rank:>2}. [{doc_id}] {score:.4f}  {documents[doc_id]['title'].strip()}")
