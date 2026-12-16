"""Rocchio pseudo-relevance feedback for BM25 (M6 improvement).

The idea: a first-pass BM25 ranking is assumed to be mostly relevant at the
top. The top ``feedback_docs`` documents become the pseudo-relevant set. The
query vector is moved toward the centroid of those documents (Rocchio):

    q_new = alpha * q0 + beta * centroid(D_r) - gamma * centroid(D_nr)

Term vectors use TF-IDF weights, ``(1 + ln f) * idf``, and every vector is
L2-normalised so alpha and beta are comparable. ``q0`` holds the preprocessed
query terms, ``D_r`` the top feedback documents, and ``D_nr`` (optional,
``gamma > 0``) the bottom feedback documents. The ``expansion_terms`` terms
with the largest ``q_new`` weight are kept and passed to BM25 with those
weights (``BM25Ranker.search_weighted``), which produces the final ranking.

Defaults: feedback_docs = 10, expansion_terms = 20, alpha = 1.0,
beta = 0.75, gamma = 0.0 (positive feedback only).

Output format is the same as BM25: [(doc_id, score), ...] best -> worst.
"""

import math
from collections import Counter, defaultdict

try:  # when imported as part of the package
    from .ranking import BM25Ranker
    from .textproc import preprocess
except ImportError:  # when src/ is on sys.path
    from ranking import BM25Ranker
    from textproc import preprocess

DEFAULT_FEEDBACK_DOCS = 10
DEFAULT_EXPANSION_TERMS = 20
DEFAULT_ALPHA = 1.0
DEFAULT_BETA = 0.75
DEFAULT_GAMMA = 0.0


class RocchioFeedbackRanker:
    """BM25 ranker that expands the query with pseudo-relevant documents."""

    def __init__(self, ranker, feedback_docs=DEFAULT_FEEDBACK_DOCS,
                 expansion_terms=DEFAULT_EXPANSION_TERMS,
                 alpha=DEFAULT_ALPHA, beta=DEFAULT_BETA,
                 gamma=DEFAULT_GAMMA):
        self.ranker = ranker
        self.feedback_docs = feedback_docs
        self.expansion_terms = expansion_terms
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        # TF-IDF document vectors, L2-normalised, built once per ranker.
        self._doc_weights = defaultdict(dict)
        for term, postings in ranker.index.items():
            idf = ranker.idf(term)
            if idf <= 0:
                continue
            for doc_id, entry in postings.items():
                self._doc_weights[doc_id][term] = (
                    (1 + math.log(entry["frequency"])) * idf
                )
        self._doc_norm = {
            doc_id: math.sqrt(sum(w * w for w in weights.values()))
            for doc_id, weights in self._doc_weights.items()
        }

    def _query_vector(self, query, use_stemming):
        counts = Counter(preprocess(query, use_stemming=use_stemming))
        weights = {
            term: (1 + math.log(tf)) * self.ranker.idf(term)
            for term, tf in counts.items()
            if self.ranker.idf(term) > 0
        }
        norm = math.sqrt(sum(w * w for w in weights.values()))
        if norm == 0:
            return {}
        return {term: w / norm for term, w in weights.items()}

    def _centroid(self, doc_ids):
        """Mean of the normalised TF-IDF vectors of ``doc_ids``."""
        centroid = defaultdict(float)
        used = 0
        for doc_id in doc_ids:
            norm = self._doc_norm.get(doc_id, 0.0)
            if norm == 0:
                continue
            used += 1
            for term, weight in self._doc_weights[doc_id].items():
                centroid[term] += weight / norm
        if used:
            for term in centroid:
                centroid[term] /= used
        return centroid

    def expand_query(self, query, use_stemming=True):
        """Return the Rocchio-expanded weighted query {term: weight}."""
        first_pass = self.ranker.search(query, use_stemming=use_stemming)
        if not first_pass:
            return {}

        top_docs = [doc_id for doc_id, _ in
                    first_pass[: self.feedback_docs]]
        centroid = self._centroid(top_docs)

        new_query = defaultdict(float)
        for term, weight in self._query_vector(query, use_stemming).items():
            new_query[term] += self.alpha * weight
        for term, weight in centroid.items():
            new_query[term] += self.beta * weight

        if self.gamma > 0:
            bottom_docs = [doc_id for doc_id, _ in
                           first_pass[-self.feedback_docs:]]
            for term, weight in self._centroid(bottom_docs).items():
                new_query[term] -= self.gamma * weight

        selected = sorted(
            ((term, weight) for term, weight in new_query.items()
             if weight > 0),
            key=lambda item: (-item[1], item[0]),
        )[: self.expansion_terms]
        return dict(selected)

    def search(self, query, use_stemming=True, top_k=None):
        """Rank documents for a query with Rocchio pseudo-relevance feedback."""
        if not query or not query.strip():
            return []
        expanded = self.expand_query(query, use_stemming=use_stemming)
        if not expanded:
            return []
        return self.ranker.search_weighted(expanded, top_k=top_k)


if __name__ == "__main__":
    # Run from the project root with:  python -m src.feedback
    from .indexer import load_documents, load_index

    documents = load_documents("Data/cran.all.1400")
    index = load_index("Data/inverted_index.json")
    ranker = BM25Ranker(index, num_docs=len(documents))
    feedback = RocchioFeedbackRanker(ranker)

    query = "boundary layer flow over a flat plate"
    expanded = feedback.expand_query(query)
    print("Expanded query (term: weight):")
    for term, weight in sorted(expanded.items(), key=lambda x: -x[1]):
        print("  {:<16} {:.4f}".format(term, weight))
    print("\nTop 10 with BM25 + Rocchio PRF:")
    for rank, (doc_id, score) in enumerate(
            feedback.search(query, top_k=10), start=1):
        print(f"{rank:>2}. [{doc_id}] {score:.4f}  "
              f"{documents[doc_id]['title'].strip()}")
