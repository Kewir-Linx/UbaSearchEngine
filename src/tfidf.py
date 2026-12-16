"""
TF-IDF + cosine-similarity ranking (baseline for the evaluation stage).

NOTE: the TF-IDF stage was not part of the zip that was shared, so this is a
compact implementation written against the same inverted-index format as
indexer.py / ranking.py:

    index[term][doc_id] = {"positions": [...], "frequency": int}

Weighting (SMART "ltc" style):
    w(t, D) = (1 + log10 f(t,D)) * log10(N / df(t))
    documents and queries are L2-normalised, score = cosine similarity.

Output format is identical to BM25: [(doc_id, score), ...] best -> worst.
If the team already has its own TF-IDF module, plug it into
run_experiments.py by replacing `TFIDFRanker` with it.
"""

import math
from collections import Counter, defaultdict

try:
    from .textproc import preprocess
except ImportError:
    from textproc import preprocess


class TFIDFRanker:
    def __init__(self, index, num_docs=None):
        self.index = index
        doc_ids = {d for postings in index.values() for d in postings}
        self.N = num_docs if num_docs is not None else len(doc_ids)

        self.idf = {}
        sq_norm = defaultdict(float)
        for term, postings in index.items():
            idf = math.log10(self.N / len(postings))
            self.idf[term] = idf
            for doc_id, entry in postings.items():
                w = (1 + math.log10(entry["frequency"])) * idf
                sq_norm[doc_id] += w * w
        self.doc_norm = {d: math.sqrt(v) for d, v in sq_norm.items()}

    def search(self, query, use_stemming=True, top_k=None):
        if not query or not query.strip() or self.N == 0:
            return []
        q_tf = Counter(t for t in preprocess(query, use_stemming=use_stemming)
                       if t in self.index)
        if not q_tf:
            return []

        q_weights = {t: (1 + math.log10(f)) * self.idf[t] for t, f in q_tf.items()}
        q_norm = math.sqrt(sum(w * w for w in q_weights.values()))
        if q_norm == 0:
            return []

        scores = defaultdict(float)
        for term, qw in q_weights.items():
            for doc_id, entry in self.index[term].items():
                dw = (1 + math.log10(entry["frequency"])) * self.idf[term]
                scores[doc_id] += qw * dw

        ranked = []
        for doc_id, dot in scores.items():
            denom = self.doc_norm.get(doc_id, 0.0) * q_norm
            if denom > 0:
                ranked.append((doc_id, dot / denom))
        ranked.sort(key=lambda item: (-item[1], int(item[0])))
        return ranked[:top_k] if top_k else ranked
