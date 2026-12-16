"""Flask web interface for the UBaSearch mini search engine (Cranfield).

Folder layout:
    web.py
    static/index.html  static/styles.css  static/app.js

Run from the project root:
    python web.py
then open http://127.0.0.1:5000

The page calls GET /api/search?q=...&model=bm25|tfidf|boolean&stem=1|0&k=10.
"""
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.boolean import BooleanQueryError, BooleanSearcher  # noqa: E402
from src.indexer import load_documents, load_index  # noqa: E402
from src.ranking import BM25Ranker  # noqa: E402
from src.textproc import STOP_WORDS, stemmer, tokenize  # noqa: E402
from src.tfidf import TFIDFRanker  # noqa: E402

app = Flask(__name__, static_folder=str(BASE_DIR / "static"),
            static_url_path="")

MAX_K = 50
DATA_DIR = BASE_DIR / "Data"
BOOLEAN_OPERATORS = {"and", "or", "not"}

# --- Load the collection and build the retrieval systems once at start-up ---
DOCS = load_documents(DATA_DIR / "cran.all.1400")
INDEX = load_index(DATA_DIR / "inverted_index.json")


def build_unstemmed_index(documents):
    """Same as indexer.build_inverted_index but without stemming."""
    index = defaultdict(dict)
    for doc_id, document in documents.items():
        tokens = tokenize(document["title"] + " " + document["text"])
        for position, token in enumerate(tokens):
            if token in STOP_WORDS:
                continue
            entry = index[token].setdefault(
                doc_id, {"positions": [], "frequency": 0})
            entry["positions"].append(position)
            entry["frequency"] += 1
    return dict(index)


UNSTEMMED_INDEX = build_unstemmed_index(DOCS)

BM25 = {
    True: BM25Ranker(INDEX, num_docs=len(DOCS)),
    False: BM25Ranker(UNSTEMMED_INDEX, num_docs=len(DOCS)),
}
TFIDF = {
    True: TFIDFRanker(INDEX, num_docs=len(DOCS)),
    False: TFIDFRanker(UNSTEMMED_INDEX, num_docs=len(DOCS)),
}
BOOLEAN = {
    True: BooleanSearcher(INDEX, all_doc_ids=DOCS.keys(), use_stemming=True),
    False: BooleanSearcher(UNSTEMMED_INDEX, all_doc_ids=DOCS.keys(),
                           use_stemming=False),
}


def run_search(query: str, model: str, stem: bool, k: int):
    """Return (ranked, total) where ranked = [(doc_id, score), ...] best first.

    Raises BooleanQueryError for a malformed Boolean query.
    """
    if model == "boolean":
        hits = BOOLEAN[stem].search_set(query)
        ordered = sorted(hits, key=lambda d: (0, int(d)) if d.isdigit()
                         else (1, d))
        return [(doc_id, 1.0) for doc_id in ordered[:k]], len(ordered)

    ranker = TFIDF[stem] if model == "tfidf" else BM25[stem]
    scored = ranker.search(query, use_stemming=stem)
    scored = [(doc_id, score) for doc_id, score in scored if score > 0]
    return scored[:k], len(scored)


def query_terms(query: str, stem: bool):
    """Processed query terms shown in the 'Query analysis' panel.

    Stop words and Boolean operators are marked as dropped, so the page can
    show them struck through.
    """
    terms = []
    for token in tokenize(query):
        if token in BOOLEAN_OPERATORS:
            terms.append({"term": token, "dropped": True})
        elif token in STOP_WORDS:
            terms.append({"term": token, "dropped": True})
        else:
            term = stemmer.stem(token) if stem else token
            terms.append({"term": term, "dropped": False})
    return terms


def make_snippet(text: str, terms, width: int = 230) -> str:
    """Pick the sentence of the abstract that contains the most query terms."""
    sentences = re.split(r"(?<=\.)\s+", text) or [text]
    lowered = [t.lower() for t in terms if t]
    best = max(sentences, key=lambda s: sum(t in s.lower() for t in lowered))
    return best if len(best) <= width else best[: width - 1].rsplit(" ", 1)[0] + "…"


@app.get("/")
def home():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/search")
def api_search():
    query = (request.args.get("q") or "").strip()[:300]
    model = request.args.get("model", "bm25")
    stem = request.args.get("stem", "1") != "0"
    try:
        k = max(1, min(MAX_K, int(request.args.get("k", 10))))
    except ValueError:
        k = 10
    if not query or model not in {"bm25", "tfidf", "boolean"}:
        return jsonify(error="bad request"), 400

    t0 = time.perf_counter()
    try:
        ranked, total = run_search(query, model, stem, k)
    except BooleanQueryError as error:
        return jsonify(error=str(error)), 400
    terms = query_terms(query, stem)
    live = [t["term"] for t in terms if not t["dropped"]]

    results = []
    for doc_id, score in ranked:
        document = DOCS.get(str(doc_id), {})
        abstract = document.get("text", "").strip()
        title = document.get("title", "").strip() or "Untitled"
        results.append({
            "id": int(doc_id) if str(doc_id).isdigit() else doc_id,
            "title": title,
            "authors": document.get("author", ""),
            "source": document.get("bibliography", ""),
            "snippet": make_snippet(abstract or title, live),
            "abstract": abstract,
            "score": float(score),
        })

    return jsonify(
        query=query,
        took_ms=(time.perf_counter() - t0) * 1000,
        total=total,
        terms=terms,
        highlight=live,
        results=results,
    )


if __name__ == "__main__":
    app.run(debug=True)
