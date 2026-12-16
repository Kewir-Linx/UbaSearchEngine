"""
Stage 6 - run all 225 Cranfield queries through every retrieval system, score
them with P@10 / MAP / nDCG@10 and write the comparison tables.

Run from the project root:

    python -m src.run_experiments

Systems compared
    TF-IDF + cosine            (ranked)                       Stage 5
    BM25 k1=1.5, b=0.75        (ranked)                       Stage 6 (BM25)
    Boolean AND                (unranked set)                 Stage 4
    Boolean OR                 (unranked set)                 Stage 4
    Boolean phrase pairs       (unranked set)                 Stage 4
    TF-IDF / BM25 no stemming  (ablation, index rebuilt without stemming)
    BM25 + Rocchio PRF         (M6 improvement: pseudo-relevance feedback,
                                top-10 feedback docs, 20 expansion terms,
                                alpha=1.0, beta=0.75)

Outputs (folder `results/`)
    comparison_table.md / .csv   mean P@10, MAP, nDCG@10 per system
    per_query_metrics.csv        one row per (system, query)
    boolean_set_metrics.csv      set precision / recall / F1 / empty queries
    significance.csv             paired randomisation tests
    bm25_parameter_sweep.csv     k1 x b grid
    rocchio_parameter_sweep.csv  feedback docs x beta grid
    comparison_chart.png         bar chart of the comparison table
"""

import csv
import random
from collections import defaultdict
from pathlib import Path

from .cranfield import (load_queries, load_qrels, map_qrels_to_queries,
                        validate_dataset)
from .cranfield import load_documents as load_cranfield_documents
from .indexer import load_documents, load_index, build_inverted_index
from .textproc import tokenize, STOP_WORDS
from .ranking import BM25Ranker
from .tfidf import TFIDFRanker
from .feedback import RocchioFeedbackRanker
from .boolean import (BooleanSearcher, and_query, or_query,
                      phrase_pair_query)
from .evaluation import evaluate_system, summarise, to_doc_ids

DATA = Path("Data")
RESULTS = Path("results")
K = 10
METRICS = ["P@10", "MAP", "nDCG@10"]
METRIC_KEY = {"P@10": "P@10", "MAP": "AP", "nDCG@10": "nDCG@10"}

K1_GRID = [0.6, 0.9, 1.2, 1.5, 1.8, 2.0]
B_GRID = [0.25, 0.5, 0.75, 0.9, 1.0]

UNRANKED = ["Boolean AND", "Boolean OR", "Boolean phrase pairs"]


def load_collection():
    documents = load_cranfield_documents(DATA / "cran.all.1400")
    queries = load_queries(DATA / "cran.qry")
    qrels = map_qrels_to_queries(queries, load_qrels(DATA / "cranqrel"))
    report = validate_dataset(documents, queries, qrels)
    return queries, qrels, report


def build_unstemmed_index(documents):
    """Same as indexer.build_inverted_index but WITHOUT stemming (ablation)."""
    index = defaultdict(dict)
    for doc_id, doc in documents.items():
        tokens = tokenize(doc["title"] + " " + doc["text"])
        for position, token in enumerate(tokens):
            if token in STOP_WORDS:
                continue
            entry = index[token].setdefault(doc_id, {"positions": [], "frequency": 0})
            entry["positions"].append(position)
            entry["frequency"] += 1
    return dict(index)


def paired_randomisation_test(a, b, trials=10000, seed=13):
    """Two-sided paired sign-flip test on per-query differences (a - b)."""
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs))
    rng = random.Random(seed)
    extreme = sum(
        abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) >= observed - 1e-12
        for _ in range(trials))
    return (extreme + 1) / (trials + 1)


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def set_metrics(search, queries, qrels):
    """Precision / recall / F1 of the returned SET, averaged over queries
    (order-independent, so fair for unranked Boolean retrieval)."""
    p_sum = r_sum = f_sum = size_sum = 0.0
    empty = 0
    for qid, text in queries.items():
        relevant = set(qrels[qid])
        got = set(to_doc_ids(search(text)))
        hits = len(got & relevant)
        p = hits / len(got) if got else 0.0
        r = hits / len(relevant)
        f = 2 * p * r / (p + r) if p + r else 0.0
        p_sum += p; r_sum += r; f_sum += f; size_sum += len(got)
        empty += not got
    n = len(queries)
    return {"avg_docs_returned": size_sum / n, "set_precision": p_sum / n,
            "set_recall": r_sum / n, "set_F1": f_sum / n, "empty_queries": empty}


def make_chart(summaries, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(summaries)
    width = 0.8 / len(METRICS)
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, metric in enumerate(METRICS):
        xs = [j + i * width for j in range(len(names))]
        vals = [summaries[n][metric] for n in names]
        bars = ax.bar(xs, vals, width, label=metric)
        for x, v in zip(xs, vals):
            ax.text(x, v + 0.005, "{:.3f}".format(v), ha="center", fontsize=7)
    ax.set_xticks([j + width for j in range(len(names))])
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Mean score over 225 queries")
    ax.set_title("Cranfield retrieval comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    RESULTS.mkdir(exist_ok=True)
    queries, qrels, report = load_collection()
    print("Dataset: {document_count} docs, {query_count} queries, "
          "{qrel_count} judgments".format(**report))
    if report["issues"]:
        print("Data issues (kept as is):", "; ".join(report["issues"]))

    documents = load_documents(DATA / "cran.all.1400")      # string ids (indexer)
    index = load_index(DATA / "inverted_index.json")
    n_docs = len(documents)

    # Sanity check: rebuilding the index here must give the saved one.
    rebuilt = build_inverted_index(documents)
    assert len(rebuilt) == len(index), "saved index differs from a fresh build"
    unstemmed = build_unstemmed_index(documents)
    print("Vocabulary: {} stemmed terms, {} unstemmed terms".format(
        len(index), len(unstemmed)))

    tfidf = TFIDFRanker(index, num_docs=n_docs)
    bm25 = BM25Ranker(index, num_docs=n_docs)
    rocchio = RocchioFeedbackRanker(bm25)
    tfidf_ns = TFIDFRanker(unstemmed, num_docs=n_docs)
    bm25_ns = BM25Ranker(unstemmed, num_docs=n_docs)
    boolean = BooleanSearcher(index, all_doc_ids=documents.keys())

    # name -> function(query text) -> full ranking / result set
    systems = {
        "TF-IDF + cosine": tfidf.search,
        "BM25 (k1=1.5, b=0.75)": bm25.search,
        "Boolean AND": lambda q: boolean.search(and_query(q)),
        "Boolean OR": lambda q: boolean.search(or_query(q)),
        "Boolean phrase pairs": lambda q: boolean.search(phrase_pair_query(q)),
        "TF-IDF, no stemming": lambda q: tfidf_ns.search(q, use_stemming=False),
        "BM25, no stemming": lambda q: bm25_ns.search(q, use_stemming=False),
    "BM25 + Rocchio PRF": rocchio.search,
    }

    per_query, summaries = {}, {}
    for name, search in systems.items():
        per_query[name] = evaluate_system(search, queries, qrels, k=K)
        summaries[name] = summarise(per_query[name])
        print("{:<24} ".format(name) +
              "  ".join("{}={:.4f}".format(m, summaries[name][m]) for m in METRICS))
    assert all(len(p) == 225 for p in per_query.values()), "expected 225 queries"

    # --- comparison table ---------------------------------------------------
    write_csv(RESULTS / "comparison_table.csv", ["System", "Type"] + METRICS,
              [[n, "unranked" if n in UNRANKED else "ranked"] +
               ["{:.4f}".format(s[m]) for m in METRICS]
               for n, s in summaries.items()])

    best = {m: max(s[m] for s in summaries.values()) for m in METRICS}
    lines = ["| System | Type | P@10 | MAP | nDCG@10 |", "|---|---|---|---|---|"]
    for name, s in summaries.items():
        cells = []
        for m in METRICS:
            text = "{:.4f}".format(s[m])
            cells.append("**{}**".format(text) if s[m] == best[m] else text)
        kind = "unranked" if name in UNRANKED else "ranked"
        lines.append("| {} | {} | {} |".format(name, kind, " | ".join(cells)))
    (RESULTS / "comparison_table.md").write_text(
        "Mean over 225 Cranfield queries (best value in bold).\n\n"
        + "\n".join(lines) + "\n\n"
        "Unranked Boolean sets are listed in document-number order, so their "
        "P@10 / MAP / nDCG@10 depend on that arbitrary order; see "
        "`boolean_set_metrics.csv` for order-independent set precision/recall.\n",
        encoding="utf-8")

    # --- per-query metrics --------------------------------------------------
    rows = [[name, qid, "{:.4f}".format(m["P@10"]), "{:.4f}".format(m["AP"]),
             "{:.4f}".format(m["nDCG@10"])]
            for name, per in per_query.items() for qid, m in per.items()]
    write_csv(RESULTS / "per_query_metrics.csv",
              ["system", "query_id", "P@10", "AP", "nDCG@10"], rows)

    # --- Boolean set metrics ------------------------------------------------
    rows = []
    for name in UNRANKED:
        s = set_metrics(systems[name], queries, qrels)
        rows.append([name, "{:.1f}".format(s["avg_docs_returned"]),
                     "{:.4f}".format(s["set_precision"]),
                     "{:.4f}".format(s["set_recall"]),
                     "{:.4f}".format(s["set_F1"]), s["empty_queries"]])
        print("{:<24} avg docs={:.1f} P={:.4f} R={:.4f} F1={:.4f} empty={}".format(
            name, *[s[k] for k in ("avg_docs_returned", "set_precision",
                                   "set_recall", "set_F1", "empty_queries")]))
    write_csv(RESULTS / "boolean_set_metrics.csv",
              ["system", "avg_docs_returned", "set_precision", "set_recall",
               "set_F1", "queries_with_no_result"], rows)

    # --- significance tests ---------------------------------------------------
    pairs = [("BM25 (k1=1.5, b=0.75)", "TF-IDF + cosine"),
             ("BM25 (k1=1.5, b=0.75)", "Boolean OR"),
             ("BM25 (k1=1.5, b=0.75)", "Boolean AND"),
             ("TF-IDF + cosine", "Boolean OR"),
             ("BM25, no stemming", "BM25 (k1=1.5, b=0.75)"),
             ("TF-IDF, no stemming", "TF-IDF + cosine"),
             ("BM25 + Rocchio PRF", "BM25 (k1=1.5, b=0.75)")]
    qids = sorted(per_query["TF-IDF + cosine"])
    rows = []
    for first, second in pairs:
        for metric in METRICS:
            key = METRIC_KEY[metric]
            a = [per_query[first][q][key] for q in qids]
            b = [per_query[second][q][key] for q in qids]
            wins = sum(x > y + 1e-12 for x, y in zip(a, b))
            losses = sum(y > x + 1e-12 for x, y in zip(a, b))
            rows.append([first, second, metric,
                         "{:+.4f}".format(sum(a) / len(a) - sum(b) / len(b)),
                         wins, losses, len(a) - wins - losses,
                         "{:.4f}".format(paired_randomisation_test(a, b))])
    write_csv(RESULTS / "significance.csv",
              ["system_A", "system_B", "metric", "mean_diff_A_minus_B",
               "A_wins", "B_wins", "ties", "p_value"], rows)

    # --- BM25 parameter sweep -------------------------------------------------
    sweep = []
    for k1 in K1_GRID:
        for b in B_GRID:
            ranker = BM25Ranker(index, num_docs=n_docs, k1=k1, b=b)
            s = summarise(evaluate_system(ranker.search, queries, qrels, k=K))
            sweep.append([k1, b] + ["{:.4f}".format(s[m]) for m in METRICS])
    write_csv(RESULTS / "bm25_parameter_sweep.csv", ["k1", "b"] + METRICS, sweep)
    top = max(sweep, key=lambda r: float(r[3]))
    print("Best BM25 grid point by MAP: k1={} b={} P@10={} MAP={} nDCG@10={}".format(*top))

    # --- Rocchio pseudo-relevance feedback parameter sweep ----------------
    feedback_docs_grid = [5, 10, 20]
    beta_grid = [0.25, 0.5, 0.75, 1.0]
    rocchio_sweep = []
    for feedback_docs in feedback_docs_grid:
        for beta in beta_grid:
            ranker = RocchioFeedbackRanker(
                bm25, feedback_docs=feedback_docs, beta=beta)
            s = summarise(evaluate_system(ranker.search, queries, qrels, k=K))
            rocchio_sweep.append([feedback_docs, beta] +
                                 ["{:.4f}".format(s[m]) for m in METRICS])
    write_csv(RESULTS / "rocchio_parameter_sweep.csv",
              ["feedback_docs", "beta"] + METRICS, rocchio_sweep)
    top_prf = max(rocchio_sweep, key=lambda r: float(r[3]))
    print("Best Rocchio grid point by MAP: feedback_docs={} beta={} "
          "P@10={} MAP={} nDCG@10={}".format(*top_prf))

    make_chart(summaries, RESULTS / "comparison_chart.png")
    print("Results written to", RESULTS.resolve())


if __name__ == "__main__":
    main()
