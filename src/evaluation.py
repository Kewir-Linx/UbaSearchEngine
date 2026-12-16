"""
Evaluation metrics for UBaSearch (Stage 6): P@10, MAP and nDCG@10.

Conventions (documented so the report can cite them):

* Document IDs. The index/rankers use string IDs ("12"); the qrels use ints.
  Everything here is normalised to int.
* Binary relevance (P@10, MAP). A document is relevant if it appears in the
  qrels for the query. Cranfield only lists relevant documents (the codes are
  degrees of relevance, "5 = no interest" is never listed), so this is the
  standard Cranfield treatment.
* Graded relevance (nDCG@10). Cleverdon's codes are 1 (best) .. 4 (least),
  so they are inverted into gains. The code -1 is also used in this qrels
  file (exactly once per query, always on the most obvious answer, e.g.
  query 1 -> doc 486 "similarity laws for aerothermoelastic testing"), so it
  is treated as the top grade, equal to code 1:

        code -1 -> gain 4     code 1 -> gain 4
        code  2 -> gain 3     code 3 -> gain 2     code 4 -> gain 1

  Pass a different `gain_map` to change this (e.g. {-1: 5, 1: 4, ...}).
* DCG@k = sum_{i=1..k} gain_i / log2(i + 1); nDCG@k = DCG@k / IDCG@k where the
  ideal ranking sorts ALL judged documents of the query by gain.
* AP = (1 / R) * sum over relevant retrieved docs of P@rank, with R the total
  number of relevant documents for the query (so relevant documents that are
  never retrieved count as zero). MAP is the mean of AP over the queries.
* A query with no relevant documents is skipped by the runner (none exist in
  the supplied Cranfield data; all 225 queries are judged).
"""

import math
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

DEFAULT_GAIN_MAP = {-1: 4, 1: 4, 2: 3, 3: 2, 4: 1}

Ranking = Sequence[Tuple[object, float]]   # [(doc_id, score), ...] best first


def to_doc_ids(ranking: Ranking) -> List[int]:
    """Strip scores and normalise IDs to int."""
    return [int(doc_id) for doc_id, _ in ranking]


def relevant_set(judgments: Dict[int, int]) -> set:
    return set(judgments)


def precision_at_k(ranked_ids: Sequence[int], relevant: Iterable[int], k: int = 10) -> float:
    """Fraction of the top k results that are relevant (divides by k even if
    fewer than k documents were returned)."""
    if k <= 0:
        raise ValueError("k must be positive")
    relevant = set(relevant)
    hits = sum(1 for d in ranked_ids[:k] if d in relevant)
    return hits / k


def average_precision(ranked_ids: Sequence[int], relevant: Iterable[int]) -> float:
    relevant = set(relevant)
    if not relevant:
        return 0.0
    hits = 0
    total = 0.0
    for rank, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            hits += 1
            total += hits / rank
    return total / len(relevant)


def dcg_at_k(gains: Sequence[float], k: int = 10) -> float:
    return sum(g / math.log2(i + 1) for i, g in enumerate(gains[:k], start=1))


def ndcg_at_k(ranked_ids: Sequence[int], judgments: Dict[int, int], k: int = 10,
              gain_map: Dict[int, float] = None) -> float:
    gain_map = DEFAULT_GAIN_MAP if gain_map is None else gain_map
    all_gains = {d: gain_map[code] for d, code in judgments.items()}
    ideal = sorted(all_gains.values(), reverse=True)
    idcg = dcg_at_k(ideal, k)
    if idcg == 0:
        return 0.0
    actual = [all_gains.get(d, 0) for d in ranked_ids[:k]]
    return dcg_at_k(actual, k) / idcg


def evaluate_query(ranking: Ranking, judgments: Dict[int, int], k: int = 10,
                   gain_map: Dict[int, float] = None) -> Dict[str, float]:
    ids = to_doc_ids(ranking)
    rel = relevant_set(judgments)
    return {
        "P@{}".format(k): precision_at_k(ids, rel, k),
        "AP": average_precision(ids, rel),
        "nDCG@{}".format(k): ndcg_at_k(ids, judgments, k, gain_map),
    }


def evaluate_system(search: Callable[[str], Ranking], queries: Dict[int, str],
                    qrels: Dict[int, Dict[int, int]], k: int = 10,
                    gain_map: Dict[int, float] = None) -> Dict[int, Dict[str, float]]:
    """Run `search(query_text)` for every judged query and score it.

    `search` must return the FULL ranking (not truncated to k), otherwise AP
    would be under-estimated. Returns {query_id: {metric: value}}.
    """
    per_query = {}
    for query_id, text in queries.items():
        judgments = qrels.get(query_id)
        if not judgments:
            continue
        per_query[query_id] = evaluate_query(search(text), judgments, k, gain_map)
    return per_query


def summarise(per_query: Dict[int, Dict[str, float]]) -> Dict[str, float]:
    """Mean of each metric over queries (MAP is the mean of AP)."""
    if not per_query:
        return {}
    metrics = next(iter(per_query.values())).keys()
    n = len(per_query)
    summary = {m: sum(q[m] for q in per_query.values()) / n for m in metrics}
    summary["MAP"] = summary["AP"]
    return summary
