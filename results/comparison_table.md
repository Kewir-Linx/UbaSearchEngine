Mean over 225 Cranfield queries (best value in bold).

| System | Type | P@10 | MAP | nDCG@10 |
|---|---|---|---|---|
| TF-IDF + cosine | ranked | 0.2902 | 0.3874 | 0.4867 |
| BM25 (k1=1.5, b=0.75) | ranked | 0.3169 | 0.4390 | 0.5364 |
| Boolean AND | unranked | 0.0098 | 0.0134 | 0.0188 |
| Boolean OR | unranked | 0.0102 | 0.0167 | 0.0073 |
| Boolean phrase pairs | unranked | 0.0982 | 0.1061 | 0.1152 |
| TF-IDF, no stemming | ranked | 0.2724 | 0.3636 | 0.4624 |
| BM25, no stemming | ranked | 0.3093 | 0.4160 | 0.5239 |
| BM25 + Rocchio PRF | ranked | **0.3333** | **0.4524** | **0.5443** |

Unranked Boolean sets are listed in document-number order, so their P@10 / MAP / nDCG@10 depend on that arbitrary order; see `boolean_set_metrics.csv` for order-independent set precision/recall.
