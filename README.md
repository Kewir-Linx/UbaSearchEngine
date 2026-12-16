# UbaSearchEngine

## Setup and how to run

All needed packages are already installed in the project `.venv` folder: Flask, NLTK, matplotlib, numpy, Pillow and pytest. The NLTK English stop-word list is also downloaded.

Open a terminal in the project folder `C:\Projects\UbaSearchEngine` and use `.venv\Scripts\python.exe` (or `./.venv/Scripts/python.exe` in Git Bash). The plain `python` command is not the project environment.

* Web search page:
  ```
  .venv\Scripts\python.exe web.py
  ```
  Then open http://127.0.0.1:5000 in a browser. Press `Ctrl+C` in the terminal to stop the server.
* Evaluation on all 225 queries (writes `results/`):
  ```
  .venv\Scripts\python.exe -m src.run_experiments
  ```
* Tests:
  ```
  .venv\Scripts\python.exe -m pytest -q
  ```
* Command-line examples: `-m src.ranking`, `-m src.feedback`, `-m src.boolean` (use the same Python path).

Note: `requirements.txt` pins older versions for Python 3.11, for example `numpy==2.2.6`. Do not run `pip install -r requirements.txt` with the Python 3.14 `.venv`; pip cannot resolve it. `requirements.txt` also lists packages that the project does not use.

STAGE 2: INDEXING

1. Objective

The objective of this stage was to build an inverted index for the Cranfield document collection to support efficient information retrieval.

2. Implementation

Python was used to implement the indexing process. The Stage 1 text preprocessing functions were reused to tokenize text, remove stopwords and apply stemming.

The implementation involved:

* Loading the 1,400 Cranfield documents.
* Building an inverted index of unique terms.
* Recording document IDs and term positions.
* Calculating term frequency.
* Saving the index in JSON format.
* Reloading the saved index for verification.

3. Results

* Total documents processed: 1,400
* Vocabulary size: 4,709 unique terms.
* Index format: JSON
* Index saving and reloading: Successful.

4. Tools Used

* Python
* NLTK
* JSON
* Cranfield dataset

5. Conclusion

The indexing stage was successfully implemented. The system generated an inverted index containing 4,709 unique terms from 1,400 documents. The saved index was successfully reloaded and verified.

---

# STAGE 6: EVALUATION AND EXPERIMENTS

## 1. Objective

Measure retrieval quality on all 225 Cranfield queries with P@10, MAP and nDCG@10, and compare every retrieval model (Boolean, TF-IDF, BM25) in one table.

## 2. Implementation

* `src/evaluation.py` - P@10, Average Precision / MAP, nDCG@10 and helpers that score a system over every judged query.
* `src/run_experiments.py` - loads the collection with the Stage 1 parser, runs every system on all 225 queries and writes `results/`.
* `src/boolean.py` - Boolean (AND / OR / NOT, brackets) and exact phrase search over the positional index. Phrase matching reproduces the position gaps left by stop-word removal.
* `src/tfidf.py` - TF-IDF + cosine ranker.
* `test/test_evaluation.py`, `test/test_boolean.py` - hand-calculated metric checks, Boolean/phrase checks, and a brute-force cross-check of phrase search on the real collection.
* `src/feedback.py` - Rocchio pseudo-relevance feedback on top of BM25 (M6 improvement, see section 7).
* `test/test_feedback.py` - checks for weighted BM25 search and Rocchio query expansion.
* `web.py` and `static/` - Flask web page for searching the collection in a browser (see section 9).

The Boolean/phrase module (`src/boolean.py`) and the TF-IDF ranker (`src/tfidf.py`) use the same index format and the same `[(doc_id, score), ...]` output format as BM25, so every system is evaluated the same way.

Run with `.venv\Scripts\python.exe -m src.run_experiments` from the project root (about 15 seconds). Run all tests with `.venv\Scripts\python.exe -m pytest -q`.

## 3. Evaluation conventions

* Relevance for P@10 and MAP is binary: every document listed in the qrels for a query is relevant.
* nDCG@10 uses graded gains: codes -1 and 1 = 4, 2 = 3, 3 = 2, 4 = 1. The qrels file contains one `-1` per query on the most obvious answer (e.g. query 1 -> document 486), so it is treated as the top grade.
* AP divides by the total number of relevant documents of the query; every system is evaluated on its full result list.
* Qrels query numbers 1..225 are mapped to the query records by order (Stage 1 `map_qrels_to_queries`); checked by comparing top-graded document titles with the query text.
* Boolean queries are built automatically from the natural-language query: AND of all terms, OR of all terms, and OR of every adjacent word pair as an exact phrase. Boolean retrieval is unranked, so results are listed in document-number order; their P@10/MAP/nDCG depend on that arbitrary order. Order-independent set precision, recall and F1 are reported separately.

## 4. Results (225 queries)

| System | Type | P@10 | MAP | nDCG@10 |
|---|---|---|---|---|
| TF-IDF + cosine | ranked | 0.2902 | 0.3874 | 0.4867 |
| BM25 (k1=1.5, b=0.75) | ranked | 0.3169 | 0.4390 | 0.5364 |
| BM25 + Rocchio PRF | ranked | **0.3333** | **0.4524** | **0.5443** |
| Boolean AND | unranked | 0.0098 | 0.0134 | 0.0188 |
| Boolean OR | unranked | 0.0102 | 0.0167 | 0.0073 |
| Boolean phrase pairs | unranked | 0.0982 | 0.1061 | 0.1152 |
| TF-IDF, no stemming | ranked | 0.2724 | 0.3636 | 0.4624 |
| BM25, no stemming | ranked | 0.3093 | 0.4160 | 0.5239 |

Boolean set quality (order independent):

| System | Avg. docs returned | Set precision | Set recall | Set F1 | Queries with no result |
|---|---|---|---|---|---|
| Boolean AND | 0.1 | 0.0538 | 0.0141 | 0.0199 | 210 |
| Boolean OR | 898.3 | 0.0098 | 0.9619 | 0.0192 | 0 |
| Boolean phrase pairs | 108.8 | 0.1483 | 0.5696 | 0.1615 | 3 |

## 5. Discussion

* BM25 is the best system on all three metrics and beats TF-IDF on 155 of 225 queries by AP (paired randomisation test, p < 0.001 for P@10, MAP and nDCG@10). Length normalisation (b) and term-frequency saturation (k1) are the likely reasons.
* Boolean retrieval is far behind. Cranfield queries are long natural-language sentences: AND needs every term and returns nothing for 210 of 225 queries, while OR returns about 898 of 1,400 documents on average (recall 0.96, precision 0.01). Phrase pairs are the best Boolean variant because adjacent word pairs are selective but not all-or-nothing.
* Stemming helps: removing it lowers MAP by 0.024 for both TF-IDF and BM25 (p < 0.01 for MAP in both).
* BM25 parameter sweep (`results/bm25_parameter_sweep.csv`): the best grid point (k1 = 2.0, b = 0.9) improves MAP by only 0.003 over the defaults. Because it was chosen on the same queries it is a sensitivity analysis, not a tuned result.
* Rocchio pseudo-relevance feedback (M6 improvement) gives the best results: MAP 0.4524 (+0.0134 over BM25), P@10 0.3333 (+0.0164) and nDCG@10 0.5443 (+0.0079). The paired randomisation test against BM25 gives p = 0.0007 for P@10 and p = 0.0100 for MAP; nDCG@10 is not significant (p = 0.1689).
* Rocchio parameter sweep (`results/rocchio_parameter_sweep.csv`): smaller feedback sets work better. The best grid point is feedback_docs = 5, beta = 1.0 (MAP 0.4586). Because it was chosen on the same queries it is a sensitivity analysis, not a tuned result.

## 6. Output files (`results/`)

`comparison_table.md/.csv`, `comparison_chart.png`, `per_query_metrics.csv`, `boolean_set_metrics.csv`, `significance.csv`, `bm25_parameter_sweep.csv`, `rocchio_parameter_sweep.csv`.

## 7. M6 improvement: Rocchio pseudo-relevance feedback

* `src/feedback.py` adds `RocchioFeedbackRanker` on top of the BM25 ranker.
* Step 1: a first-pass BM25 ranking gets the top 10 documents (pseudo-relevant set).
* Step 2: term vectors use TF-IDF weights `(1 + ln f) * idf`, L2-normalised. The query vector `q0` is moved toward the centroid of the top-10 document vectors: `q_new = alpha * q0 + beta * centroid` (defaults alpha = 1.0, beta = 0.75, no negative feedback).
* Step 3: the 20 terms with the largest `q_new` weight are kept, and BM25 scores documents with these term weights through `BM25Ranker.search_weighted`.
* Evaluation: the new system is added to `run_experiments.py` (comparison table, per-query metrics, significance test against BM25, and a sweep over feedback docs x beta).
* Decision: dense retrieval with sentence-transformers was not used. The project environment has very little free disk space (about 0.9 GB) and the model plus PyTorch need more than that.

## 8. Fixes made during this stage

* `src/indexer.py` printed `index_size` outside the `if __name__ == "__main__"` block, which raised a `NameError` whenever the module was imported (it broke `test_indexer.py`). The print statements were moved inside the block.
* `requirements.txt` was missing `matplotlib` (needed for the chart); it was added.

## 9. Web interface

* `web.py` connects the existing page in `static/` (`index.html`, `styles.css`, `app.js`) to the search engine in `src/`.
* Run `.venv\Scripts\python.exe web.py` from the project root, then open http://127.0.0.1:5000.
* At start-up the app loads `Data/cran.all.1400` and `Data/inverted_index.json` once. It also builds an unstemmed index for the stemming toggle.
* `GET /api/search?q=...&model=bm25|tfidf|boolean&stem=1|0&k=10` returns the top results with title, authors, source, score and an abstract snippet.
* The page shows the top 10 results by default. The model switch selects BM25 (`BM25Ranker`), TF-IDF (`TFIDFRanker`) or Boolean (`BooleanSearcher`). A bad Boolean query returns HTTP 400 with an error message.
