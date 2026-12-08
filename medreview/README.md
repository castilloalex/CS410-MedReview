# Data, search index, and retrieval

Cleans the UCI Drugs.com reviews, builds a searchable index, ranks reviews with BM25, TF-IDF, or RM3, and evaluates the three ranking methods. The other packages ([sentiment](sentiment/README.md), [aspects](aspects/README.md), [summary](summary/README.md)) build on the cleaned files and the index produced here.

Cleaning, indexing, and BM25 search need no third-party packages. The retrieval evaluation needs the packages in `requirements.txt`. Run commands from the repository root.

## Commands

| Command | What it does |
| --- | --- |
| `python -m medreview all` | Downloads the dataset if needed, cleans the reviews, and builds the index. Running it again replaces the cleaned files and the index. |
| `python -m medreview prepare` | Downloads if needed and cleans only. Use after changing cleaning rules. Does not update the index. |
| `python -m medreview build` | Builds the index from the existing cleaned files. Use after cleaning or changing tokenization. |
| `python -m medreview search "sleep groggy" --drug "Trazodone" --limit 5` | Prints the top BM25 results as JSON: review text, rating, and score. |
| `python -m medreview.validate` | Checks the generated files against each other and writes `reports/data_index_results.json`. |
| `python -m medreview.compare` | Prints the TF-IDF, BM25, and RM3 results for "sleep groggy" on Trazodone, one after another. |
| `python -m medreview.pool` | Pools the top 10 results of each method for 25 queries into `reports/relevance_judgments_pool.csv` for relevance judging. |
| `python -m medreview.evaluation` | Reports Precision@10 and nDCG@10 for each method from the judged `reports/relevance_judgments_pool.xlsx`. |
| `python -m unittest tests.test_pipeline -v` | Runs the cleaning, indexing, and search tests on temporary sample data. |

`search` options:

- `--drug`: filter by drug name, ignoring case. Omit it to search all drugs.
- `--limit`: maximum number of results (default 10).
- `--index`: index file to search (default `data/index/reviews.sqlite`).

The search score measures relevance to the query, not drug quality.

### Training-only index

The default index holds both splits. To build and search one without the test reviews:

```bash
python -m medreview build --splits train --index data/index/train.sqlite
python -m medreview search "sleep" --drug "Trazodone" --index data/index/train.sqlite
```

## Use from code

```python
from medreview.index import SearchIndex
from medreview.tfidf import search_tfidf
from medreview.rm3 import search_rm3

with SearchIndex("data/index/reviews.sqlite") as index:
    hits = index.search("sleep groggy", drug="Trazodone", limit=5)        # BM25
    hits = search_tfidf(index, "sleep groggy", drug="Trazodone", limit=5)
    hits = search_rm3(index, "sleep groggy", drug="Trazodone", limit=5)
    for hit in hits:
        print(hit["doc_id"], hit["score"], hit["review"])
```

Each hit is a dictionary with the review's fields plus `score`. JSONL `review_id` and search `doc_id` identify the same review.

For new retrieval methods, `SearchIndex` also exposes:

| Method | Returns |
| --- | --- |
| `term_statistics(term)` | Document frequency `df` and collection frequency `cf` of a term. |
| `postings(term)` | The reviews containing a term, with the term's count in each. |
| `document_terms(doc_id)` | A review's word counts. |
| `document(doc_id)` | A review's stored fields. |
| `metadata` | Corpus statistics: number of documents, average document length, and more. |

Use `medreview.text.tokenize()` on queries so they are tokenized the same way as the index.

## How it works

| File | Role |
| --- | --- |
| `text.py` | `clean_text` and `tokenize`, shared by cleaning, indexing, and every ranking method. |
| `prepare.py` | Downloads the dataset and writes the cleaned JSONL files. |
| `index.py` | `build_index` and `SearchIndex`, including BM25 search. |
| `tfidf.py` | `search_tfidf`. |
| `rm3.py` | `search_rm3`. |
| `validate.py` | Full-data consistency checks. |
| `compare.py`, `pool.py`, `evaluation.py` | Side-by-side comparison, judging pool, and evaluation metrics. |
| `__main__.py` | The `python -m medreview` command line. |

### Cleaning

- Remove HTML tags, decode HTML characters (`don&#039;t` becomes `don't`), and normalize whitespace.
- Preserve readable text, punctuation, negation, and dosage information.
- Replace missing or malformed conditions with `null`; standardize dates.
- Remove invalid numeric records, missing drug names, and reviews with no searchable tokens.
- Remove duplicate drug/review pairs. Keep test records and remove matching training text, even across drug names, to prevent exact-text leakage between the splits.
- Preserve original review IDs and train/test assignments. Near-duplicates are not detected.

The completed run retained **182,475 of 215,063 reviews**: 128,722 training and 53,753 test reviews. It removed 32,514 training reviews whose text appeared in the test set.

Each cleaned record holds the drug name, condition, review text, rating, date, split, helpfulness count, and source location.

### Index

The index is a SQLite database with four tables:

| Table | Contents |
| --- | --- |
| `documents` | One row per review: its fields and its length in tokens. |
| `terms` | Each distinct term with its document and collection frequency. |
| `postings` | For each term, the reviews containing it and the count in each. |
| `metadata` | Corpus statistics, the tokenizer version, and hashes of the input files. |

Tokens are lowercased runs of letters and digits, with inner apostrophes kept (`don't`). Stopwords and numbers are kept, and there is no stemming. Only the review text is indexed. The index is built in a temporary file and swapped into place when complete. `SearchIndex` opens it read-only and refuses an index built with a different tokenizer version. The full index contains 54,794 distinct terms.

### Ranking methods

- **BM25** (`SearchIndex.search`): `k1 = 1.2`, `b = 0.75`, with document frequencies and average length taken from the whole corpus even when a drug filter is applied.
- **TF-IDF** (`search_tfidf`): the sum over query terms of term frequency times smoothed inverse document frequency, `log((N + 1) / (df + 1)) + 1`. There is no length normalization.
- **RM3** (`search_rm3`): runs BM25, then expands the query from the top results and ranks again.
  1. Take the top 10 BM25 results as feedback documents.
  2. Weight each term in them by its relative frequency in the document, times the document's share of the total BM25 score.
  3. Keep the 10 highest-weighted terms as the feedback model.
  4. Mix the original query and the feedback model with equal weight (`original_weight = 0.5`).
  5. Score reviews with BM25, multiplying each term's contribution by its weight in the mixed query.

Drug filtering matches names exactly, ignoring case. It does not resolve brand and generic aliases.

### Validation

`python -m medreview.validate` checks that review IDs are unique, counts and file hashes match the cleaning report, every cleaned review is in the index, term statistics and document lengths agree with the postings, the SQLite file passes its integrity check, and no review text appears in both splits. This checks correctness, not search quality.

## Retrieval evaluation

1. **Queries.** 25 queries, each a concern paired with a drug, such as "dry cough" for Lisinopril. They are listed in `pool.py`.
2. **Pooling.** `python -m medreview.pool` runs all three methods on each query and merges their top 10 results, giving 396 distinct query-review pairs. The CSV records the rank each method gave each review, with the `Relevance` column filled in only for Q01.
3. **Judging.** Team members marked each pair relevant (1) or not (0) in the `Relevance` column: 380 relevant and 16 not. The judged copy is saved as `reports/relevance_judgments_pool.xlsx`, so rerunning `pool` does not overwrite the judgments.
4. **Metrics.** `python -m medreview.evaluation` reads the spreadsheet and reports Precision@10 and nDCG@10, averaged over queries.
   - **Precision@10**: the share of the top 10 results that are relevant.
   - **nDCG@10**: how close to the top the relevant results are ranked, so position counts.

| Method | Precision@10 | nDCG@10 |
| --- | ---: | ---: |
| TF-IDF | 0.948 | 0.971 |
| BM25 | 0.948 | 0.964 |
| RM3 | 0.948 | 0.977 |

Because the pool holds only each method's top 10, the ideal ranking used by nDCG is built from the judged reviews, not from every relevant review in the corpus.

## Output files

| Location | Contents |
| --- | --- |
| `data/raw/uci_drug_reviews.zip` | Original dataset |
| `data/processed/train.jsonl`, `test.jsonl` | Cleaned reviews; one JSON record per line |
| `data/processed/cleaning_report.json` | Cleaning counts and file hashes |
| `data/index/reviews.sqlite` | Search index |
| `data/index/reviews.json` | Index statistics |
| `reports/data_index_results.json` | Full-data validation results |
| `reports/relevance_judgments_pool.csv`, `.xlsx` | Pooled results and the judged copy |
| `reports/data_index_summary.md` | Summary of the cleaning and indexing work |

The raw data, cleaned files, and index are gitignored. `python -m medreview all` recreates them.

## Notes for the other packages

Train sentiment models and fit text features on **train.jsonl only**; reserve **test.jsonl** for evaluation. The default index searches both splits.
