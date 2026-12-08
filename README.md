# MedReview

Search medication reviews by the concern you have. Ask a question such as "Does trazodone help with sleep and does it make you feel groggy?" and MedReview finds that drug's most relevant reviews in the UCI Drugs.com dataset and summarizes them two ways: whether the drug worked, and which side effects people report.

## Quick start

Requires **Python 3.10+**. Run every command from the repository root.

```bash
pip install -r requirements.txt
python -m medreview all                # once: download, clean, and index the reviews (a few minutes)
python -m medreview.sentiment train    # optional: more accurate logistic regression sentiment model (about 3 minutes)
streamlit run app.py
```

The app opens in the browser. If you skip the `train` step, the app uses VADER for sentiment instead of the logistic regression model.

## Using the app

1. Type a question in the box, or select a pre-filled example. Name a drug and what you want to know about it (e.g., "Does sertraline help anxiety, and does it cause nausea?")
2. Read the summary:
   - **Does it work?** Share of positive, mixed, and negative reviews, judged only from the sentences about effectiveness.
   - **Does it cause ...?** For each side effect in your question, how many reviews report it and how many say they did not have it.
   - **Side effects.** The most reported side effects in the matched reviews and across all of the drug's reviews.
   - **Reviews.** The matched reviews, best match first, with each sentence marked as effectiveness or side effects.
3. If the question names no drug ("Which sleep medicine works without grogginess?"), the app compares the drugs behind the best-matching reviews. Pick one to open its summary.

The sidebar changes how the answer is built:

| Control | What it does |
| --- | --- |
| Drug | Choose the drug yourself instead of having it found in the question. Brand and generic names are separate entries. |
| Condition | Limit the summary to reviews written for one condition. |
| Ranking | BM25, TF-IDF, or RM3. |
| Reviews to summarize | How many of the best-matching reviews the summary uses (10 to 200). |
| Sentiment model | Logistic regression or VADER. Shown only after `python -m medreview.sentiment train`. |

"How this works" at the bottom of the page explains the steps and shows the evaluation scores of each component.

The first question about a drug reads all of that drug's reviews, which takes up to a few seconds for the largest drugs. Later questions about it are instant.

## Using the command line

Each component also runs without the app. The linked READMEs list every command and option.

| Command | What it does |
| --- | --- |
| `python -m medreview.summary "Does sertraline cause nausea?"` | Prints the app's summary in the terminal. |
| `python -m medreview search "sleep groggy" --drug "Trazodone" --limit 5` | Prints the top BM25 results as JSON. |
| `python -m medreview.sentiment predict "It worked but the nausea was awful."` | Labels one review `negative`, `neutral`, or `positive`. |
| `python -m medreview.aspects classify "It helped me sleep. But I felt groggy all morning."` | Labels each sentence `effectiveness`, `side_effects`, or `neither`. |

## How it works

```
Drugs.com reviews ──> clean ──> inverted index (SQLite)
                                        │
question ──> find drug and concerns ──> rank the drug's reviews (BM25 / TF-IDF / RM3)
                                        │
                                label each sentence: effectiveness / side effects / neither
                                        │
                  ┌─────────────────────┴─────────────────────┐
     sentiment of the effectiveness sentences     side effects reported or denied
                  └─────────────────────┬─────────────────────┘
                                     summary
```

Each stage is a separate package with its own README covering usage, implementation, evaluation, and known limits.

| Stage | Code | Documentation | Results |
| --- | --- | --- | --- |
| Cleaning, search index, ranking methods, retrieval evaluation | `medreview/*.py` | [medreview/README.md](medreview/README.md) | [data_index_summary.md](reports/data_index_summary.md) |
| Review sentiment (VADER and logistic regression) | `medreview/sentiment/` | [medreview/sentiment/README.md](medreview/sentiment/README.md) | [sentiment_summary.md](reports/sentiment_summary.md) |
| Sentence aspects and side-effect extraction | `medreview/aspects/` | [medreview/aspects/README.md](medreview/aspects/README.md) | [aspects_summary.md](reports/aspects_summary.md) |
| Question parsing, summaries, and the app | `medreview/summary/`, `app.py` | [medreview/summary/README.md](medreview/summary/README.md) | [summaries_summary.md](reports/summaries_summary.md) |

## Repository layout

| Location | Contents |
| --- | --- |
| `app.py` | The Streamlit app. |
| `medreview/` | The Python package: one module or subpackage per stage above. |
| `tests/` | Unit tests. |
| `data/` | Dataset, cleaned reviews, index, and models. Mostly generated and gitignored; `python -m medreview all` recreates it. The hand labels and the side-effect table are committed. |
| `reports/` | Evaluation outputs and a written summary of each stage. |
| `.streamlit/config.toml` | App theme. |

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests use small built-in sample data, so they need the packages in `requirements.txt` but not the downloaded dataset. Successful output ends with `OK`.

## Data source

Kallumadi, S. and Gräßer, F. (2018). *Drug Review Dataset (Drugs.com)*, UCI Machine Learning Repository. [Dataset and citation](https://doi.org/10.24432/C5SK5S).

Reviews describe personal experiences and are not medical advice.
