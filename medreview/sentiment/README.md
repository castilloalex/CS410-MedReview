# Sentiment: VADER vs logistic regression

Labels a whole review `negative`, `neutral`, or `positive`. The [summary](../summary/README.md) package uses it to score the effectiveness sentences of each review.

Needs the packages in `requirements.txt`. `train` and `evaluate` need the cleaned data from `python -m medreview all`. Run commands from the repository root.

## Commands

| Command | What it does |
| --- | --- |
| `python -m medreview.sentiment train` | Tunes `C`, fits on the train split, and saves `data/sentiment/sentiment_logreg.joblib`. About 3 minutes. |
| `python -m medreview.sentiment evaluate` | Scores both methods on the test split. Writes `reports/sentiment_eval.csv` and `reports/sentiment_confusion.csv`. About 30 seconds. Needs the trained model. |
| `python -m medreview.sentiment predict "It worked but the nausea was awful."` | Prints the label of one review. Add `--method vader` to use VADER. |
| `python -m unittest tests.test_sentiment -v` | Runs the sentiment tests. |

`train` options: `--C` (values to try, default `0.25 1 4 16`), `--val-size` (default `0.1`), `--seed` (default `410`). All three commands accept `--model` for the model file, and `train` and `evaluate` accept `--data-dir`.

## Use from code

```python
from medreview.sentiment import predict_sentiment

predict_sentiment(review_text)                  # logistic regression (needs the trained model)
predict_sentiment(review_text, method="vader")  # no model file needed
```

The classifiers can also be used directly. Both have `predict(texts)` and `predict_one(text)`:

```python
from medreview.sentiment import LogRegSentimentClassifier, VaderSentimentClassifier

clf = LogRegSentimentClassifier.load("data/sentiment/sentiment_logreg.joblib")
clf.predict(["It worked well.", "Made me sick."])
```

## How it works

| File | Role |
| --- | --- |
| `labels.py` | `rating_to_label`: turns the 1-10 user rating into the label to predict. |
| `vader.py` | `VaderSentimentClassifier`. |
| `model.py` | `LogRegSentimentClassifier`. |
| `api.py` | `predict_sentiment` and a cache so each model is loaded once. |
| `__main__.py` | The command line: `train`, `evaluate`, `predict`. |

- **Labels.** There are no hand labels. A rating of 1-4 is `negative`, 5-6 is `neutral`, and 7-10 is `positive`.
- **VADER.** A sentiment lexicon with rules and no training. A compound score of 0.05 or more is `positive`, -0.05 or less is `negative`, and anything between is `neutral`.
- **Logistic regression.** TF-IDF over word 1-2 grams (terms in at least 2 reviews, sublinear term frequency) into logistic regression with balanced class weights.
- **Training.** `train` holds out 10% of the train split, picks the `C` with the best macro-F1 on it, then refits on the whole train split. The held-out part is grouped by review text, because many reviews are posted under several drug names with the same text and a random split would put copies on both sides.
- **Evaluation.** The test split is used only by `evaluate`. Cleaning already removed training reviews whose text appears in the test split.

## Results

On the 53,753 test reviews, logistic regression reaches 0.781 accuracy and 0.633 macro-F1; VADER reaches 0.577 and 0.413. The full table and discussion are in [reports/sentiment_summary.md](../../reports/sentiment_summary.md).

## Output files

| Location | Contents |
| --- | --- |
| `data/sentiment/sentiment_logreg.joblib` | Trained model (gitignored; `train` creates it) |
| `reports/sentiment_eval.csv` | Precision, recall, and F1 per class and method |
| `reports/sentiment_confusion.csv` | Confusion matrices |
| `reports/sentiment_summary.md` | Summary of the sentiment work |

## Known limits

- `neutral` is the hardest class for both methods (F1 0.290 for logistic regression): a 5-6 rating usually means a mixed experience, so the text has both positive and negative language.
- VADER scores symptom and side-effect words as negative even when the drug helped.
- The model is trained on whole reviews; the summary package applies it to a few sentences at a time.
