# Model Card — Fake News Detection

## Model

TF-IDF text features (12,546 features) with a Logistic Regression
classifier that labels a news headline as Real or Fake. Training is in
`program.ipynb`; `Website_UI.py` is a Streamlit app serving the saved
model and vectorizer.

## Data

- FakeNewsNet-style headline dataset, 23,196 rows, included in this
  repository as `Dataset.csv`.
- Only the headline/title text is used — no article body, source,
  author or publication metadata.

## Reported results

- Training accuracy 86.01%, test accuracy 83.49% as recorded in the
  notebook.
- The small train/test gap suggests limited overfitting for a linear
  model on TF-IDF features, but accuracy alone hides the error balance:
  flagging real news as fake and missing fake news are very different
  mistakes, and per-class precision/recall are not reported yet.

## Intended use

- Learning and demonstration: a complete text-classification pipeline
  from raw headlines to a small web app.
- Not a fact-checking tool. A headline-only classifier cannot verify
  claims, and its judgement reflects wording patterns in the training
  data, not truth.

## Limitations

- Headlines only: satire, clickbait and out-of-context real headlines
  are easy to misclassify. The app therefore only predicts on
  headline-sized input: at least three words, no more than 500
  characters, and containing letters — numbers or symbols alone are
  rejected instead of being judged.
- No handling of topics or writing styles absent from the training data;
  expect weaker performance on newer events and different outlets.
- The displayed confidence is the model's predicted probability, which
  is uncalibrated and should not be read as a probability of truth.

## How to run

```bash
pip install -r requirements.txt
streamlit run Website_UI.py
```

To retrain, run `program.ipynb` top to bottom.
