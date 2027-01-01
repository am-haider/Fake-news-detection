# Fake News Detection

Classify a news headline as real or fake using a classic text-classification
pipeline: text cleaning and stemming, TF-IDF features, and logistic
regression. A Streamlit web app serves the trained model.

## Problem

Given a news title, predict whether the story is real (`1`) or fake (`0`).

## Dataset

FakeNewsNet headlines (`Dataset.csv`, included in this repo), 23,196 rows:

- Columns: `title`, `news_url`, `source_domain`, `tweet_num`, `real`
- Label: `real` — 1 for real news, 0 for fake news
- 330 rows are missing `news_url` / `source_domain`; those are filled with
  empty strings, since only the title is used as input

## Approach

1. **Text cleaning** — strip non-letters, lowercase, remove English
   stopwords, stem with the Porter stemmer.
2. **Features** — `TfidfVectorizer` over the cleaned titles
   (12,546 features).
3. **Split** — 80/20 train/test split, stratified on the label
   (`random_state=2`).
4. **Model** — `LogisticRegression` on the TF-IDF vectors.
5. **Saved artefacts** — the trained model and vectorizer are pickled to
   `fake_news_model.sav` and `vectorizer.sav`, so the web app can load
   them without retraining.

## Results

| Set | Accuracy |
| --- | -------- |
| Train | 86.01% |
| Test | 83.49% |

## Web app

`Website_UI.py` is a Streamlit app: paste a news title, press Predict, and
it reports Real or Fake using the saved model and vectorizer.

```bash
streamlit run Website_UI.py
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook program.ipynb
```

Run the notebook cells top to bottom to retrain the model and regenerate the
`.sav` files. Notes:

- The notebook downloads the NLTK `stopwords` data on first run.
- It currently reads the dataset from a local Windows path — point the
  `read_csv` call at `Dataset.csv` in this repo before running.

## Files

- `program.ipynb` — full pipeline: loading, cleaning, stemming, TF-IDF, training, evaluation, saving the model
- `Website_UI.py` — Streamlit web app for live predictions
- `Dataset.csv` — FakeNewsNet headlines used for training
- `fake_news_model.sav` — trained logistic regression model
- `vectorizer.sav` — fitted TF-IDF vectorizer
- `requirements.txt` — Python dependencies
- [`MODEL_CARD.md`](MODEL_CARD.md) — model details, results and limitations
- `Video how model work.mp4` — walkthrough video of the model

