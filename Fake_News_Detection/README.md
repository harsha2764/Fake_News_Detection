# 📰 Fake News Detection System Using NLP and Machine Learning

A Streamlit web app that analyses the text of a news article and predicts whether it
resembles **FAKE** or **REAL** news, using NLP preprocessing, TF-IDF features and a
scikit-learn classifier.

> ⚠️ **This tool recognises writing patterns, it does not verify facts.** It can be wrong.
> Always check claims against trusted sources.

---

## Results (measured, not assumed)

Trained on the public *Fake or Real News* dataset (6,335 articles → 6,303 after removing
duplicates; 80 / 20 stratified train / test split, `random_state=42`).

| Metric (held-out test set, 1,261 articles) | Score |
|---|---|
| Accuracy  | 95.24 % |
| Precision (macro) | 95.28 % |
| Recall (macro)    | 95.24 % |
| F1-score (macro)  | 95.24 % |

Confusion matrix (rows = true, columns = predicted):

|          | Pred FAKE | Pred REAL |
|----------|-----------|-----------|
| **True FAKE** | 609 | 21 |
| **True REAL** | 39  | 592 |

**How to read these numbers**
- Every figure is computed by `train_model.py` from predictions on the held-out test set
  and saved to `models/metrics.json`; the dashboard only *reads* that file.
- Test accuracy varies by roughly ±1–2 points depending on which articles land in the
  test set. The 5-fold cross-validation F1 on the training data (≈ 94.8 %) is a steadier estimate.
- These scores are for *this dataset* (mostly English news around the 2016 US election).
  Performance on other topics, years or sources will likely be lower.
- The model learns **style and topic cues** of this dataset, so some "indicative words"
  it shows may look surprising. That is a limitation of the data, not a sign of fact-checking.

## How data leakage is avoided

1. Duplicate and contradictory articles are removed **before** the train/test split
   (both on raw text and on cleaned text).
2. The TF-IDF vectorizer is **fitted on training data only**.
3. Model choice (Logistic Regression vs Passive Aggressive) is made by cross-validation
   **inside the training set**, with TF-IDF inside each fold. The test set is used once, for the final evaluation.

## Project structure

```
Fake_News_Detection/
├── app.py                  # Streamlit dashboard
├── train_model.py          # Data loading, training, evaluation, saving
├── preprocess.py           # Text cleaning + input validation (shared by both)
├── requirements.txt
├── README.md
├── .streamlit/config.toml  # Theme
├── data/
│   └── news.csv            # Dataset (auto-downloaded if missing)
├── models/
│   ├── fake_news_model.pkl     # Trained classifier (joblib)
│   ├── tfidf_vectorizer.pkl    # Fitted TF-IDF vectorizer (joblib)
│   ├── metrics.json            # Real test-set metrics written by training
│   ├── confusion_matrix.png
│   └── sample_articles.json    # Real held-out test articles for the demo buttons
└── screenshots/            # Screenshots of the running app
```

## Setup and run (VS Code terminal)

Requires Python 3.9+ (developed and tested on Python 3.12).

**Windows (PowerShell)**
```powershell
cd Fake_News_Detection
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
python train_model.py      # optional: trained models are already included
streamlit run app.py
```

**macOS / Linux**
```bash
cd Fake_News_Detection
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train_model.py      # optional: trained models are already included
streamlit run app.py
```

The app opens at <http://localhost:8501>.

- Training takes about 2 minutes (cross-validation with bigrams).
- If `data/news.csv` is missing (it is not stored in the Git repo), `train_model.py` downloads it automatically.
- If the app is opened before a model exists, it shows a **Train model now** button.
- If your scikit-learn version differs from the one used to create the `.pkl` files and loading
  fails, just re-run `python train_model.py`.

## Features

- **Analyze News:** paste an article, get a clear FAKE / REAL card, plus the words that pushed
  the model each way. Four real test-set articles can be loaded with one click.
- **Model Performance:** accuracy, precision, recall, F1, confusion matrix, per-class results,
  model-selection scores and most influential words.
- **About:** pipeline, dataset and limitations.
- **Input handling:** empty text, whitespace only, mostly numbers/symbols, too few meaningful
  words, over-long text and non-English text are rejected with a helpful message.
- **No invented confidence:** a percentage is shown only if the model really outputs
  probabilities (Logistic Regression does; the selected Passive Aggressive model does not, so
  the app says so instead of showing a made-up number).

## Fallback behaviour

If the real dataset cannot be loaded or downloaded, training uses a **tiny, hand-written
DEMONSTRATION dataset (20 samples)** and the app displays a warning banner. That fallback only
proves the pipeline runs; its predictions are **not reliable**.

## Tech stack

Python · Streamlit · Pandas · NumPy · NLTK · scikit-learn (TF-IDF, Logistic Regression,
Passive Aggressive) · Matplotlib · joblib

## Dataset

*Fake or Real News* CSV (title, text, label), fetched from
<https://github.com/lutzhamel/fake-news>. Please check that repository for its terms of use
before redistributing the data.

## Limitations

- Detects writing style, not factual truth.
- Trained on one English-language dataset from a specific period.
- Satire, opinion pieces and very short texts are error-prone.
- Not suitable as the sole basis for any real-world decision.
