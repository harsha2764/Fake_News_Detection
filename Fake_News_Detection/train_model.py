"""
train_model.py
--------------
Trains the Fake News classifier and saves everything the app needs.

Run:  python train_model.py

Leakage-avoidance measures
  1. Duplicate articles are removed BEFORE the train/test split, so the same
     article can't appear in both sets.
  2. The TF-IDF vectorizer is fitted on the TRAINING set only; the test set is
     only transformed with it.
  3. Model selection uses cross-validation inside the training set (with TF-IDF
     inside each fold via a Pipeline). The test set is touched exactly once,
     for the final evaluation.

All reported metrics come from predictions on the real held-out test set.
"""

import argparse
import json
import sys
import urllib.request
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # headless backend: no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from preprocess import clean_text

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "news.csv"
DEMO_PATH = BASE_DIR / "data" / "demo_news.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "fake_news_model.pkl"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.pkl"
METRICS_PATH = MODEL_DIR / "metrics.json"
CM_IMAGE_PATH = MODEL_DIR / "confusion_matrix.png"
SAMPLES_PATH = MODEL_DIR / "sample_articles.json"

DATASET_URL = ("https://raw.githubusercontent.com/lutzhamel/fake-news/"
               "master/data/fake_or_real_news.csv")
DATASET_NAME = "Fake or Real News (public dataset, ~6.3k articles, title/text/label)"
RANDOM_STATE = 42
TEST_SIZE = 0.2


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def download_dataset(dest: Path = DATA_PATH) -> bool:
    """Try to download the public dataset. Returns True on success."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset from {DATASET_URL} ...")
        urllib.request.urlretrieve(DATASET_URL, dest)
        return dest.exists() and dest.stat().st_size > 1_000_000
    except Exception as exc:  # network errors, DNS, HTTP errors ...
        print(f"  Download failed: {exc}")
        return False


def build_demo_dataset(dest: Path = DEMO_PATH) -> Path:
    """Create a TINY, CLEARLY-LABELLED demonstration dataset.

    FALLBACK ONLY. It is hand-written, very small and stylistically simple, so
    a model trained on it will NOT generalise to real news. It exists purely so
    the pipeline can run end-to-end when the real dataset is unavailable.
    """
    fake = [
        "SHOCKING secret they don't want you to know miracle cure doctors hate this one weird trick share before it gets deleted everyone is talking about this unbelievable truth",
        "BREAKING celebrity dead hoax exposed insiders reveal mainstream media is hiding the horrifying truth from you wake up people share this now",
        "You won't believe what this politician did anonymous source claims total cover up the elites are terrified of this leaked proof",
        "Scientists SHOCKED as simple kitchen ingredient cures every disease overnight big pharma furious demands this video be banned immediately",
        "URGENT warning government secretly adding mind control chemicals to water supply whistleblower speaks out before disappearing forever",
        "Aliens confirmed living among us leaked documents prove huge conspiracy that the media refuses to report share everywhere right now",
        "Miracle weight loss pill melts fat in days no exercise needed celebrities are using it and doctors are being silenced about it",
        "Exposed the shocking real reason they are lying to you about the economy insiders say collapse is coming and nobody is talking about it",
        "Outrageous claim goes viral that famous company is poisoning customers on purpose truth they are desperately trying to bury revealed",
        "Anonymous insider drops bombshell that election was totally rigged with zero evidence needed just believe this explosive story and share",
    ]
    real = [
        "The city council voted on Tuesday to approve a new budget that increases funding for public transportation and road maintenance over the next fiscal year according to officials",
        "Researchers at the university published a peer reviewed study in a scientific journal examining the effects of sleep on memory in adults and described the limitations of their sample",
        "The central bank announced it would keep interest rates unchanged at its latest meeting citing steady inflation data and moderate growth in employment figures reported this quarter",
        "Officials said the new bridge will open to traffic next month after inspectors completed safety checks and contractors finished the final paving work on the approach roads",
        "The national football team won the match two to one on Saturday after scoring a late goal and the coach praised the players for their discipline in the second half",
        "A spokesperson for the health ministry said vaccination clinics will extend their opening hours this week and residents can book appointments through the official website",
        "The company reported quarterly earnings that were slightly above analyst expectations and said it plans to hire additional engineers at its regional offices next year",
        "Local school district announced that classes will resume on Monday following the holiday break and that bus schedules remain the same as previously published by the district",
        "The environment agency released its annual report showing that river water quality improved in most monitored locations while noting that some areas still need further work",
        "Lawmakers debated a proposed housing bill for several hours on Wednesday and the committee is expected to vote on amendments when the session resumes later this month",
    ]
    df = pd.DataFrame({
        "title": ["DEMO"] * 20,
        "text": fake + real,
        "label": ["FAKE"] * len(fake) + ["REAL"] * len(real),
    })
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False)
    return dest


def load_dataset(use_demo: bool = False):
    """Load the dataset. Returns (DataFrame, is_demo, dataset_name).

    Order: real dataset on disk -> try to download -> demo fallback (labelled).
    """
    if not use_demo:
        if not DATA_PATH.exists():
            print(f"Dataset not found at {DATA_PATH}.")
            download_dataset()
        if DATA_PATH.exists():
            try:
                df = pd.read_csv(DATA_PATH)
                if {"text", "label"}.issubset(df.columns) and len(df) > 100:
                    return df, False, DATASET_NAME
                print("data/news.csv is missing required columns "
                      "('text', 'label') or is too small.")
            except Exception as exc:
                print(f"Could not read {DATA_PATH}: {exc}")
        print("\n!!! Real dataset unavailable - using the tiny DEMONSTRATION "
              "dataset instead. Results will NOT reflect real-world performance. !!!\n")
    path = build_demo_dataset()
    return pd.read_csv(path), True, "DEMONSTRATION dataset (20 hand-written samples)"


# --------------------------------------------------------------------------
# Data preparation
# --------------------------------------------------------------------------
def prepare_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate, deduplicate and clean the dataset."""
    df = df.copy()
    if "title" not in df.columns:
        df["title"] = ""
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[df["label"].isin(["FAKE", "REAL"])]

    # Raw content = headline + body, mirroring what a user would paste.
    df["content"] = (df["title"].fillna("").astype(str) + ". "
                     + df["text"].astype(str)).str.strip()
    df = df[df["content"].str.len() > 0]

    # Remove contradictory duplicates (same text labelled both ways), then
    # exact duplicates, so no article can leak across the train/test split.
    n_labels = df.groupby("content")["label"].transform("nunique")
    df = df[n_labels == 1]
    df = df.drop_duplicates(subset="content")

    df["clean"] = df["content"].apply(clean_text)
    df = df[df["clean"].str.split().str.len() > 0]

    # Articles that differ only in punctuation/stop words become identical after
    # cleaning, so de-duplicate (and drop contradictions) on the cleaned text too.
    n_labels = df.groupby("clean")["label"].transform("nunique")
    df = df[n_labels == 1].drop_duplicates(subset="clean")
    return df.reset_index(drop=True)


# --------------------------------------------------------------------------
# Training / evaluation
# --------------------------------------------------------------------------
def make_vectorizer(min_df: int = 2) -> TfidfVectorizer:
    """TF-IDF settings. `min_df` is lowered for tiny (demo) datasets."""
    return TfidfVectorizer(max_df=0.7, min_df=min_df, ngram_range=(1, 2),
                           max_features=100_000, sublinear_tf=True)


def candidate_models() -> dict:
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, C=5.0,
                                                  random_state=RANDOM_STATE),
        # Passive Aggressive (PA-I). sklearn's PassiveAggressiveClassifier is
        # deprecated (removal in 1.10); this SGDClassifier configuration is the
        # officially recommended, mathematically equivalent replacement.
        "Passive Aggressive Classifier": SGDClassifier(
            loss="hinge", penalty=None, learning_rate="pa1", eta0=1.0,
            max_iter=1000, random_state=RANDOM_STATE),
    }


def save_confusion_matrix(cm: np.ndarray, labels, path: Path) -> None:
    """Save a confusion-matrix heatmap image."""
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix (held-out test set)")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black",
                    fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def top_features(model, vectorizer, n: int = 15) -> dict:
    """Most influential words per class (from the linear model coefficients)."""
    names = np.array(vectorizer.get_feature_names_out())
    coef = model.coef_[0]  # positive -> classes_[1] ("REAL")
    order = np.argsort(coef)
    return {
        str(model.classes_[0]): names[order[:n]].tolist(),
        str(model.classes_[1]): names[order[::-1][:n]].tolist(),
    }


def train(use_demo: bool = False) -> dict:
    """Full training pipeline. Returns the metrics dictionary."""
    raw, is_demo, dataset_name = load_dataset(use_demo)
    n_raw = len(raw)
    df = prepare_data(raw)
    print(f"Rows: raw={n_raw}, after cleaning/deduplication={len(df)}")
    print(df["label"].value_counts().to_string())
    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain both FAKE and REAL examples.")

    # 1) Split first, so nothing from the test set influences training.
    X_train, X_test, y_train, y_test, raw_train, raw_test = train_test_split(
        df["clean"], df["label"], df["content"], test_size=TEST_SIZE,
        stratify=df["label"], random_state=RANDOM_STATE)

    # 2) Model selection by cross-validation on the TRAINING set only.
    #    TF-IDF is inside the Pipeline, so it is re-fitted within each fold.
    cv_folds = 5 if len(X_train) >= 100 else 3
    min_df = 2 if len(X_train) >= 200 else 1
    cv_results = {}
    for name, clf in candidate_models().items():
        pipe = Pipeline([("tfidf", make_vectorizer(min_df)), ("clf", clf)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv_folds,
                                 scoring="f1_macro", n_jobs=-1)
        cv_results[name] = {"mean_f1_macro": float(scores.mean()),
                            "std": float(scores.std())}
        print(f"  CV ({cv_folds}-fold) {name}: F1 = {scores.mean():.4f} "
              f"+/- {scores.std():.4f}")
    best_name = max(cv_results, key=lambda k: cv_results[k]["mean_f1_macro"])
    print(f"Selected model: {best_name}")

    # 3) Fit TF-IDF on TRAIN only, transform test with it, then train final model.
    vectorizer = make_vectorizer(min_df)
    Xtr = vectorizer.fit_transform(X_train)
    Xte = vectorizer.transform(X_test)
    model = candidate_models()[best_name]
    model.fit(Xtr, y_train)

    # 4) Evaluate on the untouched test set.
    y_pred = model.predict(Xte)
    labels = [str(c) for c in model.classes_]
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    metrics = {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "model_name": best_name,
        "dataset_name": dataset_name,
        "dataset_is_demo": bool(is_demo),
        "dataset_url": None if is_demo else DATASET_URL,
        "rows_raw": int(n_raw),
        "rows_after_cleaning": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "classes": labels,
        "accuracy": float(accuracy_score(y_test, y_pred)),
        # Macro average = unweighted mean over FAKE and REAL.
        "precision": float(precision_score(y_test, y_pred, average="macro", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="macro", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
        "per_class": classification_report(y_test, y_pred, output_dict=True,
                                           zero_division=0),
        "confusion_matrix": cm.tolist(),
        "cv_results": cv_results,
        "cv_folds": cv_folds,
        "top_features": top_features(model, vectorizer),
        "supports_probability": hasattr(model, "predict_proba"),
    }

    # 5) Persist artefacts.
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    save_confusion_matrix(cm, labels, CM_IMAGE_PATH)

    # A few genuine held-out test articles (with their true labels) that the
    # app offers as one-click examples.
    samples = []
    for lab in labels:
        for text in raw_test[y_test == lab].head(2):
            samples.append({"true_label": lab, "text": text[:4000]})
    SAMPLES_PATH.write_text(json.dumps(samples, indent=2))

    print("\n=== Test-set results ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f} (macro)")
    print(f"Recall   : {metrics['recall']:.4f} (macro)")
    print(f"F1-score : {metrics['f1']:.4f} (macro)")
    print(f"Confusion matrix (rows=true, cols=pred, order={labels}):\n{cm}")
    print(f"\nSaved: {MODEL_PATH.name}, {VECTORIZER_PATH.name}, metrics.json")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the fake news model.")
    parser.add_argument("--demo", action="store_true",
                        help="Force the tiny demonstration dataset (testing only).")
    args = parser.parse_args()
    try:
        train(use_demo=args.demo)
    except Exception as exc:
        print(f"Training failed: {exc}", file=sys.stderr)
        sys.exit(1)
