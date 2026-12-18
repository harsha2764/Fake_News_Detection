"""
app.py
------
Streamlit dashboard for the Fake News Detection System.

Run:  streamlit run app.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from preprocess import MIN_WORDS, clean_text, validate_input

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "fake_news_model.pkl"
VECTORIZER_PATH = BASE_DIR / "models" / "tfidf_vectorizer.pkl"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"
SAMPLES_PATH = BASE_DIR / "models" / "sample_articles.json"

st.set_page_config(page_title="Fake News Detector", page_icon="📰",
                   layout="wide", initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------
st.markdown("""
<style>
    .block-container {padding-top: 2rem; max-width: 1200px;}
    .hero {background: linear-gradient(135deg, #1e3a8a 0%, #4f46e5 100%);
           padding: 2rem 2.2rem; border-radius: 16px; color: #fff; margin-bottom: 1.2rem;}
    .hero h1 {margin: 0 0 .4rem 0; font-size: 2rem; color: #fff;}
    .hero p {margin: 0; font-size: 1.02rem; opacity: .92; color: #fff;}
    .metric-card {background: #fff; border: 1px solid #e5e7eb; border-radius: 14px;
                  padding: 1.1rem 1rem; text-align: center;
                  box-shadow: 0 1px 3px rgba(0,0,0,.06);}
    .metric-card .value {font-size: 2rem; font-weight: 700; color: #1e3a8a;}
    .metric-card .label {font-size: .85rem; color: #6b7280; text-transform: uppercase;
                         letter-spacing: .05em;}
    .result-card {border-radius: 16px; padding: 1.6rem; text-align: center; margin: .5rem 0 1rem 0;}
    .result-fake {background: #fef2f2; border: 2px solid #ef4444;}
    .result-real {background: #f0fdf4; border: 2px solid #22c55e;}
    .result-card .verdict {font-size: 2.2rem; font-weight: 800; margin: 0;}
    .result-fake .verdict {color: #b91c1c;}
    .result-real .verdict {color: #15803d;}
    .result-card .sub {color: #374151; margin-top: .3rem;}
    .chip {display: inline-block; padding: .2rem .65rem; margin: .15rem; border-radius: 999px;
           font-size: .85rem; font-weight: 600;}
    .chip-fake {background: #fee2e2; color: #991b1b;}
    .chip-real {background: #dcfce7; color: #166534;}
    .notice {background: #fffbeb; border-left: 4px solid #f59e0b; padding: .8rem 1rem;
             border-radius: 8px; color: #78350f; font-size: .92rem;}
    @media (max-width: 640px) {
        .hero h1 {font-size: 1.5rem;} .metric-card .value {font-size: 1.5rem;}
        .result-card .verdict {font-size: 1.7rem;}
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------------------------------
# Loading artefacts
# --------------------------------------------------------------------------
def artefacts_exist() -> bool:
    return all(p.exists() for p in (MODEL_PATH, VECTORIZER_PATH, METRICS_PATH))


@st.cache_resource(show_spinner="Loading model...")
def load_artefacts():
    """Load model, vectorizer and the metrics computed at training time."""
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    metrics = json.loads(METRICS_PATH.read_text())
    return model, vectorizer, metrics


def load_samples() -> list:
    try:
        return json.loads(SAMPLES_PATH.read_text())
    except Exception:
        return []


# --------------------------------------------------------------------------
# Prediction
# --------------------------------------------------------------------------
def analyse(text: str, model, vectorizer) -> dict:
    """Run the full pipeline on one article and return the results."""
    cleaned = clean_text(text)
    X = vectorizer.transform([cleaned])
    label = str(model.predict(X)[0])

    result = {"label": label, "n_words": len(cleaned.split()),
              "n_known": int(X.nnz), "probability": None, "score": None}

    # Only show a probability if the model genuinely provides one.
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        result["probability"] = float(proba[list(model.classes_).index(label)])
    if hasattr(model, "decision_function"):
        result["score"] = float(np.ravel(model.decision_function(X))[0])

    # Explanation: contribution of each word = tf-idf value x model coefficient.
    # classes_[1] ("REAL") is the positive class, so positive => REAL, negative => FAKE.
    result["toward_real"], result["toward_fake"] = [], []
    if hasattr(model, "coef_") and X.nnz > 0:
        names = np.array(vectorizer.get_feature_names_out())
        idx = X.indices
        contrib = X.data * model.coef_[0][idx]
        order = np.argsort(contrib)
        result["toward_fake"] = [names[idx[i]] for i in order[:8] if contrib[i] < 0]
        result["toward_real"] = [names[idx[i]] for i in order[::-1][:8] if contrib[i] > 0]
    return result


# --------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------
def metric_card(label: str, value: str) -> str:
    return (f'<div class="metric-card"><div class="value">{value}</div>'
            f'<div class="label">{label}</div></div>')


def chips(words, css) -> str:
    return "".join(f'<span class="chip {css}">{w}</span>' for w in words) or "<i>none</i>"


def set_article(text: str):
    st.session_state["article"] = text


def clear_article():
    st.session_state["article"] = ""


def plot_confusion_matrix(cm, labels):
    cm = np.array(cm)
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm[i, j]), ha="center", va="center", fontsize=15,
                    fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------
# Hero
# --------------------------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>📰 Fake News Detection System</h1>
  <p>An NLP and machine-learning application that analyses the writing of a news
  article and estimates whether it resembles FAKE or REAL news.</p>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Make sure a trained model exists before anything else
# --------------------------------------------------------------------------
if not artefacts_exist():
    st.error("No trained model was found. The model must be trained before it can "
             "make predictions.")
    st.write("Train it from the terminal with `python train_model.py`, "
             "or click the button below (takes about 1–2 minutes).")
    if st.button("🚀 Train model now"):
        with st.spinner("Training... this can take a couple of minutes."):
            try:
                from train_model import train
                train()
                load_artefacts.clear()
                st.success("Training complete.")
                st.rerun()
            except Exception as exc:
                st.error(f"Training failed: {exc}")
    st.stop()

try:
    model, vectorizer, metrics = load_artefacts()
except Exception as exc:
    st.error(f"The saved model could not be loaded ({exc}). "
             "Please re-run `python train_model.py`.")
    st.stop()

if metrics.get("dataset_is_demo"):
    st.warning("⚠️ This model was trained on the tiny DEMONSTRATION dataset because the "
               "real dataset was unavailable. Its predictions are NOT reliable. "
               "Run `python train_model.py` again with internet access.")

tab_analyze, tab_perf, tab_about = st.tabs(["🔍 Analyze News", "📊 Model Performance", "ℹ️ About"])

# --------------------------------------------------------------------------
# Tab 1: Analyze
# --------------------------------------------------------------------------
with tab_analyze:
    left, right = st.columns([3, 2], gap="large")

    with left:
        st.subheader("Paste a news article")
        st.text_area("Article text", key="article", height=300,
                     placeholder="Paste the headline and body of a news article here...",
                     label_visibility="collapsed")
        b1, b2, _ = st.columns([1, 1, 2])
        analyse_clicked = b1.button("🔎 Analyze", type="primary")
        b2.button("Clear", on_click=clear_article)

        samples = load_samples()
        if samples:
            st.caption("Or try a real article from the held-out test set "
                       "(true label shown on the button):")
            cols = st.columns(len(samples))
            for i, s in enumerate(samples):
                cols[i].button(f"Sample {i + 1} · {s['true_label']}", key=f"sample_{i}",
                               on_click=set_article, args=(s["text"],))

    with right:
        st.subheader("Result")
        if analyse_clicked:
            text = st.session_state.get("article", "")
            ok, message = validate_input(text)
            if not ok:
                st.warning(message)
            else:
                res = analyse(text, model, vectorizer)
                is_fake = res["label"] == "FAKE"
                css = "result-fake" if is_fake else "result-real"
                icon = "🚨" if is_fake else "✅"
                sub = ("This article's wording resembles FAKE news in the training data."
                       if is_fake else
                       "This article's wording resembles REAL news in the training data.")
                st.markdown(f'<div class="result-card {css}"><p class="verdict">{icon} {res["label"]}</p>'
                            f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)

                if res["probability"] is not None:
                    st.metric("Model probability for this class", f"{res['probability']:.1%}")
                else:
                    st.caption("This model type does not output probabilities, so no "
                               "confidence percentage is shown.")

                if res["n_words"] < MIN_WORDS:
                    st.info("This text is short; predictions on short text are less reliable.")

                st.markdown("**Words pushing toward REAL**")
                st.markdown(chips(res["toward_real"], "chip-real"), unsafe_allow_html=True)
                st.markdown("**Words pushing toward FAKE**")
                st.markdown(chips(res["toward_fake"], "chip-fake"), unsafe_allow_html=True)

                with st.expander("Technical details"):
                    st.write(f"Words after preprocessing: **{res['n_words']}**")
                    st.write(f"Words recognised by the model vocabulary: **{res['n_known']}**")
                    if res["score"] is not None:
                        st.write(f"Raw decision score: **{res['score']:+.3f}** "
                                 "(positive → REAL, negative → FAKE; a raw margin, "
                                 "not a probability)")
        else:
            st.info("Paste an article (or pick a sample) and click **Analyze**.")

    st.markdown('<div class="notice"><b>Important:</b> this tool detects writing patterns '
                'learned from a historical dataset. It does <u>not</u> verify facts, and it can '
                'be wrong. Always check claims against trusted sources.</div>',
                unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Tab 2: Model performance (all numbers read from metrics.json, computed on test data)
# --------------------------------------------------------------------------
with tab_perf:
    st.subheader("Performance on the held-out test set")
    st.caption(f"Model: **{metrics['model_name']}** · Test articles: **{metrics['test_size']:,}** "
               "· Scores are macro-averaged over FAKE and REAL.")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(metric_card("Accuracy", f"{metrics['accuracy']:.2%}"), unsafe_allow_html=True)
    c2.markdown(metric_card("Precision", f"{metrics['precision']:.2%}"), unsafe_allow_html=True)
    c3.markdown(metric_card("Recall", f"{metrics['recall']:.2%}"), unsafe_allow_html=True)
    c4.markdown(metric_card("F1-score", f"{metrics['f1']:.2%}"), unsafe_allow_html=True)
    st.write("")

    cm_col, detail_col = st.columns([2, 3], gap="large")
    with cm_col:
        st.markdown("**Confusion matrix**")
        st.pyplot(plot_confusion_matrix(metrics["confusion_matrix"], metrics["classes"]))
    with detail_col:
        st.markdown("**Per-class results**")
        rows = []
        for cls in metrics["classes"]:
            r = metrics["per_class"][cls]
            rows.append({"Class": cls, "Precision": round(r["precision"], 4),
                         "Recall": round(r["recall"], 4), "F1-score": round(r["f1-score"], 4),
                         "Test articles": int(r["support"])})
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        st.markdown("**Model selection (cross-validation on training data only)**")
        cv_rows = [{"Model": n, "Mean F1": round(v["mean_f1_macro"], 4),
                    "Std": round(v["std"], 4)} for n, v in metrics["cv_results"].items()]
        st.dataframe(pd.DataFrame(cv_rows), hide_index=True)

    st.markdown("**Most influential words learned by the model**")
    f1c, f2c = st.columns(2)
    tf = metrics.get("top_features", {})
    f1c.markdown("Indicative of FAKE")
    f1c.markdown(chips(tf.get("FAKE", []), "chip-fake"), unsafe_allow_html=True)
    f2c.markdown("Indicative of REAL")
    f2c.markdown(chips(tf.get("REAL", []), "chip-real"), unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Tab 3: About
# --------------------------------------------------------------------------
with tab_about:
    st.subheader("About this project")
    st.markdown(f"""
**Goal:** classify a news article as potentially **FAKE** or **REAL** using NLP and machine learning.

**Pipeline**
1. **Preprocessing** – lowercase, remove URLs/HTML, punctuation, digits and stop words (NLTK).
2. **Feature extraction** – TF-IDF with unigrams and bigrams.
3. **Classification** – Logistic Regression and Passive Aggressive classifiers were compared by
   cross-validation; the better one (**{metrics['model_name']}**) was kept.
4. **Evaluation** – accuracy, precision, recall, F1 and confusion matrix on a held-out test set.

**Dataset:** {metrics['dataset_name']}.
{metrics['rows_raw']:,} rows loaded → {metrics['rows_after_cleaning']:,} after removing duplicates and
empty entries ({metrics['train_size']:,} train / {metrics['test_size']:,} test).
Trained at: {metrics['trained_at']}.

**Limitations**
- The model learns *writing style* from one dataset (mostly English-language news from around
  2016). It does not check facts and may not generalise to other topics, years or sources.
- Satire, opinion pieces and very short texts are especially error-prone.
- High test scores on this dataset do not guarantee the same accuracy on news elsewhere.
- Use the result as a hint, not a verdict.
""")
