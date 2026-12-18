"""
preprocess.py
-------------
Text preprocessing and input validation, shared by train_model.py and app.py.

Using ONE module for both training and prediction guarantees that user input
is cleaned exactly the same way as the data the model was trained on.
"""

import re
import string
from typing import Optional, Tuple

import nltk

# Minimum amount of text needed for a meaningful prediction.
MIN_WORDS = 20
MAX_CHARS = 100_000

_STOP_WORDS: Optional[set] = None


def _load_stop_words() -> set:
    """Load NLTK English stop words (downloading them once if needed).

    Falls back to scikit-learn's built-in list if NLTK data can't be fetched
    (e.g. no internet), so the app never crashes because of this.
    """
    global _STOP_WORDS
    if _STOP_WORDS is not None:
        return _STOP_WORDS
    try:
        from nltk.corpus import stopwords
        try:
            _STOP_WORDS = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            _STOP_WORDS = set(stopwords.words("english"))
    except Exception:
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
        _STOP_WORDS = set(ENGLISH_STOP_WORDS)
    return _STOP_WORDS


# Pre-compiled patterns for speed.
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_SPACES_RE = re.compile(r"\s+")


def clean_text(text) -> str:
    """Convert raw news text into a clean string of meaningful lowercase words.

    Steps: lowercase -> strip URLs/HTML -> remove punctuation, digits and
    special characters -> remove stop words and 1-letter tokens.
    """
    if text is None or not isinstance(text, str):
        return ""
    text = text.lower()
    text = _URL_RE.sub(" ", text)
    text = _HTML_RE.sub(" ", text)
    text = text.replace("\u2019", "'")  # normalise curly apostrophes
    # Remove punctuation (apostrophes dropped so "don't" -> "dont").
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = _NON_ALPHA_RE.sub(" ", text)
    text = _SPACES_RE.sub(" ", text).strip()

    stop_words = _load_stop_words()
    tokens = [t for t in text.split() if len(t) > 1 and t not in stop_words]
    return " ".join(tokens)


def validate_input(text) -> Tuple[bool, str]:
    """Check user input before predicting.

    Returns (is_valid, message). `message` explains the problem when invalid.
    """
    if text is None or not isinstance(text, str):
        return False, "Input must be text."
    stripped = text.strip()
    if not stripped:
        return False, "Please paste a news article before clicking Analyze."
    if len(stripped) > MAX_CHARS:
        return False, f"The text is too long (max {MAX_CHARS:,} characters)."

    letters = sum(ch.isalpha() for ch in stripped)
    if letters / max(len(stripped), 1) < 0.5:
        return False, ("The input doesn't look like readable text "
                       "(too many numbers or symbols).")

    cleaned = clean_text(stripped)
    n_words = len(cleaned.split())
    if n_words < MIN_WORDS // 2:
        return False, ("Not enough meaningful words to analyse. "
                       f"Please paste a full article (at least ~{MIN_WORDS} words).")
    return True, ""
