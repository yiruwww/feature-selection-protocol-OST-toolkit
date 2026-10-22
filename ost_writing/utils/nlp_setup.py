"""Loads the spaCy model and the NLTK data once, on first use."""

import nltk
from nltk.corpus import stopwords

_nlp = None
_stopwords = None


def get_nlp():
    """The spaCy English model, downloaded on first use if missing."""
    global _nlp
    if _nlp is None:
        import spacy
        try:
            _nlp = spacy.load("en_core_web_sm")
        except OSError:
            import subprocess
            import sys
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            _nlp = spacy.load("en_core_web_sm")
    return _nlp


def get_stopwords():
    """NLTK's English stop words, as a set."""
    global _stopwords
    if _stopwords is None:
        try:
            _stopwords = set(stopwords.words("english"))
        except LookupError:
            nltk.download("stopwords", quiet=True)
            _stopwords = set(stopwords.words("english"))
    return _stopwords


def ensure_nltk_data():
    """Download the NLTK data the features need, if missing."""
    # NLTK 3.9 reads punkt_tab; earlier versions read punkt
    packages = {"punkt": "tokenizers", "punkt_tab": "tokenizers", "wordnet": "corpora", "stopwords": "corpora"}
    for pkg, folder in packages.items():
        try:
            nltk.data.find(f"{folder}/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
