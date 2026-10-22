"""Variance of word length and of syllables per word."""

import numpy as np
import textstat

from ..utils.nlp_setup import get_nlp


def _words(text: str) -> list:
    """Lower-cased spaCy tokens, without punctuation and spaces."""
    return [t.text.lower() for t in get_nlp()(text) if not (t.is_punct or t.is_space)]


def word_length_variance(text: str) -> float:
    """Variance of the words' lengths in characters."""
    words = _words(text)
    return float(np.var([len(w) for w in words])) if words else 0.0


def syllable_variance(text: str) -> float:
    """Variance of syllables per word, counted by textstat.

    textstat changed its counts after version 0.7.8, the one the released values were computed with.
    """
    words = _words(text)
    return float(np.var([textstat.syllable_count(w) for w in words])) if words else 0.0
