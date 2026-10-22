"""Syntactic features: sentence types, sentence-length simplicity, information density."""

from collections import Counter

import numpy as np
from nltk.tokenize import word_tokenize, sent_tokenize

from ..utils.nlp_setup import get_nlp


def _sentence_type(sentence: str) -> str:
    if "?" in sentence:
        return "question"
    if "!" in sentence:
        return "exclamation"
    if len(word_tokenize(sentence)) < 10:
        return "simple"
    if "," in sentence and any(mark in sentence for mark in ";:—-"):
        return "complex"
    return "compound"


def sentence_type_diversity(text: str) -> float:
    """Entropy of the sentence types in a text, divided by the entropy of an even spread over the types that occur.

    A sentence gets the first type that applies: question (contains "?"), exclamation (contains "!"),
    simple (fewer than 10 tokens), complex (a comma together with a semicolon, colon, dash or hyphen),
    compound (the rest). One sentence, or one type, gives 0.
    """
    sentences = sent_tokenize(text)
    types = Counter(_sentence_type(s) for s in sentences)
    if len(types) < 2:
        return 0.0
    shares = np.array(list(types.values())) / len(sentences)
    return float(-(shares * np.log(shares)).sum() / np.log(len(types)))


def syntactic_simplicity(text: str) -> float:
    """1 / (1 + mean tokens per sentence / 15): shorter sentences score higher."""
    sentences = sent_tokenize(text)
    if not sentences:
        return 0.0
    
    lengths = [len(word_tokenize(s)) for s in sentences]
    avg_len = sum(lengths) / len(lengths)
    
    return 1.0 / (1.0 + avg_len / 15.0) if avg_len > 0 else 0.0


def information_density(text: str) -> float:
    """(Nouns + verbs + adjectives + adverbs + 1.5 x named entities) / alphabetic tokens, from the spaCy parse."""
    doc = get_nlp()(text)
    words = sum(token.is_alpha for token in doc)
    if not words:
        return 0.0
    content = sum(token.pos_ in ("NOUN", "VERB", "ADJ", "ADV") for token in doc)
    return (content + 1.5 * len(doc.ents)) / words
