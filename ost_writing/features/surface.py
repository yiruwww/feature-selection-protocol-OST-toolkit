"""Surface features: word count, sentence length, long sentences."""

from nltk.tokenize import word_tokenize, sent_tokenize


def word_count(text: str) -> int:
    """Number of alphabetic tokens."""
    tokens = word_tokenize(text)
    return len([t for t in tokens if t.isalpha()])


def avg_sentence_length(text: str) -> float:
    """Mean tokens per sentence. Tokens are NLTK word tokens, so punctuation marks count."""
    sentences = sent_tokenize(text)
    if not sentences:
        return 0.0
    return sum(len(word_tokenize(s)) for s in sentences) / len(sentences)


def num_complex_sentences(text: str, threshold: int = 15) -> int:
    """Number of sentences with more than `threshold` tokens (punctuation marks count)."""
    return sum(len(word_tokenize(s)) > threshold for s in sent_tokenize(text))
