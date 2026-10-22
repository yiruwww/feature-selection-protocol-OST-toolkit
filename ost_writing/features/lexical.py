"""Lexical features: type-token ratio, WordNet sense counts, concreteness."""

from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet

from ..utils.nlp_setup import get_stopwords


def lexical_diversity(text: str) -> float:
    """Type-token ratio of the alphabetic tokens, lower-cased."""
    tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
    if not tokens:
        return 0.0
    return len(set(tokens)) / len(tokens)


def vocabulary_sophistication(text: str) -> float:
    """Mean number of WordNet senses per content word, divided by 10 and capped at 1.

    Content words are alphabetic tokens that are not stop words and have a WordNet entry.
    """
    stop_words = get_stopwords()
    tokens = [t.lower() for t in word_tokenize(text) 
              if t.isalpha() and t.lower() not in stop_words]
    
    if not tokens:
        return 0.0
    
    sense_counts = []
    for token in tokens:
        synsets = wordnet.synsets(token)
        if synsets:
            sense_counts.append(len(synsets))
    
    if not sense_counts:
        return 0.0
    
    avg_senses = sum(sense_counts) / len(sense_counts)
    return min(1.0, avg_senses / 10.0)


def polysemy_word(text: str) -> int:
    """Number of tokens, stop words excluded, that have more than one WordNet sense."""
    stop_words = get_stopwords()
    tokens = [t.lower() for t in word_tokenize(text) 
              if t.isalpha() and t.lower() not in stop_words]
    
    count = 0
    for token in tokens:
        synsets = wordnet.synsets(token)
        if len(synsets) > 1:
            count += 1
    
    return count



CONCRETE_WORDS = {
    "person", "man", "woman", "child", "student", "teacher", "school", "room", "building", "house", "car",
    "book", "paper", "desk", "chair", "table", "door", "window", "phone", "computer", "test", "exam",
}
ABSTRACT_WORDS = {
    "idea", "thought", "theory", "concept", "knowledge", "information", "opinion", "view", "belief", "faith",
    "hope", "courage", "love", "hate", "fear", "anxiety", "confidence", "education", "learning", "understanding",
}


def word_concreteness(text: str) -> float:
    """Share of concrete words among the listed concrete and abstract words; 0.5 if the text has none."""
    tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
    concrete = sum(t in CONCRETE_WORDS for t in tokens)
    abstract = sum(t in ABSTRACT_WORDS for t in tokens)
    return concrete / (concrete + abstract) if concrete + abstract else 0.5
