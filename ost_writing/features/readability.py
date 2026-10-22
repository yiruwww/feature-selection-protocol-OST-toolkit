"""Readability features: Flesch-Kincaid grade level and a composite text-ease score."""

from nltk.tokenize import word_tokenize, sent_tokenize

from ..utils.text_processing import count_syllables


def flesch_kincaid_grade_level(text: str) -> float:
    """0.39 x words per sentence + 11.8 x syllables per word - 15.59, not below 0."""
    sentences = sent_tokenize(text)
    words = [t for t in word_tokenize(text) if t.isalpha()]
    
    if not sentences or not words:
        return 0.0
    
    word_count = len(words)
    sentence_count = len(sentences)
    syllable_count = sum(count_syllables(w) for w in words)
    
    grade = (0.39 * (word_count / sentence_count) + 
             11.8 * (syllable_count / word_count) - 15.59)
    
    return max(0.0, grade)


def text_ease(text: str) -> float:
    """Weighted sum of grade-level ease (.25), syntactic simplicity (.25), word concreteness (.20),
    referential cohesion (.15) and deep cohesion (.15).

    Grade-level ease is 1 at grade 3 or below and falls to 0 at grade 18.
    """
    from .syntactic import syntactic_simplicity
    from .cohesion import referential_cohesion, deep_cohesion
    from .lexical import word_concreteness
    
    fk_grade = flesch_kincaid_grade_level(text)
    grade_ease = 1.0 - min(1.0, max(0.0, (fk_grade - 3) / 15.0))
    
    synt_simp = syntactic_simplicity(text)
    ref_coh = referential_cohesion(text)
    deep_coh = deep_cohesion(text)
    
    word_concrete = word_concreteness(text)
    
    weights = [0.25, 0.25, 0.20, 0.15, 0.15]
    components = [grade_ease, synt_simp, word_concrete, ref_coh, deep_coh]
    
    return sum(w * c for w, c in zip(weights, components))
