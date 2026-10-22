"""Feature functions, one module per category. Each takes a text and returns a number."""

from .surface import word_count, avg_sentence_length, num_complex_sentences
from .lexical import lexical_diversity, vocabulary_sophistication, polysemy_word, word_concreteness
from .syntactic import sentence_type_diversity, syntactic_simplicity, information_density
from .accuracy import error_count, context_sensitive_count
from .readability import flesch_kincaid_grade_level, text_ease
from .cohesion import referential_cohesion, deep_cohesion
from .variability import word_length_variance, syllable_variance
from .clausal import num_t_units, mean_length_t_unit, dependent_clauses_per_t_unit

__all__ = [
    "word_count", "avg_sentence_length", "num_complex_sentences",
    "lexical_diversity", "vocabulary_sophistication", "polysemy_word",
    "sentence_type_diversity", "syntactic_simplicity", "information_density",
    "error_count", "context_sensitive_count",
    "flesch_kincaid_grade_level", "text_ease",
    "referential_cohesion", "deep_cohesion",
    "word_length_variance", "syllable_variance",
    "num_t_units", "mean_length_t_unit", "dependent_clauses_per_t_unit",
    "word_concreteness",
]
