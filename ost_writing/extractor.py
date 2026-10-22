"""FEATURES maps each feature name to the function that computes it.
FeatureExtractor applies them to one text or to many.
"""

from typing import Callable, Dict, List, Union
import pandas as pd
from tqdm import tqdm

from .utils.nlp_setup import ensure_nltk_data, get_nlp
from .features import (
    word_count, avg_sentence_length, num_complex_sentences,
    lexical_diversity, vocabulary_sophistication, polysemy_word,
    sentence_type_diversity, syntactic_simplicity, information_density,
    error_count, context_sensitive_count,
    flesch_kincaid_grade_level, text_ease,
    referential_cohesion, deep_cohesion,
    word_length_variance, syllable_variance,
    num_t_units, mean_length_t_unit, dependent_clauses_per_t_unit,
)


# name -> function of the text. Pass your own dict to FeatureExtractor to add, drop or replace features.
FEATURES = {
    "word_count": word_count,
    "avg_sentence_length": avg_sentence_length,
    "num_complex_sentences": num_complex_sentences,
    "lexical_diversity": lexical_diversity,
    "vocabulary_sophistication": vocabulary_sophistication,
    "polysemy_word": polysemy_word,
    "sentence_type_diversity": sentence_type_diversity,
    "syntactic_simplicity": syntactic_simplicity,
    "information_density": information_density,
    "error_count": error_count,
    "context_sensitive_count": context_sensitive_count,   # computed with WordNet; reported as a lexical feature
    "flesch_kincaid_grade_level": flesch_kincaid_grade_level,
    "text_ease": text_ease,
    "referential_cohesion": referential_cohesion,
    "deep_cohesion": deep_cohesion,
    "word_length_variance": word_length_variance,
    "syllable_variance": syllable_variance,
    "num_t_units": num_t_units,
    "mean_length_t_unit": mean_length_t_unit,
    "dependent_clauses_per_t_unit": dependent_clauses_per_t_unit,
}


class FeatureExtractor:
    """Extract linguistic features from texts: by default the 20 in FEATURES.

        extractor = FeatureExtractor()
        features = extractor.extract("Sample text here.")
        table = extractor.extract_batch(["Text 1", "Text 2"])
        mine = FeatureExtractor(features={**FEATURES, "n_commas": lambda text: text.count(",")})
    """

    FEATURE_NAMES = list(FEATURES)

    def __init__(self, prefix: str = "OST_", features: Dict[str, Callable[[str], Union[int, float]]] = None):
        """prefix is put before each feature name in the output ("" for none).
        features maps feature names to functions of the text (default: FEATURES).
        """
        self.prefix = prefix
        self.features = dict(features or FEATURES)
        ensure_nltk_data()
        get_nlp()

    def extract(self, text: str) -> Dict[str, Union[int, float]]:
        """Feature name -> value for one text; all 0 for an empty text."""
        if not text or not isinstance(text, str):
            return {f"{self.prefix}{name}": 0 for name in self.features}
        return {f"{self.prefix}{name}": feature(text) for name, feature in self.features.items()}

    def extract_batch(
        self, 
        texts: List[str], 
        show_progress: bool = True
    ) -> pd.DataFrame:
        """One row of features per text, as a DataFrame."""
        iterator = tqdm(texts, desc="Extracting features") if show_progress else texts
        results = [self.extract(text) for text in iterator]
        return pd.DataFrame(results)
    
    def extract_from_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str,
        show_progress: bool = True
    ) -> pd.DataFrame:
        """The DataFrame with one feature column added per feature, computed from `text_column`."""
        texts = df[text_column].tolist()
        features_df = self.extract_batch(texts, show_progress)
        return pd.concat([df.reset_index(drop=True), features_df], axis=1)
