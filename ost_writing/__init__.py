"""Toolkit for extracting linguistic features from written texts.

    from ost_writing import FeatureExtractor
    features = FeatureExtractor().extract("Sample text here.")
"""

from .extractor import FeatureExtractor

__version__ = "0.1.0"
__all__ = ["FeatureExtractor"]
