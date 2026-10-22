#!/usr/bin/env python
"""
Example usage of OST Writing Assessment Toolkit.

This script demonstrates:
    1. Single text feature extraction
    2. Batch extraction into a DataFrame
    3. Extraction without the column prefix

The three texts below were written for this example; they are not from the
study's data. A table with the columns text_id, text and score is the input
that analysis/protocol.py takes with --data (see docs/PROTOCOL.md).
"""

import pandas as pd

from ost_writing import FeatureExtractor

TEXTS = {
    "demo_1": (
        "One valuable experience in college was working at the library front desk. "
        "At first I was nervous about answering questions, but i learned to ask for "
        "help when I did not know the answer. Now I feel more confident talking to "
        "people I dont know."
    ),
    "demo_2": (
        "During my second year I joined a study group for statistics. We met every "
        "week and explained problems to each other. Explaining a problem out loud "
        "showed me what I had not understood yet, and my grades improved by the end "
        "of the semester."
    ),
    "demo_3": (
        "The most valuable experience was a summer job outside of school. I had to "
        "manage my time between work and an online class, which was harder then I "
        "expected. It taught me to plan my week ahead and to keep small promises to "
        "myself."
    ),
}


def main():
    extractor = FeatureExtractor(prefix="OST_")

    print("=" * 60)
    print("Example 1: Single Text Feature Extraction")
    print("=" * 60)

    features = extractor.extract(TEXTS["demo_1"])
    print("\nExtracted features (showing first 5):")
    for key, value in list(features.items())[:5]:
        print(f"  {key}: {value}")

    print("\n" + "=" * 60)
    print("Example 2: Batch Extraction")
    print("=" * 60)

    table = pd.DataFrame({"text_id": list(TEXTS), "text": list(TEXTS.values())})
    df = extractor.extract_batch(table["text"].tolist(), show_progress=True)
    df.insert(0, "text_id", table["text_id"])
    print("\nFeature summary (first 5 features):")
    print(df[["text_id"] + list(df.columns[1:6])].to_string(index=False))

    print("\n" + "=" * 60)
    print("Example 3: Extraction Without Prefix")
    print("=" * 60)

    features_simple = FeatureExtractor(prefix="").extract(TEXTS["demo_1"])
    print("\nFeature names without prefix:")
    print(list(features_simple.keys())[:5], "...")


if __name__ == "__main__":
    main()
