"""The extractor must reproduce the released feature values from the essays they were computed on.

The essays are not shared, so this test is skipped unless OST_ESSAYS points to a CSV with the
columns participant_id and content:

    OST_ESSAYS=/path/to/essays.csv python3 -m pytest tests/test_extractor_matches_dataset.py
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from ost_writing import FeatureExtractor  # noqa: E402

ESSAYS = os.environ.get("OST_ESSAYS")
pytestmark = pytest.mark.skipif(not ESSAYS, reason="needs the original essays (OST_ESSAYS)")

# Essays (of 85) on which a feature is known to reproduce when it is not all of them.
# error_count depends on the LanguageTool release; for context_sensitive_count the cause is not known.
PARTLY = {"OST_error_count": 78, "OST_context_sensitive_count": 64}


def test_extractor_reproduces_the_released_features():
    released = pd.read_csv(ROOT / "data" / "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
    essays = pd.read_csv(ESSAYS).merge(released, left_on="participant_id", right_on="P#")
    extracted = FeatureExtractor().extract_batch(essays["content"].tolist(), show_progress=False)
    same = {f: int(np.isclose(extracted[f], essays[f], atol=1e-6).sum()) for f in extracted.columns}
    short = {f: n for f, n in same.items() if n < PARTLY.get(f, len(essays))}
    assert not short, f"essays reproduced, of {len(essays)}: {short}"
