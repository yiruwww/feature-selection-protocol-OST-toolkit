"""analysis/protocol.py must reproduce the numbers reported in the paper, and cope with messy tables."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
from protocol import bootstrap, clean, nested_cv, select  # noqa: E402

OUTCOME = "Writing_Quality_Sum_Score"
OST_TABLE = ROOT / "data" / "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv"
COH_METRIX = ("DES", "PCN", "PCR", "PC", "CN", "SM", "SYN", "DR", "CO", "REF", "LD")


@pytest.fixture(scope="module")
def ost():
    df = pd.read_csv(OST_TABLE)
    features = [c for c in df.columns if c.startswith("OST_")]
    return df, features, select(df, features, OUTCOME)


def chosen(table, features):
    """Features entering, R2 and adjusted R2 of the chosen model."""
    best = select(*clean(table, features, OUTCOME), OUTCOME)[2]
    return len(best["features"]), round(best["r2"], 3), round(best["adj_r2"], 3)


def cli(*args):
    return subprocess.run([sys.executable, ROOT / "analysis" / "protocol.py", *map(str, args)],
                          capture_output=True, text=True)


def test_fit_at_each_k(ost):
    _, _, (_, fits, _) = ost
    assert {f["k"]: len(f["features"]) for f in fits} == {5: 4, 10: 8, 15: 13, 20: 17, 25: 21}
    assert {f["k"]: round(f["adj_r2"], 3) for f in fits} == {5: .366, 10: .330, 15: .421, 20: .372, 25: .365}


def test_chosen_model(ost):
    _, _, (r, _, best) = ost
    beta = dict(zip(best["features"], best["enet"].coef_))
    assert best["k"] == 15 and round(best["r2"], 3) == .511
    assert r.index[0] == "OST_error_count" and round(r.iloc[0], 3) == -.529
    assert round(beta["OST_error_count"], 3) == -.898
    assert sorted(f for f, b in beta.items() if b == 0) == ["OST_dependent_clauses_per_t_unit",
                                                             "OST_word_length_variance"]


def test_bootstrap(ost):
    df, _, (_, _, best) = ost
    np.random.seed(42)
    share, interval = bootstrap(best, df[OUTCOME])
    assert (share >= .8).sum() == 8
    assert [round(x, 3) for x in interval] == [.425, .707]


def test_nested_cv(ost):
    df, features, _ = ost
    r2, chosen_k = nested_cv(df, features, OUTCOME)
    assert (round(r2.mean(), 3), round(r2.std(), 3)) == (.267, .038)
    assert chosen_k[15] == 59


def test_group_models(ost):
    """Table 6: the same steps within each language group."""
    df, features, _ = ost
    assert chosen(df[df["Primary_Language"] == 0], features) == (5, .573, .521)
    assert chosen(df[df["Primary_Language"] == 1], features) == (4, .314, .231)


@pytest.mark.parametrize("starts_with, expected", [
    ("NLTK", (13, .511, .421)),
    ("TERA_", (5, .162, .109)),
    (COH_METRIX, (5, .150, .096)),
    ("SCA_", (7, .104, .022)),
    ("LCA_", (4, .085, .039)),
])
def test_tool_comparison(starts_with, expected):
    """Table 5: the same steps on each tool's feature set."""
    df = pd.read_csv(ROOT / "data" / "tool_comparison_dataset.csv")
    assert chosen(df, [c for c in df.columns if c.startswith(starts_with)]) == expected


def test_messy_table(tmp_path):
    """Gaps, a column that never varies, fewer features than the grid, and a file saved by Excel."""
    df = pd.read_csv(OST_TABLE)
    keep = [c for c in df.columns if c.startswith("OST_")][:12]
    df = df[keep + [OUTCOME]].assign(OST_constant=1.0)
    df.loc[[3, 40], keep[0]] = np.nan
    df.to_csv(tmp_path / "table.csv", index=False, encoding="utf-8-sig")
    done = cli("--features", tmp_path / "table.csv", "--outcome", OUTCOME, "--out", tmp_path)
    assert done.returncode == 0, done.stderr
    assert "83 texts, 12 features (2 incomplete rows and 1 constant columns dropped)" in done.stdout
    assert pd.read_csv(tmp_path / "grid.csv")["k"].tolist() == [5, 10, 12]
    assert (tmp_path / "report.txt").read_text().strip() == done.stdout.strip()


def test_ten_texts_run_to_the_end(tmp_path):
    """With ten texts the nested folds hold nine."""
    pd.read_csv(OST_TABLE).head(10).to_csv(tmp_path / "ten.csv", index=False)
    done = cli("--features", tmp_path / "ten.csv", "--outcome", OUTCOME, "--out", tmp_path)
    assert done.returncode == 0, done.stderr
    assert "out-of-sample R2" in done.stdout


def test_too_few_texts(tmp_path):
    pd.read_csv(OST_TABLE).head(9).to_csv(tmp_path / "nine.csv", index=False)
    done = cli("--features", tmp_path / "nine.csv", "--outcome", OUTCOME, "--out", tmp_path)
    assert "at least 10 complete texts" in done.stderr


def test_data_table_without_a_text_column(tmp_path):
    pd.DataFrame({"text_id": ["a"], "essay": ["words"], "score": [3]}).to_csv(tmp_path / "data.csv", index=False)
    done = cli("--data", tmp_path / "data.csv", "--out", tmp_path)
    assert "Not found: text" in done.stderr


def test_two_copies_of_one_feature():
    """Nothing can be fitted when VIF removal leaves a single feature at every k."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=40)
    table = pd.DataFrame({"OST_a": x, "OST_b": x + rng.normal(scale=1e-3, size=40), "score": x + rng.normal(size=40)})
    with pytest.raises(ValueError):
        select(table, ["OST_a", "OST_b"], "score")
