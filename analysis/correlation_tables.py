"""Correlations of the 30 OST features with the WQS-HE scores (Table 2, Table S1).

Also writes the unrounded values to correlation_tables.csv.

    python3 correlation_tables.py
"""
import os

import pandas as pd
from scipy.stats import pearsonr

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv")
TARGET = "Writing_Quality_Sum_Score"
DIMENSIONS = ["Content", "Structure", "Vocabulary", "Sentences", "Punctuation", "Spelling"]

# (Table S1 heading, Table 2 category, [(column, label)]) in the order of Table S1
MODULES = [
    ("Surface", "Surface", [
        ("word_count", "Word Count"),
        ("avg_sentence_length", "Average Sentence Length"),
        ("num_complex_sentences", "Complex Sentences"),
    ]),
    ("Lexical", "Lexical", [
        ("vocabulary_sophistication", "WordNet Senses per Content Word"),
        ("lexical_diversity", "Lexical Diversity"),
        ("polysemy_word", "Polysemy Word Count"),
        ("context_sensitive_count", "WordNet Form–Lemma Mismatches"),
        ("word_concreteness", "Word Concreteness"),
        ("bigram_count", "Bigram Count"),
        ("bigram_diversity", "Bigram Diversity"),
    ]),
    ("Word-form variability", "Variability", [
        ("word_length_variance", "Word Length Variance"),
        ("syllable_variance", "Syllable Variance"),
    ]),
    ("Syntactic", "Syntactic", [
        ("sentence_type_diversity", "Sentence Type Diversity"),
        ("adj_noun_pairs", "Adjective-Noun Pairs"),
        ("syntactic_simplicity", "Syntactic Simplicity"),
        ("information_density", "Information Density"),
    ]),
    ("Clausal", "Clausal", [
        ("num_t_units", "Number of T-units"),
        ("t_units_per_sentence", "T-units per Sentence"),
        ("mean_length_t_unit", "Mean Length of T-unit"),
        ("dependent_clauses_per_t_unit", "Dependent Clauses per T-unit"),
    ]),
    ("Readability", "Readability", [
        ("flesch_kincaid_grade_level", "Flesch-Kincaid Grade Level"),
        ("text_ease", "Text Ease"),
    ]),
    ("Cohesion / discourse", "Cohesion", [
        ("referential_cohesion", "Referential Cohesion"),
        ("deep_cohesion", "Deep Cohesion"),
        ("narrativity_score", "Narrativity"),
        ("argumentative_indicators", "Argumentative Indicators"),
        ("argumentation_completeness", "Argumentation Completeness"),
        ("argumentation_balance", "Argumentation Balance"),
        ("argumentation_score", "Argumentation Score"),
    ]),
    ("Accuracy", "Accuracy", [
        ("error_count", "Error Count"),
    ]),
]


def stars(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def num(x, digits):
    return f"{x:.{digits}f}".replace("0.", ".", 1)


def pval(p):
    return "<.001" if p < .001 else num(p, 3)


df = pd.read_csv(DATA)
criteria = [(d, f"{d}_Reversed") for d in DIMENSIONS] + [("WQS Total", TARGET)]

rows = []
for heading, category, features in MODULES:
    for col, label in features:
        row = {"feature": "OST_" + col, "label": label, "module": heading, "category": category}
        for name, crit in criteria:
            r, p = pearsonr(df["OST_" + col], df[crit])
            row[f"r_{name}"], row[f"p_{name}"] = r, p
        rows.append(row)
table = pd.DataFrame(rows)
assert len(table) == 30 and len(df) == 85

total_r, total_p = table["r_WQS Total"], table["p_WQS Total"]
print(f"N = {len(df)}. Features with p < .05 for the total score: "
      f"{(total_p < .05).sum()} of {len(table)}")

top = table.loc[total_r.abs().sort_values(ascending=False).index[:15]]
groups = [
    ("Significant Negative Correlations", top[(top["p_WQS Total"] < .05) & (top["r_WQS Total"] < 0)], True),
    ("Significant Positive Correlations", top[(top["p_WQS Total"] < .05) & (top["r_WQS Total"] > 0)], False),
    ("Non-significant Correlations", top[top["p_WQS Total"] >= .05], False),
]
print("\nTable 2. Correlations with the WQS-HE total score (15 largest |r|)")
print(f"  {'Variable':<30} {'Category':<12} {'r':>9} {'p':>6}")
for title, part, ascending in groups:
    print(f"  {title}")
    for _, row in part.sort_values("r_WQS Total", ascending=ascending).iterrows():
        r, p = row["r_WQS Total"], row["p_WQS Total"]
        print(f"  {row['label']:<30} {row['category']:<12} {num(r, 3) + stars(p):>9} {pval(p):>6}")

names = [name for name, _ in criteria]
print("\nTable S1. Correlations with the WQS dimensions and total")
print(f"  {'Feature':<30}" + "".join(f"{n:>12}" for n in names))
for heading, _, features in MODULES:
    print(f"  {heading}")
    for _, row in table[table["module"] == heading].iterrows():
        cells = [num(row[f"r_{n}"], 2) + stars(row[f"p_{n}"]) for n in names]
        print(f"  {row['label']:<30}" + "".join(f"{c:>12}" for c in cells))

out = os.path.join(HERE, "correlation_tables.csv")
table.to_csv(out, index=False)
print(f"\nSaved {os.path.basename(out)}")
