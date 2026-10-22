# Data

## Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv

Pre-extracted linguistic features for 85 college student writing samples.

### Variables

- `P#`: Participant ID
- `Primary_Language`: 0 = Native English, 1 = Non-native English
- `Writing_Quality_Sum_Score`: Human-rated quality (WQS-HE), range 10.6–21.6
- `Content_Reversed` … `Spelling_Reversed`: the six WQS-HE dimension scores (reversed so that higher is better)
- `OST_*`: Open-source toolkit features (30 variables)
- `TERA_*`: T.E.R.A. features (7 variables)
- `SCA_*`: Syntactic Complexity Analyzer features (23 variables)

### Sample Distribution

| Group | n | Mean (SD) |
|-------|---|-----------|
| Native | 47 | 18.09 (2.19) |
| Non-native | 38 | 16.77 (1.79) |
| Total | 85 | 17.50 (2.12) |

### Writing Task

Prompt: "Describe a valuable experience you have had during your college career."  
Time limit: 5 minutes  
Assessment: Writing Quality Scale for Higher Education (WQS-HE; Stuart & Barnett, 2024)

## tool_comparison_dataset.csv

De-identified feature matrix (85 rows x 160 columns) used by `analysis/tool_comparison.py`
to reproduce Table 5. Columns: `participant_id`, `Primary_Language`,
`Writing_Quality_Sum_Score`, and the raw feature columns for all five tools
(`NLTK_*` = OST, `TERA_*`, `LCA_*`, `SCA_*` = L2SCA, and the Coh-Metrix index
families `DES*`, `PC*`, `LD*`, `CN*`, `SM*`, `SYN*`, `DR*`; 63 columns).
The 34 `LCA_*` columns were computed locally with the modified LCA code of
Spring & Johnson (2022), spaCy counts; all 85 rows are complete.

The matrix contains no raw essay text, no filenames, and no demographic fields
(no gender, race, ethnicity, age, or language-history variables) — only numeric
feature values, the quality scores, a de-identified participant number, and a
group indicator. `TERA_Narrativity` is complete here; in
`Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv` it is missing for one row
(P# 9), so a T.E.R.A. model fitted on that file uses 84 rows.

## c1_robustness_dataset.csv

The same five-tool matrix extended with the six reversed WQS dimension scores
(`Content_Reversed` … `Spelling_Reversed`) and the total (85 rows x 165 columns,
numeric only; `id` = participant index). Used by `analysis/c1_robustness.py`,
`analysis/c1_paired_bootstrap.py`, `analysis/c2_nested_cv.py`, and
`analysis/union_pool.py` for the mechanics-free column of Table 5, the paired
difference intervals, the nested cross-validation column of Table 5, and the
pooled-tools result in Section 3.5. Same de-identification scope as
above.
