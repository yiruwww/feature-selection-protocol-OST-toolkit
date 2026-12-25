# Reproducibility

Maps each analysis script to the manuscript Table/Figure it reproduces, states
the selection rule used everywhere, pins package versions, and records the
de-identification note for the shared data.

All scripts live in `analysis/` and are run with `python3` from that directory:

```bash
cd analysis
python3 feature_selection.py    # Full model + group models (console)
python3 correlation_tables.py   # Table 2 + Table S1
python3 tool_comparison.py      # Table 5
python3 group_analysis.py       # Table 6 + Figure 3
python3 method_comparison.py    # Tables 3 and 4
python3 strategy_comparison.py  # Table S2
python3 make_figure1.py         # Figure 1 (protocol flowchart)
python3 make_figure2.py         # Figure 2
python3 c1_robustness.py        # Table 5 mechanics-free column + Section 3.5 ablation
python3 c1_paired_bootstrap.py  # Paired difference CIs (manuscript 3.5)
python3 c2_nested_cv.py         # Nested CV column of Table 5 (about 2 minutes)
python3 symmetric_nested_cv.py  # Nested R² column of Table 4 (under a minute)
python3 stability_sensitivity.py  # Section 3.4 threshold sensitivity
python3 residual_diagnostics.py # Section 3.4 residual diagnostics
python3 length_sensitivity.py   # Section 3.4 and Supplement S4, Table S3 (about 30 seconds)
python3 union_pool.py           # Section 3.5, pooled specialized tools (about 30 seconds)
```

`sh run_all.sh` from the repository root runs these sixteen scripts in this
order and saves each script's console output to `logs/<script>.log`.

## Script to Table / Figure map

| Script | Produces | Target result |
|--------|----------|---------------|
| `feature_selection.py` | Full model + group models (console) | Full: 13 feat, R²=.511, Adj=.421; Native: 5 feat, R²=.573, Adj=.521; Non-native: 4 feat, R²=.314, Adj=.231 |
| `correlation_tables.py` | Table 2 + Table S1 (Pearson r of the 30 OST features with the WQS total and the six dimension scores) | 10 of 30 features significant for the total; error count r = −.529, p < .001; sentence-type diversity −.349; syllable variance .331; Table S1 error count with Sentences/Punctuation/Spelling/Total −.43/−.51/−.64/−.53 |
| `tool_comparison.py` | Table 5, in-sample columns (five tools) | OST 13/.511/.421; T.E.R.A. 5/.162/.109; Coh-Metrix 5/.150/.096; L2SCA 7/.104/.022; LCA 4/.085/.039 (n = 85 for every tool) |
| `group_analysis.py` | Table 6 + Figure 3 | Native 5/.573/.521, stability 99.2/99.4/91.1/89.6/78.6%, bootstrap R² 95% CI [.314, .800]; Non-native 4/.314/.231, stability 99.1/95.4/93.6/88.8%, CI [.164, .581]. Also prints the full-model bootstrap it draws first (CI [.425, .707]) |
| `method_comparison.py` | Table 3 + Table 4 | T3: hierarchical R²/Adj/ΔR²/ΔF/p, Belsley condition index 11.3→89.0. T4: Manual 11/.501/.426; Stepwise 4/.464/.438; Pure-EN 27/.541/.323; Hybrid 13/.511/.421; max VIF 13.0/1.2/>100/4.1 |
| `strategy_comparison.py` | Table S2 | Winner = Top-15 → VIF<10 (13 feat entering, 11 nonzero, Adj=.421) |
| `make_figure1.py` | Figure 1 | The protocol flowchart |
| `make_figure2.py` | Figure 2 | Full 13-feature coefficients + bootstrap stability (80% line); 8 features ≥80% stable |
| `c1_robustness.py` | Table 5 mechanics-free column; Section 3.5 ablation | Full vs mechanics-free criterion, five tools: OST .421/.363; T.E.R.A. .109/.164; Coh-Metrix .096/.350; LCA .039/.148; L2SCA .022/.108. Ablation: OST without error_count .197 (full), .363 (mechanics-free). r(error, mechanics) = −.66; r(error, mechanics-free sum) = −.21 |
| `c1_paired_bootstrap.py` | Paired difference CIs (manuscript 3.5) | Full criterion OST−T.E.R.A. +.312, 95% CI [+.176, +.495]; mechanics-free OST−Coh-Metrix +.013, 95% CI [−.149, +.167]. Conditional on the selected models |
| `c2_nested_cv.py` | Nested CV column of Table 5 | 10-fold × 10-repeat, full protocol re-run per training fold: OST .267 ± .038 (top-15 re-selected 59/100 folds, median 13 features); T.E.R.A. .045 ± .022; Coh-Metrix −.109; LCA −.137 ± .045; L2SCA −.053 |
| `symmetric_nested_cv.py` | Nested R² column of Table 4 | 10-fold × 10-repeat, same folds for all four approaches, the 11 manual predictors held fixed and automated selection and tuning repeated within each training fold: Manual .314 ± .037; Stepwise .234 ± .058; Pure-EN .253 ± .050; Hybrid .267 ± .038 |
| `stability_sensitivity.py` | Section 3.4 threshold sensitivity; sign consistency and 95% percentile intervals (full, native, non-native) | Stable features across \|β\| > .025/.05/.10 × 70/80/90% range from 3 to 13 (8 at .05/80%); also re-prints [.425, .707], the Table 6 stability column and its CIs |
| `residual_diagnostics.py` | Section 3.4 residual diagnostics of the 13-feature model | Shapiro–Wilk W = 0.976, p = .111; Breusch–Pagan χ²(13) = 13.78, p = .390; no standardized residual > 3; largest Cook's distance 0.09 (OLS refit) |
| `length_sensitivity.py` | Section 3.4 sensitivity sentence; Supplement S4 and Table S3 (seven counts per 100 words) | Table S3 correlations (error count −.53/−.57/.19/−.00); per-100 model 5 feat, Adj = .420, error β −0.90; nested .278 ± .028 |
| `union_pool.py` | Section 3.5, pooled specialized tools | T.E.R.A. 7 + Coh-Metrix 63 + L2SCA 23 + LCA 34 = 127 indices: 9 entering (T.E.R.A. 3, Coh-Metrix 4, L2SCA 2, LCA 0), R² = .250, Adj = .160; nested −.110 ± .041; mechanics-free Adj = .334 |

Figures are written to `docs/figures/` as 500-dpi PNG and vector PDF, in
black-and-white (solid bar = positive association, hatched bar = negative).

## Selection rule (identical everywhere)

For every model (full, groups, and each tool):

1. Rank the feature pool by |Pearson r| with `Writing_Quality_Sum_Score` (WQS).
2. For each `k` in the screening grid {5, 10, 15, 20, 25} (each capped at the
   pool's feature count), take the top-`k` features.
3. Apply iterative VIF < 10 removal (drop the highest-VIF feature until all
   remaining features have VIF < 10).
4. Standardize the entering features and fit
   `ElasticNetCV(l1_ratio=[.1,.3,.5,.7,.9], alphas=np.logspace(-3,1,30), cv=10,
   max_iter=5000, random_state=42)`.
5. Select the configuration with the highest Adjusted R² whose features all
   have VIF < 10; break ties by fewer features entering.

Complete-case analysis is performed per pool (`dropna` on the pool), so `n` is
fixed within a model. `np.random.seed(42)` is set at the top of every script that draws random numbers.

Adjusted R² = 1 − (1 − R²)(n − 1)/(n − p − 1), with p = features entering the
model. Exception: the Pure elastic net row of Table 4 uses p = 27, the number of
features the penalized fit did not zero out, giving Adj R² = .323; Table S2's
all-30-features row reports the same fit under the entering-count convention
(p = 30, Adj R² = .285).

Bootstrap validation (1,000 resamples, `seed=42`): selection stability with
threshold |β| > 0.05 and a bootstrap R² 95% CI. `method_comparison.py` and
`strategy_comparison.py` additionally print 10-fold cross-validated R² values;
the manuscript reports nested cross-validation as its out-of-sample estimate
(`symmetric_nested_cv.py` for Table 4, `c2_nested_cv.py` for Table 5).

## One implementation for reuse

`analysis/protocol.py` runs the same steps on any table of texts or features
(`docs/PROTOCOL.md`). The scripts above reproduce the paper's tables and are kept
as they were run. `tests/test_protocol.py` checks that `protocol.py` gives the
same full model, group models and tool models:

```bash
python3 -m pytest tests
```

## Robustness and validation scripts

`c1_robustness.py` re-runs the protocol (a) without the error-count feature and
(b) against a mechanics-free criterion (Content + Structure + Vocabulary sum),
for all five tools. `c1_paired_bootstrap.py` refits the two selected models of
each comparison on the same 1,000 resamples and reports the 95% interval of the
adjusted-R² difference; estimates are conditional on the selected feature sets
and tuned penalties. `c2_nested_cv.py` estimates out-of-sample performance with
nested cross-validation (RepeatedKFold 10 × 10, seed 42): the entire protocol —
ranking, VIF filtering, tuning, and configuration choice — is repeated within
each outer training fold, scaling is fit on training folds only, and the ten
out-of-fold prediction vectors of each repeat are pooled into one R². The
in-sample values describe this sample; the nested column carries the
generalization estimate.

## Package versions

| Package | Version |
|---------|---------|
| python | 3.13.7 |
| scikit-learn | 1.8.0 |
| numpy | 2.4.2 |
| pandas | 3.0.0 |
| scipy | 1.17.0 |
| statsmodels | 0.14.6 |

Random seed = 42 (NumPy global seed and `ElasticNetCV(random_state=42)`). The
reported numbers are deterministic across repeated runs. Older library builds may
show minor drift; the values above are reproduced with these versions.

## Environment

`requirements-lock.txt` pins every package of the environment in which all
scripts and the tests were run, including dependencies, the spaCy model and
pytest (Python 3.13.7; `pip install -r requirements-lock.txt`). The pinned
numpy, pandas, scipy and scikit-learn releases need Python 3.11 or later. The analysis scripts
need only the packages under "Package versions" and matplotlib 3.10.8. The
components below are used by the extractor alone.

| Component | Version |
|-----------|---------|
| spaCy | 3.8.14 |
| spaCy model | en_core_web_sm 3.8.0 (the only model release compatible with spaCy 3.8.x) |
| NLTK | 3.9.2, with WordNet 3.0 |
| language_tool_python | 3.4.0 |
| textstat | 0.7.8 |
| LanguageTool | 6.8 (the release that language_tool_python 3.4.0 downloads and runs as a local server) |
| Java | 18.0.1.1 (LanguageTool 6.6 and later require Java 17 or later) |

The feature tables under `data/` were extracted earlier, with NLTK 3.9.1, spaCy
3.8.2 (en_core_web_sm 3.8.0), and language_tool_python with a LanguageTool 6.x
engine, as the manuscript reports. Run on the original essays, which are not
shared, the extractor in this repository returns the released value of 18 of
the 20 features for all 85 essays. `error_count` agrees for 78 essays; it
depends on the LanguageTool release, and the release used for the extraction
was not recorded. `context_sensitive_count` agrees for 64 essays (r = .98 with
the released column). `syllable_variance` needs textstat 0.7.8, whose syllable
counts later versions changed. `tests/test_extractor_matches_dataset.py`
repeats this check for anyone who holds the essays.

## Seeds and splits

- **Bootstrap.** Each script calls `np.random.seed(42)` once at the top and
  draws its resamples in sequence with `np.random.choice(n, n, replace=True)`,
  1,000 per model. Every `ElasticNet` fit also takes one draw from the same
  global stream (scikit-learn seeds coordinate descent from it when
  `random_state` is not set), so the order of fits matters. `group_analysis.py`
  and `stability_sensitivity.py` follow the order of the reported run: the full
  model first, then the native model, then the non-native model, each bootstrap
  beginning with one refit on all rows. `protocol.py` reseeds for each table, so
  run on a single group it gives stability values close to, but not identical
  with, Table 6.
- **Nested cross-validation** (`c2_nested_cv.py`, `symmetric_nested_cv.py`,
  `length_sensitivity.py`, `union_pool.py`). Outer folds come from
  `RepeatedKFold(n_splits=10, n_repeats=10, random_state=42)`, applied to the
  complete cases of each tool's pool.
- **Inner tuning folds.** `ElasticNetCV(cv=10)` splits without shuffling, so its
  ten folds are consecutive blocks of rows in file order (for a group model or
  an outer training fold, the rows of that subset in file order). No seed enters
  this split; `random_state=42` leaves it unchanged. Results therefore depend on
  row order, and the released CSVs must be kept in their original order.
- **Printed 10-fold values.** The plain 10-fold cross-validated R² values on the
  console use the same unshuffled consecutive folds.
- **Spread across repeats.** The SD of a nested R² over its ten repeats uses
  `np.std` (denominator n, not n − 1).
- **Standardization.** z-scores use the population SD (`StandardScaler`,
  ddof = 0).

## Data and de-identification note

Three CSVs under `data/` drive the analyses:

- `Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv` — the OST feature dataset
  (85 essays) used for the full model and Figure 2, Tables 2, 3, 4 and 6,
  Figure 3, Tables S1–S3, and the Section 3.4 analyses.
- `tool_comparison_dataset.csv` — a de-identified 85 × 160 feature matrix
  (`participant_id`, `Primary_Language`, `Writing_Quality_Sum_Score`, plus the raw
  NLTK/T.E.R.A./LCA/L2SCA/Coh-Metrix feature columns) used for Table 5. The 34
  LCA columns were computed locally with the modified LCA code of Spring and
  Johnson (2022), spaCy counts.
- `c1_robustness_dataset.csv` — the same five-tool matrix plus the six reversed
  WQS dimension scores and the total (85 × 165, numeric only), used by
  `c1_robustness.py`, `c1_paired_bootstrap.py`, `c2_nested_cv.py`, and
  `union_pool.py`.

The merged dataset with raw essay text and participant demographics is not shared.
The distributed feature matrices contain no essay text, no filenames, and no
demographic fields (no gender, race, ethnicity, age, or language-history
variables) — only numeric feature values, the quality scores, a de-identified
participant number, and a native/non-native group indicator. No essay text is shared; `examples/example_usage.py` runs the extractor on three
short texts written for the example.
