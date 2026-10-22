# Selection protocol: step-by-step guide

This guide follows the numbered boxes of the protocol figure (Figure 1 of the paper): six steps, then two checks on the chosen model. Steps 3 and 4 are the filtering stage and Step 5 is the regularization stage. `analysis/protocol.py` runs all of them. Each item below names the function that carries out the step and says what you should see for the OST features of the paper (85 essays).

## Run it

```
python3 analysis/protocol.py --data my_texts.csv
python3 analysis/protocol.py --features table.csv --outcome quality --prefix TERA_
python3 analysis/protocol.py --features data/Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv --outcome Writing_Quality_Sum_Score
```

The first line runs Steps 1–6 and both checks on your own texts: a table (`.csv`, or `.xlsx` with openpyxl installed) with the columns `text_id`, `text` and `score`. The second starts at Step 2 with a feature table from any tool. The third reproduces the OST model of the paper. Each run prints one section per step and saves `report.txt`, `grid.csv` (the fit at each *k*), `model.csv` (the chosen model) and, with `--data`, `features.csv` in `results/<date_time>` or in the folder given with `--out`.

## Run it in Google Colab

The protocol also runs in a web browser with Google Colab, without installing anything on your computer. Put the repository folder and your table in the Colab session (or in Google Drive), then run:

```
!apt-get -qq install -y openjdk-17-jre-headless
!pip install -q language-tool-python==3.4.0 textstat==0.7.8
!python analysis/protocol.py --data my_texts.csv
```

The first line installs the Java runtime that the error detector needs; Colab already provides the other packages. `python examples/simulate_example.py` shows the output on made-up data with four features that really drive the score.

## What to change for another study

| To change | Where |
|---|---|
| The texts and scores | the table given to `--data` |
| The outcome column | `--outcome` |
| The feature set | `--features` with `--prefix`, the start of the feature columns' names |
| Which features the toolkit extracts | a name → function table passed to `FeatureExtractor(features=...)`; the default 20 are listed in `ost_writing/extractor.py` |
| The coefficient cut of the bootstrap check | `--beta-cut`, in outcome points. The paper's 0.05 is for a score with *SD* = 2.1; for a score with another spread, scale it (for *SD* = 6, about 0.15) |
| Screening depths, VIF limit, tuning grid, number of resamples and folds, seed | the constants at the top of `analysis/protocol.py` |

## Step 1. Extract features (`extract`)

Each text is taken exactly as written (errors are left uncorrected; they are among the things measured). `FeatureExtractor` in `ost_writing/extractor.py` returns one row per text with 20 feature columns. A feature table from any other tool enters at Step 2. OST: 85 essays, 30 feature columns (`OST_*`: the 20 of the extractor and 10 distributed with the dataset), outcome `Writing_Quality_Sum_Score`.

## Step 2. Clean the feature table (`clean`)

Rows with a missing value and columns that do not vary are dropped. The features are z-scored (the outcome stays in raw score points). The code z-scores where the model is fitted, just before Step 5; the result is the same, because Steps 3 and 4 do not depend on scale.

## Step 3. Screen by correlation (`select`)

The features are ranked by absolute Pearson correlation with the outcome and the top *k* are kept, for each *k* in the grid 5, 10, 15, 20, 25 (a *k* larger than the feature set is set to its size). Steps 3–5 are repeated for each *k*. OST: error count ranks first (*r* = −.529).

## Step 4. Remove collinear features (`drop_collinear`)

The VIF of each screened feature is computed. While any VIF is above 10, the feature with the largest VIF is dropped and the VIFs are recomputed. OST at *k* = 15: two features are dropped (VIF 59.9, then 14.5), leaving 13.

## Step 5. Fit the elastic net (`select`)

The two settings of the elastic net are tuned by 10-fold cross-validation and the model is fitted to the remaining features. `ElasticNetCV` crosses 5 values of `l1_ratio` (the lasso–ridge mix: .1, .3, .5, .7, .9) with 30 values of `alpha` (the penalty strength, log-spaced from 0.001 to 10) and keeps the pair with the lowest mean error. *R*² comes from this fit; adjusted *R*² = 1 − (1 − *R*²)(*n* − 1)/(*n* − *p* − 1), where *p* is the number of features in the fit. OST at *k* = 15: alpha = 0.161, l1_ratio = 0.1, *R*² = .511, adjusted *R*² = .421.

## Step 6. Choose the model (`select`)

Among the *k* whose features all have VIF below 10, the one with the highest adjusted *R*² is kept (ties go to fewer features), and every feature in that fit is reported with its coefficient. A feature whose coefficient shrinks to zero stays in the reported model. OST: *k* = 15 (.421; the other *k* give .366, .330, .372, .365); 13 features, 11 with non-zero coefficients.

## Check: bootstrap stability (`bootstrap`)

The chosen model is refitted in 1,000 resamples of the rows (seed 42) with its features and tuned values held fixed. For each feature, the share of resamples in which its coefficient exceeds the cut in absolute value is reported (coefficients are in score points per 1 *SD* of the feature; the cut is 0.05 unless `--beta-cut` says otherwise). The same refits give a 95% interval for *R*². OST: 8 of 13 features at 80% or more; *R*² interval [.425, .707].

## Check: nested cross-validation (`nested_cv`)

The data are split into 10 folds, 10 times (seed 42). On each training fold Steps 2–6 are repeated, the held-out fold is predicted, and the predictions within a repeat are pooled into one *R*². OST: mean *R*² = .267 (*SD* = .038) over the 10 repeats.

## The scripts behind the paper's tables

The other scripts in `analysis/` produce the tables and figures of the paper and are kept as they were run; `REPRODUCE.md` maps each one to its table or figure. `tests/test_protocol.py` checks that `protocol.py` gives the same full model, group models and tool models.

## If your numbers differ

Three conventions explain most differences from SPSS or R. The z-scores use the population *SD* (*n* in the denominator); with *n* − 1 the OST *R*² prints as .510. The 10 tuning folds are consecutive blocks of rows in file order, not shuffled; shuffled folds move *R*² in the second decimal. *R*² is the in-sample *R*² of the penalized fit; ordinary least squares on the same 13 features gives *R*² = .524 and adjusted *R*² = .437.
