# OST Writing Assessment Toolkit

Python toolkit for extracting linguistic features from written texts. Uses NLTK, spaCy, and LanguageTool to compute 20 indicators for writing quality research.

## Features (20 indicators)

| Category | Features |
|----------|----------|
| Surface | `word_count`, `avg_sentence_length`, `num_complex_sentences` |
| Lexical | `lexical_diversity`, `vocabulary_sophistication`, `polysemy_word` |
| Syntactic | `sentence_type_diversity`, `syntactic_simplicity`, `information_density` |
| Accuracy | `error_count`, `context_sensitive_count` |
| Readability | `flesch_kincaid_grade_level`, `text_ease` |
| Cohesion | `referential_cohesion`, `deep_cohesion` |
| Variability | `word_length_variance`, `syllable_variance` |
| Clausal | `num_t_units`, `mean_length_t_unit`, `dependent_clauses_per_t_unit` |

The table mirrors the code modules. `context_sensitive_count` is computed in the
accuracy module and reported as a lexical feature in the paper. It counts words whose
surface form differs from the first lemma of their first WordNet sense, a surface-form
heuristic that involves no word-sense disambiguation.

The extractor computes these 20 core indicators. The analysis dataset under
`data/` additionally contains 10 indices from the original feature
extraction (adjective-noun pairs, four argumentation measures, bigram count and
diversity, narrativity, T-units per sentence, and word concreteness), giving the
30-feature pool used in the analyses; these 10 are distributed as precomputed
values with the dataset. Every feature retained in the reported full and group
models is among the 20 the extractor computes.

See [docs/feature_definitions.md](docs/feature_definitions.md) for definitions of all 30.

## Installation

To use the toolkit:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

Python 3.9 to 3.13. The first extraction downloads the NLTK data, the spaCy model and LanguageTool (about 300 MB together); to install the spaCy model beforehand, run `python -m spacy download en_core_web_sm`. `error_count` needs Java 17 or later; check with `java -version`. To reproduce the paper, install the locked environment instead (see [Reproduce the Paper](#reproduce-the-paper)).

## Use It on Your Own Texts

Put the texts and one quality score per text in a table (`.csv`, or `.xlsx` with openpyxl installed) with the columns `text_id`, `text` and `score`, then run the selection protocol on it:

```bash
python analysis/protocol.py --data my_texts.csv
```

It extracts the features, runs the six steps of the protocol and its two checks, and saves a report, the fit at each screening depth, and the chosen model. A feature table from another tool enters with `--features table.csv --prefix TERA_`. [docs/PROTOCOL.md](docs/PROTOCOL.md) walks through the steps and lists what to change for another study.

## Extract Features Only

```python
from ost_writing import FeatureExtractor

extractor = FeatureExtractor()
features = extractor.extract("College education provides valuable experiences...")   # one text
table = extractor.extract_batch(["First essay...", "Second essay..."])                # many texts
```

To add, drop or replace features, pass your own table of functions:

```python
from ost_writing.extractor import FEATURES, FeatureExtractor

extractor = FeatureExtractor(features={**FEATURES, "n_commas": lambda text: text.count(",")})
```

`python examples/example_usage.py` runs the extractor on three short texts written for the example, and `python examples/simulate_example.py` runs the protocol on made-up data with four features that really drive the score. The protocol also runs in Google Colab without a local installation (see `docs/PROTOCOL.md`).

## Reproduce the Paper

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-lock.txt   # the exact environment of the paper
sh run_all.sh                          # Tables 2-6, Supplement Tables S1-S3 and Figures 1-3
python3 -m pytest tests                # protocol.py gives the same models as the paper
```

`requirements-lock.txt` pins every package the analyses and tests were run with, including the spaCy model and pytest. It was made with Python 3.13.7, and its numpy, pandas, scipy and scikit-learn releases need Python 3.11 or later. The scripts start from the released feature tables. Descriptive statistics, inter-rater reliability and the regression-assumption checks were run in IBM SPSS Statistics 28.0 (Section 2.5 of the paper). The scripts do not reproduce Table 1 or the native/non-native comparisons of Section 3.1; `analysis/residual_diagnostics.py` repeats the residual checks of Section 3.4 in Python.

[REPRODUCE.md](REPRODUCE.md) maps each script to its table or figure and records the environment, seeds and splits. Key results: full model 13 features, R² = .511, adjusted R² = .421; native writers (n = 47) 5 features, .573, .521; non-native writers (n = 38) 4 features, .314, .231.

## Repository Structure

```
ost_writing/     feature extraction (one module per feature category)
analysis/        protocol.py and the scripts that reproduce the paper
data/            released feature tables
docs/            feature definitions, protocol guide
examples/        example_usage.py, simulate_example.py
tests/           checks of protocol.py and of the extractor
```

## Data

- `data/Writing_Assessment_Cleaned_Dataset_Tool_Specify.csv`: OST features, WQS-HE scores and group for the 85 essays
- `data/tool_comparison_dataset.csv`: the five tools' features (Table 5)
- `data/c1_robustness_dataset.csv`: the same features with the six WQS-HE dimension scores

See `data/README.md` for the columns.

## Citation

```
[To be added upon publication]
```

## License

MIT License. See [LICENSE](LICENSE) for details.
