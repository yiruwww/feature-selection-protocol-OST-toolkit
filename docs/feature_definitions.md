# Supplement S1: OST Feature Definitions

This supplement provides definitions for all variables analyzed in the present study.

## S1.1 Writing Quality Scale (WQS-HE) Outcome Dimensions

Human raters evaluated writing samples using the Writing Quality Scale for Higher Education (Stuart & Barnett, 2024). Each dimension is scored from 1 (highest quality) to 4 (lowest quality), then reverse-coded so higher values indicate better quality. The sum of six dimensions serves as the primary outcome variable (M = 17.50, SD = 2.12, range 10.60–21.60).

**Content and development.** Quality of ideas and their elaboration. High scores reflect fully extended and elaborated ideas using descriptive detail that engages the reader; low scores indicate list-like writing with minimal extension.

**Structure and organization.** Logical arrangement of content into paragraphs with connectives linking sentences and smooth transitions. High scores reflect clear cohesion and logical progression; low scores indicate disorganized text.

**Vocabulary.** Appropriateness and variety of word choice. High scores reflect precise, well-chosen words that accurately convey intended meaning; low scores indicate inaccurate or inappropriate word choices.

**Sentence structure.** Grammatical accuracy and sentence variety. High scores reflect well-formed, grammatically correct sentences with structural variety; low scores indicate frequent grammatical errors.

**Punctuation.** Accuracy of punctuation, capitalization, and apostrophes. High scores reflect consistent accuracy; low scores indicate frequent errors affecting readability.

**Spelling.** Accuracy of spelling. High scores reflect few or no errors; low scores indicate frequent misspellings.

## S1.2 OST Linguistic Features

We extracted 30 linguistic features using NLTK for tokenization and lexical analysis, spaCy for dependency parsing and clause identification, and LanguageTool for error detection. The Open-Source Toolkit (OST) released package implements 20 of the 30 features as a stand-alone extractor and distributes the remaining 10 indices (the argumentation, collocation, narrativity, and concreteness measures and the T-units-per-sentence ratio) as precomputed values with the dataset. Features are organized below by the toolkit's eight code modules (surface, lexical, word-form variability, syntactic, clausal, readability, cohesion, accuracy). Eight features are raw integer counts (word count, number of complex sentences, polysemous word count, WordNet form–lemma mismatches, bigram count, adjective-noun pairs, number of T-units, and error count). A Java Runtime Environment (version 17 or higher for LanguageTool 6.6 and later) is required for error detection.

### Surface Features

**Word count (OST_word_count).** Total number of alphabetic tokens excluding punctuation and numerals, indicating text length and writing fluency.

**Average sentence length (OST_avg_sentence_length).** Mean tokens per sentence; tokens are NLTK word tokens, so punctuation marks are counted. Longer sentences generally indicate greater syntactic maturity.

**Number of complex sentences (OST_num_complex_sentences).** Sentences with more than 15 tokens (punctuation marks counted), typically involving subordination or coordination.

### Lexical Features

**WordNet senses per content word (OST_vocabulary_sophistication).** Mean number of WordNet senses across alphabetic tokens with a WordNet entry, excluding stop words. We divided the mean by 10 and capped the result at 1. The index uses no word-frequency list.

**Lexical diversity (OST_lexical_diversity).** Type-token ratio (unique word types / total tokens). Higher values indicate greater vocabulary range and less repetition.

**Polysemous word count (OST_polysemy_word).** Content words with multiple WordNet senses, indicating semantic flexibility.

**WordNet form–lemma mismatches (OST_context_sensitive_count).** We considered alphabetic tokens whose spaCy lemma appears in WordNet. For each token with a WordNet entry, we compared its lowercase form with the first lemma of its first listed sense and counted each difference. This comparison involves no word-sense disambiguation. The code computes this lexical feature in the accuracy module.

**Word concreteness (OST_word_concreteness).** Proportion of concrete versus abstract words: the share of concrete words among the words of a text that appear on a list of 22 concrete and 20 abstract words (0.5 when none appears). (The extractor computes it only as a component of text ease.)

**Bigram count (OST_bigram_count).** Significant word pair collocations (frequency ≥ 2, PMI > 0), indicating meaningful word associations.

**Bigram diversity (OST_bigram_diversity).** Ratio of unique bigram collocations to total words, capturing phrasal variety.

### Word-Form Variability Features

**Word length variance (OST_word_length_variance).** Variance in character count per word, indicating heterogeneity combining short function words with longer content words.

**Syllable variance (OST_syllable_variance).** Variance in syllable count per word (syllables counted with textstat), capturing phonological complexity variation.

### Syntactic Features

**Sentence type diversity (OST_sentence_type_diversity).** Entropy of the distribution of sentences over five surface-defined types, divided by the entropy of an even spread over the types that occur. A sentence is a question if it contains a question mark, an exclamation if it contains an exclamation mark, simple if it has fewer than 10 tokens, complex if it has a comma together with a semicolon, colon, dash, or hyphen, and compound otherwise.

**Adjective-noun pairs (OST_adj_noun_pairs).** Count of adjective-noun collocations, indicating descriptive language use and nominal modification.

**Syntactic simplicity (OST_syntactic_simplicity).** Inverse function of average sentence length: 1 / (1 + mean tokens per sentence / 15). Higher values indicate simpler structures.

**Information density (OST_information_density).** Content words (nouns, verbs, adjectives, adverbs) plus 1.5 times the number of named entities, divided by total words. Higher density indicates more semantically loaded text.

### Clausal Features

**Mean length of T-unit (OST_mean_length_t_unit).** Average words per T-unit (minimal terminable unit: one main clause plus attached subordinates). A developmental index of syntactic complexity.

**Number of T-units (OST_num_t_units).** Count of minimal terminable units identified through dependency parsing: each verb that heads a sentence or is coordinated with another verb, together with everything that depends on it (copular and auxiliary roots are not counted).

**T-units per sentence (OST_t_units_per_sentence).** Ratio of T-units to sentences, indicating clause packaging within sentence boundaries.

**Dependent clauses per T-unit (OST_dependent_clauses_per_t_unit).** Ratio of dependent clauses (spaCy labels advcl, ccomp, xcomp, acl, relcl, csubj) to T-units, measuring syntactic subordination through embedded structures.

### Readability Features

**Flesch-Kincaid grade level (OST_flesch_kincaid_grade_level).** U.S. grade level for comprehension: 0.39 × (words/sentences) + 11.8 × (syllables/words) − 15.59.

**Text ease (OST_text_ease).** Composite measure combining grade-level ease, syntactic simplicity, word concreteness, and cohesion components, with weights .25 (grade-level ease), .25 (syntactic simplicity), .20 (word concreteness), and .15 each (referential and deep cohesion). Higher scores indicate more accessible text.

### Cohesion / Discourse Features

**Referential cohesion (OST_referential_cohesion).** Mean Jaccard similarity for content word overlap between adjacent sentences, capturing local coherence.

**Deep cohesion (OST_deep_cohesion).** Density of logical connectives (causal, temporal, contrastive, additive) per word, signaling explicit logical relationships.

**Narrativity score (OST_narrativity_score).** Computed as 100 × (0.3 × proportion of main verbs in past-tense or past-participle form + 0.3 × first- and third-person pronouns per word + 0.2 × temporal markers per word + 0.2 × proportion of main verbs other than *be*, *have*, and *do*), with pronouns and temporal markers matched against fixed word lists.

**Argumentative indicators (OST_argumentative_indicators).** Density of claim, evidence, reasoning, and counterargument markers.

**Argumentation completeness (OST_argumentation_completeness).** Proportion of argumentation element types present (0–1 scale).

**Argumentation balance (OST_argumentation_balance).** Evenness of distribution across argumentation element types.

**Argumentation score (OST_argumentation_score).** Composite: (completeness + balance) / 2.

### Accuracy Features

**Error count (OST_error_count).** Number of rule matches returned for the text by LanguageTool (American English rule set, en-US), an open-source grammar checker with over 3,000 English rules covering spelling, grammar, punctuation, and style. Matches are not filtered by rule category or weighted, and the count is not adjusted for text length (Supplement S4 reports errors per 100 words).

---

**Note.** spaCy parsing uses the en_core_web_sm model.
