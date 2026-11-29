# AI for Identifying Humanitarian Needs During Crisis Events

A project exploring how natural language processing (NLP) can organize crisis-related social media posts into humanitarian categories. We compare a traditional machine-learning model with BERT and investigate how performance changes when models encounter disasters different from those used for training.

## Project Goals

- Classify posts into humanitarian categories, such as requests for help, donations, infrastructure damage, and reports of injured people.
- Compare **TF-IDF + Logistic Regression** with **BERT** using the same prepared datasets.
- Measure performance across categories, crisis events, and disaster types.
- Investigate generalization through experiments that hold out crisis events or disaster types from training.
- Examine incorrect predictions to understand model limitations.

## Dataset

We use the [CrisisBench dataset](https://github.com/firojalam/crisis_datasets_benchmarks) for this project.

CrisisBench combines several existing crisis-related social media datasets. This project uses its English humanitarian classification files in `data/raw/all_data_en/` and keeps all **11 class labels**, including `not_humanitarian`.

The labels describe broad categories. For example, requests for food, water, or shelter share the `requests_or_needs` label; the models do not distinguish those specific aid types.

## Project Workflow

1. **Explore the data:** inspect class balance, crisis events, missing values, and duplicates.
2. **Prepare shared data:** lightly clean tweet text and resolve duplicate examples while preserving the original files.
3. **Develop the models:** train Logistic Regression and fine-tune BERT using the same prepared text and labels.
4. **Evaluate and compare:** use dev data to select model settings, then compare finalized models on test data. Separate held-out-event or held-out-type experiments investigate cross-crisis generalization.
5. **Analyze errors:** review confusing categories, ambiguous posts, and differences across disasters.

Both models use **`text_clean` as input** and **`class_label` as the target**. The `event` metadata is used for analysis and grouping rather than supplied as a separate model feature. TF-IDF and BERT apply their own text representations.

We report precision, recall, F1-score, and accuracy. **Macro-F1** is the main model-selection metric because it gives each category equal importance despite class imbalance. We also examine per-class results and confusion matrices.

## Repository Guide

| Location | Purpose |
|---|---|
| `data/raw/` | Original CrisisBench files |
| `data/processed/` | Shared prepared splits and preprocessing reports |
| `notebooks/01_data_exploration.ipynb` | Dataset exploration |
| `notebooks/02_preprocessing.ipynb` | Text cleaning and data checks |
| `notebooks/05_baseline_model.ipynb` | Baseline training and dev-set tuning |
| `notebooks/04_bert_experiments.ipynb` | BERT preparation, training, and predictions |
| `notebooks/03_evaluation.ipynb` | Model evaluation, cross-crisis experiments, and error analysis |
| `src/` | Reusable model code |
| `results/` | Saved metrics, predictions, tables, and figures |

The workflow is exploration → preprocessing → model development → shared evaluation. Baseline and BERT development can proceed in parallel after preprocessing.

## Limitations

These experiments study research models, not a deployed emergency-response system. Social media posts may be ambiguous, mislabeled, or unrepresentative of affected populations. Model predictions require human review, especially when errors could affect requests for assistance.
