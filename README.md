# Churn MLOps

[![CI](https://github.com/Babajide777/churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Babajide777/churn-mlops/actions/workflows/ci.yml)

Customer churn prediction taken from raw data to a monitored, deployed API.

**Stack so far:** Python 3.13 · pandas · scikit-learn · XGBoost · uv · Ruff · mypy · pytest · GitHub Actions

## Status

| Stage | Scope | Status |
|---|---|---|
| 1 | Project scaffold: tooling, tests, CI | ✅ |
| 2 | Data: exploration, cleaning, quality checks | ✅ |
| 3 | Training: preprocessing pipeline, model selection, decision threshold | ✅ |
| 4 | Experiment tracking with MLflow | ⏳ |
| 5 | Prediction API with FastAPI | ⏳ |
| 6 | ONNX export and speed comparison | ⏳ |
| 7 | Docker image and Compose stack | ⏳ |
| 8 | Deployment to AWS with GitHub Actions | ⏳ |
| 9 | Prediction logging and drift monitoring | ⏳ |

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Babajide777/churn-mlops.git
cd churn-mlops
uv sync
uv run pre-commit install
uv run pytest --cov
```

Save the Telco dataset as `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Git ignores everything
in `data/` and `models/`. Then run the exploration:

```bash
uv run python notebooks/01_eda.py
```

## Data

7,043 customers, one row each, of whom 26.5% churned. The findings and the decisions behind the
cleaning rules are at the top of `notebooks/01_eda.py`.

| Step | Module | What it does |
|---|---|---|
| Load | `churn/data/load.py` | Reads the raw CSV unchanged and checks the columns are there |
| Clean | `churn/data/clean.py` | Makes `TotalCharges` a number (0 for customers not billed yet) and merges "No internet service" and "No phone service" into "No" |
| Validate | `churn/data/validate.py` | Stops with a list of every broken rule: missing values, duplicate IDs, unknown categories, impossible numbers |

Cleaning only applies fixed rules. Anything learned from the data, such as scaling, is fitted on
the training split only.

## Training

```bash
uv run python -m churn.training.compare   # compare the models only
uv run python -m churn.training.train     # compare, choose, set the threshold and save to models/
```

Scores are 5-fold cross-validation on the training data (80%). The other 20% is a test set that
stays untouched until tuning is finished.

| Model | Average precision | ROC AUC | Accuracy |
|---|---|---|---|
| Dummy (always "No") | 0.265 | 0.500 | 73.5% |
| **Logistic regression** | **0.660** | **0.845** | **80.2%** |
| Random forest | 0.655 | 0.844 | 80.0% |
| XGBoost | 0.665 | 0.846 | 80.4% |

- **Model:** the simplest model within one standard error of the best score wins. XGBoost's lead
  is smaller than that, so logistic regression is used.
- **Threshold:** 0.16, the cheapest if a missed churner costs as much as five wasted discounts.
  It catches 90% of churners (54% at the default 0.5), but flags about half of all customers.
  The cost ratio is an assumption; change it in `churn/training/threshold.py`.
- **Left out:** gender and senior status, because removing them didn't lower the score.

## Development

```bash
uv run ruff check . && uv run ruff format .
uv run mypy
uv run pytest --cov      # CI fails below 90% coverage
```

## Project layout

```
churn/             # installable package: the code that training and serving share
├── paths.py       # project folders
├── data/          # schema, loading, cleaning and validation
├── features/      # preprocessing: scaling and one-hot encoding
└── training/      # split, models, comparison, threshold and the training script
notebooks/         # exploration only; anything reused moves into churn/
data/raw/          # original dataset, never edited (not in git)
data/processed/    # cleaned data (not in git)
models/            # trained models (not in git)
tests/             # mirrors churn/; uses made-up customers, not the real data
```

## Conventions

- **Notebooks explore, the package ships.** Notebook outputs are stripped on commit, so no data ends up in git.
- **Commits** follow [Conventional Commits](https://www.conventionalcommits.org/).

## Licence

MIT
