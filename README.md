# Churn MLOps

[![CI](https://github.com/Babajide777/churn-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/Babajide777/churn-mlops/actions/workflows/ci.yml)

Predicts which telecom customers are about to leave, and serves it as a live API: from raw data
through training, to deployment, monitoring and safe model updates.

**[Live API docs](https://churn-api-egza.onrender.com/docs)** · on a free plan, so the first visit can
take about a minute to wake up. Predictions need an API key.

**Stack:** Python 3.13 · scikit-learn · XGBoost · MLflow · ONNX · FastAPI · Docker · GitHub Actions ·
Render · Terraform

## Results

| | |
|---|---|
| **Churners caught** | 90% (338 of 374), on 1,409 customers the model had never seen |
| **The trade-off** | It flags 54% of customers to do that, and 45% of those flags are right |
| **Cost** | 38% lower than with the usual 0.5 threshold, if losing a customer costs as much as five wasted discounts |
| **Speed** | 0.03 ms per prediction with ONNX, against 5.8 ms with scikit-learn |
| **Tests** | 152, with 98% coverage |

## How it works

```mermaid
flowchart LR
    A[Raw data] --> B[Clean and validate]
    B --> C[Tune and compare<br/>tracked in MLflow]
    C --> D{Beats the<br/>live model?}
    D -- no --> E[Keep the live model]
    D -- yes --> F[Publish as ONNX]
    F --> G[Build and test<br/>one Docker image]
    G --> H[Live API on Render]
    H --> I[Prediction log]
    I --> J[Drift check]
    J -. retrain if needed .-> C
```

## Decisions worth explaining

- **The threshold comes from costs, not habit.** Flagging customers at 16% risk instead of 50% raised
  the churners caught from 54% to 90%, without changing the model.
- **The simpler model won.** XGBoost scored slightly higher, but within the margin of error, so logistic
  regression is used: it's easier to explain and costs about 2% more.
- **A new model has to earn its place.** It goes live only if it's cheaper in at least 80% of re-drawn
  test sets.
- **An export can be wrong without any error.** Converting XGBoost to ONNX with 32-bit numbers changed
  its probabilities by up to 0.14. Every export is now compared with the original, and refused if it differs.
- **Gender and age aren't used.** Leaving them out didn't lower the score.

## Limitations

- **The data is a public sample**, a single snapshot with no dates. It can't show how well the model would
  predict the future, and nobody has acted on its predictions.
- **The cost ratio is an assumption.** The dataset has no cost figures.
- **It predicts who may leave, not why, or whether a discount would keep them.** That needs an experiment.
- **The AWS code is checked but has never been deployed.** Render is what's live.
- **Prediction logging and drift checks run locally or in Docker**, not on the free live service, because its
  disk is wiped on restart.

## Getting started

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Babajide777/churn-mlops.git
cd churn-mlops
uv sync
uv run pre-commit install
uv run pytest --cov
```

Download the [Telco Customer Churn dataset](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
and save it as `data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv`. Git ignores everything in
`data/` and `models/`. Then run the exploration:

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
uv run python -m churn.training.compare    # quick comparison with starting settings
uv run python -m churn.training.train      # tune, choose, set the threshold and save a candidate (about 2 minutes)
uv run python -m churn.training.promote    # make it live, if it beats the current model
```

Tuning tries 125 combinations of settings. All choices use 5-fold cross-validation on the
training data (80%).

| Model, tuned | Average precision | ROC AUC | Cost at its best threshold |
|---|---|---|---|
| Dummy (always "No") | 0.265 | 0.500 | 4,139 |
| **Logistic regression** | **0.660** | **0.845** | **2,402** |
| Random forest | 0.664 | 0.847 | 2,403 |
| XGBoost | 0.671 | 0.849 | 2,354 |

- **Model:** the simplest model within one standard error of the best score wins. XGBoost leads by
  about 0.011, right at that limit, so this was close. Logistic regression is easier to explain
  and costs about 2% more.
- **Threshold:** 0.16, the cheapest if a missed churner costs as much as five wasted discounts.
  The ratio is an assumption; change it in `churn/training/threshold.py`.
- **Left out:** gender and senior status, because removing them didn't lower the score.

### Final result

On the 1,409 test customers, which weren't used for any decision:

| | Cross-validation | Test |
|---|---|---|
| Churners caught (recall) | 90% | **90%** |
| Flags that were right (precision) | 45% | **45%** |
| Average precision | 0.660 | **0.627** (95% interval 0.58 to 0.68) |

It catches 338 of 374 churners, but flags 54% of all customers to do it.

### Experiment tracking

Every training run is recorded in MLflow: the settings tried, scores, threshold and final model.
Runs are stored in `mlflow.db` and `mlruns/`, which aren't in git.

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db    # then open http://127.0.0.1:5000
```

- `tags.kind = "model"` shows one run per model, and `tags.kind = "trial"` shows each combination.
- The newest model has the `challenger` alias, and the live one has `champion`: `models:/churn@champion`.
- Set `MLFLOW_TRACKING_URI` to use a shared server instead of the local file.

### Promoting a model

Training never changes the live model. It saves a candidate in `models/candidate/`, and `promote`
decides whether it goes live:

1. Both models are scored on the same test customers, with the same costs.
2. The test customers are re-drawn 2,000 times. The candidate must be cheaper in at least 80% of them,
   so a lucky win isn't enough.
3. If it wins, it moves to `models/` and gets the `champion` alias. Restart the API to load it.

`--force` skips the comparison, for example after changing the features.

Using the test set for every promotion slowly wears it out, so with new data, test on the newest
customers.

## Monitoring

With `PREDICTION_LOG_DIR` set, the API records every prediction in `data/predictions/`, one JSON
object per line. Each has a `prediction_id`, also returned by the API, so a prediction can be matched
to what the customer did later.

```bash
uv run python examples/simulate_traffic.py              # with the API running
uv run python -m churn.monitoring.drift --days 7
uv run python examples/simulate_traffic.py --changed    # a price rise and more fibre customers
```

The check compares recent customers with the training customers, using the population stability
index (PSI). Below 0.1 is normal, 0.1 to 0.25 is worth watching, and above 0.25 is drift. These are
rules of thumb.

- **Drift is an early warning, not proof the model is failing.** Performance can only be measured
  once you know who really left.
- **Watch the inputs, not only the predictions.** In the example, prices rise 20% but the share of
  flagged customers barely moves, so the predictions alone would look fine.
- **The log is personal data.** It has no names or IDs, but it describes individual customers. Limit
  who can read it, and delete it when it's no longer needed.

## ONNX

Training saves the model twice: `model.joblib` for comparing models and `model.onnx` for the API. The
ONNX file includes the preprocessing, so any language with an ONNX runtime can use it.

```bash
uv run python -m churn.export.convert      # convert a model you've already trained
uv run python -m churn.export.benchmark    # compare speed with scikit-learn
cd examples/node && npm install && npm start    # run the same model in Node.js
```

| Customers at once | scikit-learn | ONNX |
|---|---|---|
| 1 | 5.8 ms | 0.03 ms |
| 100 | 5.2 ms | 0.16 ms |
| 1,000 | 9.7 ms | 1.1 ms |

Median time for the model alone. A whole API request went from about 6.6 ms to 2.1 ms, and the
API's installed packages from 287 MB to 164 MB.

- **Same answers:** the largest difference across all 7,043 customers is 0.0000001. An export whose
  predictions differ by more than 0.00001 is refused.
- **64-bit inputs matter.** With 32-bit numbers, XGBoost's probabilities changed by up to 0.14.
- **Safer:** opening a joblib file can run code hidden inside it. ONNX files only describe maths.

## API

Train and promote a model first, then:

```bash
cp .env.example .env
uv run uvicorn app.main:app --reload    # docs at http://127.0.0.1:8000/docs
```

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/v1/predictions` | Churn probability for one customer, and whether to flag them |
| `POST` | `/api/v1/predictions/batch` | The same for up to 1,000 customers, returned in order |
| `GET` | `/api/v1/model` | The model in use, its threshold and test scores |
| `GET` | `/health` | The process is up |
| `GET` | `/ready` | The model is loaded; `503` if not |

- **Input is strict.** Unknown fields, wrong types and contradictions (streaming TV without internet)
  return `422`, because a model gives a confident answer even when its input makes no sense.
- **Only what the model uses.** Gender, senior status, total charges and customer ID aren't accepted.
- **Errors** share one shape: `{"error": {"code", "message", "details", "request_id"}}`.
- **The model loads at startup**, so restart the API after promoting a new one.
- **API key:** `/api/v1` needs an `X-API-Key` header whenever `API_KEY` is set. The API refuses to
  start in production without one. Locally it's optional.
- **Rate limit:** 120 requests a minute by default, then `429` with `Retry-After`.
- **Training libraries aren't needed.** The API runs the ONNX model, and CI checks that it starts
  without scikit-learn, pandas, MLflow and XGBoost.

## Docker

Train and promote a model first, so `models/` holds `model.onnx` and `metadata.json`.

```bash
cp .env.example .env
docker compose up -d --build            # API at http://localhost:8000/docs
docker compose --profile tools up -d    # also MLflow at http://localhost:5000
docker compose up --watch               # sync code changes into the container
```

- **After promoting a new model**, run `docker compose restart api`.
- **To track runs in the MLflow container**, set `MLFLOW_TRACKING_URI=http://127.0.0.1:5000` before
  training. It keeps its own history, separate from the local `mlflow.db`.

### Image to deploy

```bash
docker build -t churn-api .
docker run --rm -p 8000:8000 -e API_KEY="$(openssl rand -hex 32)" churn-api
```

It won't start without an API key. This image has the model inside, so code and model are always released and rolled back together. It
runs as a non-root user, works with a read-only filesystem, has the docs turned off, and contains
no training libraries or customer data.

## Deployment

```
publish a model ──┐
                  ├─> build image with the model ─> test it ─> GitHub registry ─> Render
CI passes on main ┘                                                          └─> AWS (Terraform)
```

`.github/workflows/deploy.yml` builds one image and tests it before anyone uses it. Render then runs
that exact image, by digest. Models aren't in git, so they're published as GitHub releases.

Call the live API with your own key:

```bash
curl https://churn-api-egza.onrender.com/api/v1/model -H "X-API-Key: $API_KEY"
```

### First-time setup

1. **Publish the model.** On GitHub, create a release with the tag `model-v1` and attach
   `models/model.onnx` and `models/metadata.json`. Or:
   ```bash
   gh release create model-v1 models/model.onnx models/metadata.json --notes "First model"
   ```
2. **Make the image public.** When the Deploy workflow finishes, open the `churn-api` package on your
   GitHub profile, then Package settings, and change its visibility to public.
3. **Create the service.** In Render: New, then Blueprint, then choose this repository. It reads
   `render.yaml` and generates the API key.
4. **Connect the two.** Copy the service's Deploy Hook URL into a GitHub Actions secret called
   `RENDER_DEPLOY_HOOK_URL`. Treat it like a password.

After that, publishing `model-v2` or merging to `main` deploys by itself.

**Roll back a model:** run the Deploy workflow by hand and enter the older tag, such as `model-v1`.
The next merge to `main` deploys the newest release again, so delete a bad one.

**Limits of the free plan:** the service sleeps after 15 minutes without traffic, and the next request
can take about a minute. Its disk is wiped on restart, so prediction logging is off there.

### AWS

`infra/aws` runs the same image on ECS, with HTTPS, a load balancer and a budget alert. CI checks that
it's valid, but it hasn't been deployed. See [infra/aws/README.md](infra/aws/README.md).

## Development

```bash
uv run ruff check . && uv run ruff format .
uv run mypy
uv run pytest --cov      # CI fails below 90% coverage
```

## Project layout

```
app/               # the API
├── api/           # routes, health checks and shared dependencies
├── core/          # settings, logging, errors and middleware
├── prediction_log/ # records predictions for monitoring
├── predictors/    # loads the model behind one interface, so it can be swapped
├── schemas/       # request and response bodies
└── services/      # turns customers into predictions
churn/             # the code that training and serving share
├── paths.py       # project folders
├── data/          # schema, loading, cleaning and validation
├── export/        # ONNX conversion and benchmark
├── features/      # the columns used, scaling and one-hot encoding
├── monitoring/    # training reference and drift check
└── training/      # split, models, tuning, threshold, MLflow tracking, train and promote
infra/aws/         # Terraform for AWS
examples/          # simulated traffic, and the ONNX model in Node.js
notebooks/         # exploration only; anything reused moves into churn/
data/raw/          # original dataset, never edited (not in git)
data/processed/    # cleaned data (not in git)
data/predictions/  # prediction log (not in git)
models/            # trained models (not in git)
tests/             # mirrors app/ and churn/; uses made-up customers, not the real data
```

## Conventions

- **Notebooks explore, the package ships.** Notebook outputs are stripped on commit, so no data ends up in git.
- **Commits** follow [Conventional Commits](https://www.conventionalcommits.org/).

## Credits

Started as a build-along of [Anas Riad's churn project video](https://www.youtube.com/watch?v=luJ64trcCwc).
The cost-based threshold, ONNX export, drift checks, model promotion and Render deployment are additions.

## Licence

MIT
