"""Make the newest trained model live, but only if it beats the current one.

Run it with: uv run python -m churn.training.promote

Both models are scored on the same test customers, using the same costs as the threshold.
Restart the API afterwards so it loads the new model.
"""

import argparse
import json
import shutil
from typing import Final

import numpy as np
import numpy.typing as npt

from churn.data.clean import clean
from churn.data.load import load_raw
from churn.data.validate import validate
from churn.paths import (
    CANDIDATE_DIR,
    METADATA_FILE,
    MODEL_FILE,
    MODELS_DIR,
    ONNX_FILE,
    REFERENCE_FILE,
)
from churn.training import tracking
from churn.training.evaluate import Evaluation, evaluate
from churn.training.split import SEED, split

# A new model must be cheaper in at least this share of re-drawn test sets. A small win on one
# test set is often luck, and every change of model carries some risk.
MIN_CONFIDENCE: Final = 0.8


def win_rate(candidate: npt.NDArray[np.float64], champion: npt.NDArray[np.float64]) -> float:
    """Re-draw the test customers 2,000 times; return how often the candidate is cheaper."""
    savings = champion - candidate
    rng = np.random.default_rng(SEED)
    draws = rng.integers(0, len(savings), size=(2000, len(savings)))
    return float((savings[draws].sum(axis=1) > 0).mean())


def report(label: str, evaluation: Evaluation) -> None:
    result = evaluation.result
    print(
        f"{label:<10} v{evaluation.metadata['mlflow_model_version']} "
        f"{evaluation.metadata['model']:<20} cost {result.cost:,.0f} | "
        f"caught {result.caught}, missed {result.missed}, wasted {result.wasted}"
    )


def make_live(evaluation: Evaluation) -> None:
    """Record the test scores, move the MLflow alias, then copy the files the API serves."""
    metadata = evaluation.metadata
    tracking.start_tracking()
    tracking.log_test_scores(metadata["mlflow_run_id"], evaluation.scores)
    tracking.mark_champion(metadata["mlflow_model_version"])

    metadata |= {name: round(score, 4) for name, score in evaluation.scores.items()}
    (CANDIDATE_DIR / METADATA_FILE).write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    for name in (MODEL_FILE, ONNX_FILE, REFERENCE_FILE, METADATA_FILE):
        shutil.copyfile(CANDIDATE_DIR / name, MODELS_DIR / name)
    print("Promoted. Restart the API to use it.")


def promote(force: bool = False) -> bool:
    """Return True if the candidate became the live model."""
    if not (CANDIDATE_DIR / METADATA_FILE).is_file():
        raise SystemExit("There's no candidate. Run churn.training.train first.")

    df = clean(load_raw())
    validate(df)
    data = split(df)
    candidate = evaluate(CANDIDATE_DIR, data)
    report("Candidate", candidate)

    if not all((MODELS_DIR / name).is_file() for name in (MODEL_FILE, METADATA_FILE)):
        print("There's no complete live model yet.")
        make_live(candidate)
        return True
    if force:
        print("Skipping the comparison because of --force.")
        make_live(candidate)
        return True

    champion = evaluate(MODELS_DIR, data)
    report("Live", champion)
    confidence = win_rate(candidate.costs, champion.costs)
    print(f"The candidate is cheaper in {confidence:.0%} of re-drawn test sets.")

    if confidence < MIN_CONFIDENCE:
        print(f"Kept the live model: at least {MIN_CONFIDENCE:.0%} is needed.")
        return False
    make_live(candidate)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Make the newest model live if it's better.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="promote without comparing, for example after changing the features",
    )
    promote(force=parser.parse_args().force)


if __name__ == "__main__":
    main()
