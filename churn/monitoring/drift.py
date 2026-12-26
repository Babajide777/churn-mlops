"""Compare recent customers with the ones the model was trained on.

Run it with: uv run python -m churn.monitoring.drift --days 7

Drift means customers have changed, not that the model is wrong. It's an early warning: whether
the model still works can only be measured once you know who really left.
"""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd

from churn.monitoring.reference import (
    PROBABILITY,
    Reference,
    category_shares,
    number_shares,
)
from churn.paths import MODELS_DIR, PREDICTIONS_DIR, REFERENCE_FILE

# Common rules of thumb for the population stability index (PSI). They aren't exact limits.
WATCH: Final = 0.1
DRIFT: Final = 0.25

# With fewer customers than this, random variation alone can look like drift.
MIN_CUSTOMERS: Final = 200


def psi(expected: list[float], actual: list[float]) -> float:
    """Population stability index: 0 means identical; bigger means more different."""
    # Avoid dividing by zero when a group is empty.
    before = np.clip(expected, 1e-4, None)
    now = np.clip(actual, 1e-4, None)
    return float(np.sum((now - before) * np.log(now / before)))


def load_predictions(folder: Path, since: datetime) -> pd.DataFrame:
    """Read the API's prediction log: one row per customer, features as columns."""
    rows = []
    for path in sorted(folder.glob("predictions-*.jsonl")):
        with path.open(encoding="utf-8") as lines:
            for line in lines:
                record = json.loads(line)
                if datetime.fromisoformat(record["timestamp"]) >= since:
                    rows.append({**record["features"], PROBABILITY: record[PROBABILITY]})
    return pd.DataFrame(rows)


def measure_drift(reference: Reference, recent: pd.DataFrame) -> pd.DataFrame:
    """Return one row per feature, and one for the model's own output, biggest change first."""
    rows = []
    for name, profile in reference.numbers.items():
        now = number_shares(recent[name], profile.edges)
        rows.append((name, psi(profile.shares, now), f"now averages {recent[name].mean():.2f}"))
    for name, before in reference.categories.items():
        shares = category_shares(recent[name], name)
        biggest = max(before, key=lambda c: abs(shares[c] - before[c]))
        change = f"{biggest}: {before[biggest]:.0%} -> {shares[biggest]:.0%}"
        rows.append((name, psi(list(before.values()), list(shares.values())), change))

    table = pd.DataFrame(rows, columns=["feature", "psi", "biggest_change"])
    table["status"] = pd.cut(
        table["psi"], [-np.inf, WATCH, DRIFT, np.inf], labels=["ok", "watch", "drift"], right=False
    ).astype("str")
    return table.sort_values("psi", ascending=False, ignore_index=True)


def advice(table: pd.DataFrame) -> str:
    drifted = table.loc[table["status"].eq("drift"), "feature"].tolist()
    if drifted:
        return (
            f"DRIFT in {', '.join(drifted)}. Find out why, and check results for customers whose "
            "outcome you know. If the model is getting worse, retrain on recent customers."
        )
    if table["status"].eq("watch").any():
        return "Small changes. Nothing to do yet, but look again soon."
    return "Customers look like the training data."


def main() -> None:
    parser = argparse.ArgumentParser(description="Check whether recent customers have changed.")
    parser.add_argument("--days", type=int, default=7, help="how far back to look (default: 7)")
    days = parser.parse_args().days

    path = MODELS_DIR / REFERENCE_FILE
    if not path.is_file():
        raise SystemExit("The live model has no reference. Run churn.monitoring.reference first.")

    recent = load_predictions(PREDICTIONS_DIR, since=datetime.now(UTC) - timedelta(days=days))
    if len(recent) < MIN_CUSTOMERS:
        raise SystemExit(
            f"Only {len(recent)} predictions in the last {days} days. "
            f"At least {MIN_CUSTOMERS} are needed for a fair comparison."
        )

    table = measure_drift(Reference.from_json(path.read_text(encoding="utf-8")), recent)
    print(f"{len(recent):,} customers scored in the last {days} days\n")
    print(table.round({"psi": 3}).to_string(index=False))
    print(f"\n{advice(table)}")


if __name__ == "__main__":
    main()
