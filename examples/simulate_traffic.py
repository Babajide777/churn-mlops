"""Send customers to a running API, to see what the drift check says.

uv run python examples/simulate_traffic.py              # customers like the training data
uv run python examples/simulate_traffic.py --changed    # after a price rise and a fibre campaign
"""

import argparse
import os
from typing import Any

import httpx
import pandas as pd

from app.schemas.prediction import MAX_BATCH_SIZE
from app.services.prediction import TRAINING_COLUMNS
from churn.data.clean import clean
from churn.data.load import load_raw

YES_NO = {"Yes": True, "No": False}


def pretend_the_business_changed(df: pd.DataFrame) -> pd.DataFrame:
    """Prices go up by a fifth, and half of all DSL customers move to fibre."""
    dsl = df[df["InternetService"].eq("DSL")]
    moved = df.index.isin(dsl.sample(frac=0.5, random_state=1).index)
    return df.assign(
        MonthlyCharges=df["MonthlyCharges"] * 1.2,
        InternetService=df["InternetService"].mask(moved, "Fiber optic"),
    )


def to_payload(row: dict[Any, Any]) -> dict[str, object]:
    return {
        field: row[column]
        if field == "internet_service"
        else YES_NO.get(str(row[column]), row[column])
        for field, column in TRAINING_COLUMNS.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changed", action="store_true")
    parser.add_argument("--customers", type=int, default=1000)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()

    df = clean(load_raw()).sample(args.customers, random_state=7)
    if args.changed:
        df = pretend_the_business_changed(df)
    payloads = [to_payload(row) for row in df.to_dict("records")]

    flagged = 0
    for start in range(0, len(payloads), MAX_BATCH_SIZE):
        response = httpx.post(
            f"{args.url}/api/v1/predictions/batch",
            headers={"X-API-Key": os.environ.get("API_KEY", "")},
            json={"customers": payloads[start : start + MAX_BATCH_SIZE]},
            timeout=30,
        )
        response.raise_for_status()
        flagged += sum(p["flagged"] for p in response.json()["predictions"])
    share = flagged / len(payloads)
    print(f"Sent {len(payloads):,} customers; {flagged:,} were flagged ({share:.0%}).")


if __name__ == "__main__":
    main()
