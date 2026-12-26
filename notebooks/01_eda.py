"""Exploratory analysis of the Telco customer churn dataset.

Run it with: uv run python notebooks/01_eda.py

Findings
--------
1. One row is one customer: 7,043 rows, 7,043 unique IDs, no duplicates.
2. 26.5% of customers churned. Always predicting "No" would score 73.5% accuracy and catch
   no churners, so accuracy is the wrong main metric.
3. TotalCharges loads as text because 11 values are blank. Those are exactly the customers
   with tenure 0: they are new and haven't been billed yet.
4. TotalCharges is almost the same as tenure x MonthlyCharges (correlation above 0.999).
5. "No internet service" repeats InternetService, and "No phone service" repeats PhoneService.
6. The strongest signals are Contract, tenure, InternetService and PaymentMethod. The weakest
   are gender and PhoneService.
7. Fibre customers churn more than DSL customers within every contract type, so contract
   length alone doesn't explain the difference. This is a pattern, not proof of cause.

Decisions
---------
1. Blank TotalCharges: fill with 0. It is the true value for a customer who hasn't been
   billed, and the API must be able to score new customers.
2. TotalCharges: keep it in the cleaned data, but leave it out of the features in Stage 3,
   because tenure and MonthlyCharges already carry the information.
3. "No internet service" and "No phone service": merge into "No".
4. Costs: assume a missed churner costs more than a wasted discount, so favour recall. The
   dataset has no cost figures, so Stage 3 has to set the decision threshold explicitly.
5. customerID: never a feature. Its uniqueness is checked in validate.py.

Limitation: the dataset doesn't say when each column was recorded, so we can't confirm that
every value was known before the customer left.
"""

import pandas as pd

from churn.data.load import load_raw
from churn.data.schema import ID_COL, INTERNET_ADD_ON_COLS, TARGET_COL

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 160)


def print_section(title: str) -> None:
    """Print a formatted section header."""
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def check_structure_and_quality(df: pd.DataFrame) -> pd.DataFrame:
    """Run structural, duplicate, and disguised-missing-value checks.

    Returns a working copy with a parsed numeric `TotalCharges_num` column.
    """
    working_df = df.copy()

    print_section("1. DATASET OVERVIEW")
    print(f"Shape: {working_df.shape[0]:,} rows x {working_df.shape[1]} columns")
    print("\nFirst 5 rows:")
    print(working_df.head())
    print("\nLast 5 rows:")
    print(working_df.tail())
    print("\nData types:")
    print(working_df.dtypes)

    print_section("2. DATA QUALITY & DUPLICATES")
    print(f"Full-row duplicates: {working_df.duplicated().sum()}")
    print(f"Duplicate {ID_COL}s: {working_df[ID_COL].duplicated().sum()}")
    print("\nRaw missing values per column:")
    raw_nulls = working_df.isna().sum()
    print(raw_nulls[raw_nulls > 0] if raw_nulls.any() else "None (0 raw NaNs)")

    # TotalCharges is stored as text because some values are blank
    working_df["TotalCharges_num"] = pd.to_numeric(working_df["TotalCharges"], errors="coerce")
    coerced_mask = working_df["TotalCharges_num"].isna()
    print(f"\nDisguised missing values in TotalCharges: {coerced_mask.sum()}")
    if coerced_mask.any():
        print(
            working_df.loc[
                coerced_mask,
                [ID_COL, "tenure", "MonthlyCharges", "TotalCharges", TARGET_COL],
            ]
        )

    print("\nUnique values per column:")
    print(working_df.nunique())

    return working_df


def check_target_distribution(df: pd.DataFrame, target: str = TARGET_COL) -> None:
    """Inspect class balance of the target variable."""
    print_section("3. TARGET DISTRIBUTION")
    counts = df[target].value_counts(dropna=False)
    props = df[target].value_counts(normalize=True, dropna=False).mul(100).round(2)
    summary = pd.DataFrame({"count": counts, "percent": props})
    print(summary)


def summarize_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Summarize numeric and categorical features and return column lists."""
    num_cols = ["tenure", "MonthlyCharges", "TotalCharges_num"]
    exclude_cols = {ID_COL, TARGET_COL, "TotalCharges", *num_cols}
    cat_cols = [col for col in df.columns if col not in exclude_cols]

    print_section("4. NUMERIC FEATURE SUMMARY & CORRELATIONS")
    print(df[num_cols].describe().round(2))
    print("\nPearson correlation matrix:")
    print(df[num_cols].corr().round(3))

    print_section("5. CATEGORICAL FEATURE SUMMARY")
    for col in cat_cols:
        counts = df[col].value_counts(dropna=False)
        props = df[col].value_counts(normalize=True, dropna=False).mul(100).round(1)
        summary = pd.DataFrame({"count": counts, "percent": props})
        print(f"\n--- {col} ---")
        print(summary)

    return num_cols, cat_cols


def analyze_bivariate(
    df: pd.DataFrame,
    num_cols: list[str],
    cat_cols: list[str],
    target: str = TARGET_COL,
) -> None:
    """Compare numeric and categorical features against the target variable."""
    print_section("6. BIVARIATE ANALYSIS: NUMERIC FEATURES VS CHURN")
    grouped = df.groupby(target)[num_cols].agg(["mean", "median", "std"]).round(2)
    print(grouped.T)

    print_section("7. BIVARIATE ANALYSIS: CHURN RATE BY CATEGORICAL FEATURE")
    for col in cat_cols:
        ct = (
            pd.crosstab(df[col], df[target], normalize="index")
            .mul(100)
            .round(1)
            .sort_values(by="Yes", ascending=False)
        )
        print(f"\n--- Churn rate (%) by {col} ---")
        print(ct)


def check_redundant_columns(df: pd.DataFrame) -> None:
    """Find columns that repeat what other columns already say."""
    print_section("8. REDUNDANT COLUMNS")
    estimate = df["tenure"] * df["MonthlyCharges"]
    print(
        f"TotalCharges vs tenure x MonthlyCharges: r = {estimate.corr(df['TotalCharges_num']):.4f}"
    )

    no_internet = df["InternetService"].eq("No")
    for col in INTERNET_ADD_ON_COLS:
        same = df[col].eq("No internet service").equals(no_internet)
        print(f"{col}: 'No internet service' matches InternetService = No: {same}")

    same = df["MultipleLines"].eq("No phone service").equals(df["PhoneService"].eq("No"))
    print(f"MultipleLines: 'No phone service' matches PhoneService = No: {same}")


def analyze_interactions(df: pd.DataFrame, target: str = TARGET_COL) -> None:
    """Check whether the main signals hold up when combined."""
    churned = df[target].eq("Yes").mul(100)

    print_section("9. CHURN RATE (%) BY TENURE")
    bands = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
    )
    by_tenure = churned.groupby(bands, observed=True).agg(["mean", "size"])
    print(by_tenure.rename(columns={"mean": "churn_rate", "size": "customers"}).round(1))

    print_section("10. CHURN RATE (%) BY CONTRACT AND INTERNET SERVICE")
    contract, internet = df["Contract"], df["InternetService"]
    print(pd.crosstab(contract, internet, values=churned, aggfunc="mean").round(1))
    print("\nCustomers in each group:")
    print(pd.crosstab(contract, internet))


def main() -> None:
    data = load_raw()
    data = check_structure_and_quality(data)
    check_target_distribution(data)
    num_cols, cat_cols = summarize_features(data)
    analyze_bivariate(data, num_cols, cat_cols)
    check_redundant_columns(data)
    analyze_interactions(data)


if __name__ == "__main__":
    main()
