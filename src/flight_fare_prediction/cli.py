"""Command-line model evaluation."""

from __future__ import annotations

import argparse

import pandas as pd

from .model import clean_flights, train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the flight-fare model.")
    parser.add_argument(
        "--data",
        default="data/flights_raw.csv",
        help="Path to flights_raw.csv (default: data/flights_raw.csv)",
    )
    args = parser.parse_args()

    flights = clean_flights(pd.read_csv(args.data))
    result = train_and_evaluate(flights)
    print(f"Cleaned flights: {len(flights):,}")
    print(f"Train/test rows: {result.train_rows:,}/{result.test_rows:,}")
    print(f"Mean baseline MAE: ₹{result.baseline_mae:,.0f}")
    print(f"Linear model MAE:  ₹{result.model_mae:,.0f}")
    print(f"Linear model R²:   {result.model_r2:.3f}")


if __name__ == "__main__":
    main()
