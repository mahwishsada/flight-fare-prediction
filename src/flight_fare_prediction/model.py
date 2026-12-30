"""Data preparation and evaluation for the flight-fare regression model."""

from __future__ import annotations

import re
from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

NUMERIC_FEATURES = ["duration_hours", "stops", "month", "dep_hour"]
CATEGORICAL_FEATURES = ["Airline", "route"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
REQUIRED_COLUMNS = [
    "Airline",
    "Date_of_Journey",
    "Source",
    "Destination",
    "Dep_Time",
    "Duration",
    "Total_Stops",
    "Additional_Info",
    "Price",
]


@dataclass(frozen=True)
class Evaluation:
    """Fitted model and holdout metrics."""

    model: Pipeline
    baseline_mae: float
    model_mae: float
    model_r2: float
    train_rows: int
    test_rows: int


def parse_duration(value: str) -> float:
    """Convert a duration such as ``2h 50m`` or ``45m`` to hours."""
    if not isinstance(value, str):
        raise ValueError(f"Duration must be text, got {value!r}")

    hours = re.search(r"(\d+)\s*h", value, flags=re.IGNORECASE)
    minutes = re.search(r"(\d+)\s*m", value, flags=re.IGNORECASE)
    if hours is None and minutes is None:
        raise ValueError(f"Unrecognized flight duration: {value!r}")

    total_minutes = (int(hours.group(1)) * 60 if hours else 0) + (
        int(minutes.group(1)) if minutes else 0
    )
    return total_minutes / 60


def _parse_stops(value: str) -> int:
    normalized = str(value).strip().lower()
    if normalized in {"non-stop", "nonstop"}:
        return 0

    match = re.fullmatch(r"(\d+)\s+stops?", normalized)
    if match is None:
        raise ValueError(f"Unrecognized stop count: {value!r}")
    return int(match.group(1))


def clean_flights(frame: pd.DataFrame) -> pd.DataFrame:
    """Clean source rows and create model features without mutating ``frame``."""
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {', '.join(missing_columns)}")

    flights = frame.drop_duplicates().dropna(subset=REQUIRED_COLUMNS).copy()
    non_economy = flights["Airline"].str.contains(
        r"Business|Premium|Trujet", case=False, na=False
    ) | flights["Additional_Info"].str.fullmatch(
        r"Business class", case=False, na=False
    )
    flights = flights.loc[~non_economy].copy()

    flights["Source"] = flights["Source"].replace({"Banglore": "Bengaluru"})
    flights["Destination"] = flights["Destination"].replace(
        {"Banglore": "Bengaluru", "New Delhi": "Delhi"}
    )

    dates = pd.to_datetime(
        flights["Date_of_Journey"], format="%d/%m/%Y", errors="coerce"
    )
    if dates.isna().any():
        raise ValueError("Date_of_Journey contains values outside DD/MM/YYYY format")

    dep_hours = flights["Dep_Time"].str.extract(r"^(\d{1,2}):\d{2}", expand=False)
    if dep_hours.isna().any() or (~dep_hours.astype(int).between(0, 23)).any():
        raise ValueError("Dep_Time must contain valid 24-hour times such as 16:00")

    flights["duration_hours"] = flights["Duration"].map(parse_duration)
    flights["stops"] = flights["Total_Stops"].map(_parse_stops)
    flights["month"] = dates.dt.month
    flights["dep_hour"] = dep_hours.astype(int)
    flights["route"] = flights["Source"] + " to " + flights["Destination"]

    prices = pd.to_numeric(flights["Price"], errors="coerce")
    if prices.isna().any() or (prices < 0).any():
        raise ValueError("Price must contain non-negative numeric fares")
    flights["Price"] = prices
    return flights.reset_index(drop=True)


def _make_model() -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", drop="first"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            ("regression", LinearRegression()),
        ]
    )


def train_and_evaluate(
    flights: pd.DataFrame,
    *,
    test_size: float = 0.3,
    random_state: int = 42,
) -> Evaluation:
    """Fit on a seeded training split and score against a mean-fare baseline."""
    if len(flights) < 2:
        raise ValueError("At least two cleaned flights are required")
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")
    missing = sorted(set(FEATURES + ["Price"]) - set(flights.columns))
    if missing:
        raise ValueError(f"Missing model columns: {', '.join(missing)}")

    train, test = train_test_split(
        flights, test_size=test_size, random_state=random_state
    )
    model = _make_model()
    model.fit(train[FEATURES], train["Price"])
    predictions = model.predict(test[FEATURES])
    baseline_predictions = [float(train["Price"].mean())] * len(test)

    return Evaluation(
        model=model,
        baseline_mae=float(mean_absolute_error(test["Price"], baseline_predictions)),
        model_mae=float(mean_absolute_error(test["Price"], predictions)),
        model_r2=float(r2_score(test["Price"], predictions)),
        train_rows=len(train),
        test_rows=len(test),
    )
