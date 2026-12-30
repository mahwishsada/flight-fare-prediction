import math

import pandas as pd
import pytest

from flight_fare_prediction.model import (
    clean_flights,
    parse_duration,
    train_and_evaluate,
)


def _row(index: int, *, airline: str = "IndiGo", price: int | None = None) -> dict:
    return {
        "Airline": airline,
        "Date_of_Journey": f"{index % 28 + 1:02d}/0{index % 4 + 3}/2019",
        "Source": "Banglore",
        "Destination": "New Delhi",
        "Dep_Time": f"{index % 24:02d}:15",
        "Duration": f"{index % 5 + 1}h 30m",
        "Total_Stops": "non-stop" if index % 2 == 0 else "1 stop",
        "Additional_Info": "No info",
        "Price": price if price is not None else 4000 + index * 100,
    }


@pytest.mark.parametrize(
    ("text", "expected"),
    [("2h 50m", 2 + 50 / 60), ("19h", 19), ("45m", 0.75)],
)
def test_parse_duration(text: str, expected: float) -> None:
    assert parse_duration(text) == pytest.approx(expected)


def test_parse_duration_rejects_unrecognized_input() -> None:
    with pytest.raises(ValueError, match="Unrecognized flight duration"):
        parse_duration("overnight")


def test_clean_flights_deduplicates_filters_and_engineers_features() -> None:
    rows = [_row(i) for i in range(6)]
    rows.extend([rows[0], _row(7, airline="Jet Airways Business")])
    frame = pd.DataFrame(rows)

    cleaned = clean_flights(frame)

    assert len(cleaned) == 6
    assert cleaned["Source"].eq("Bengaluru").all()
    assert cleaned["Destination"].eq("Delhi").all()
    assert cleaned.loc[1, "stops"] == 1
    assert cleaned.loc[0, "duration_hours"] == pytest.approx(1.5)
    assert cleaned.loc[0, "month"] == 3
    assert cleaned.loc[0, "dep_hour"] == 0
    assert cleaned.loc[0, "route"] == "Bengaluru to Delhi"
    assert len(frame) == 8


def test_clean_flights_rejects_missing_required_columns() -> None:
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_flights(pd.DataFrame({"Airline": ["IndiGo"]}))


def test_train_evaluate_uses_holdout_and_handles_unseen_categories() -> None:
    flights = pd.DataFrame(
        [
            _row(i, airline=("IndiGo" if i < 18 else "New Airline"))
            for i in range(24)
        ]
    )
    cleaned = clean_flights(flights)

    result = train_and_evaluate(cleaned, test_size=0.25, random_state=42)

    assert result.train_rows == 18
    assert result.test_rows == 6
    assert result.baseline_mae >= 0
    assert result.model_mae >= 0
    assert math.isfinite(result.model_r2)
    model_features = [
        "duration_hours",
        "stops",
        "month",
        "dep_hour",
        "Airline",
        "route",
    ]
    assert result.model.predict(cleaned[model_features]).shape == (24,)


def test_train_evaluate_rejects_invalid_test_size() -> None:
    with pytest.raises(ValueError, match="test_size"):
        train_and_evaluate(
            clean_flights(pd.DataFrame([_row(i) for i in range(4)])),
            test_size=1,
        )
