from pathlib import Path

import pandas as pd

from flight_fare_prediction.model import clean_flights, train_and_evaluate


def test_included_dataset_reproduces_holdout_baseline_improvement() -> None:
    data_path = Path(__file__).parents[1] / "data" / "flights_raw.csv"
    flights = clean_flights(pd.read_csv(data_path))

    result = train_and_evaluate(flights)

    assert len(flights) == 10_438
    assert (result.train_rows, result.test_rows) == (7_306, 3_132)
    assert round(result.baseline_mae) == 3_662
    assert round(result.model_mae) == 2_011
    assert result.model_r2 > 0.55
