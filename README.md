# Flight Fare Prediction

An educational, end-to-end project for estimating domestic Indian flight fares and auditing AI-generated travel advice against measured model results.

## What is included

- The original Colab notebook in [`notebooks/FlightFarePredictor.ipynb`](notebooks/FlightFarePredictor.ipynb).
- A reusable, tested Python preprocessing and model-evaluation pipeline.
- A command-line entry point and GitHub Actions checks.

On the included dataset, the seeded linear-regression pipeline reproduces a test MAE of about ₹2,011 and R² of 0.560, compared with a ₹3,662 mean-fare baseline MAE.

## Dataset

The source file is included at [`data/flights_raw.csv`](data/flights_raw.csv) and contains 10,683 rows with these columns:

`Airline`, `Date_of_Journey`, `Source`, `Destination`, `Route`, `Dep_Time`, `Arrival_Time`, `Duration`, `Total_Stops`, `Additional_Info`, and `Price`.

The repository owner supplied this file and confirmed authorization to publish it here. Its upstream source and license were not provided; check those terms before reusing or redistributing it elsewhere. The model pipeline does not require `Route` or `Arrival_Time`.

## Setup

Python 3.10 or newer is required.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
```

For notebook plotting and the optional Gemini example:

```bash
python -m pip install -e ".[notebook]"
```

## Evaluate the model

Run the evaluation against the included CSV:

```bash
flight-fare-evaluate --data data/flights_raw.csv
```

The command cleans the rows, performs a seeded 70/30 train/test split, fits a linear-regression pipeline, and reports test MAE/R² alongside a mean-fare baseline. Preprocessing is fitted on training data only; unseen category values are handled safely.

To run the notebook in Colab, upload the expected CSV when prompted by the notebook. The Gemini response is optional and requires a `GOOGLE_API_KEY` Colab secret; analytical model results and the fact-checking exercise do not require the API.

## Model scope and limitations

- Features are airline, route, travel-month, departure hour, duration, and stop count.
- The source notebook's data covers domestic Indian flights from March–June 2019; these results are historical and are not current fare quotes.
- The data has travel dates but no booking dates, so it cannot support advice about when to book.
- The reported MAE is an average absolute error, not a guarantee for each flight.
- This is a learning project, not a booking or financial recommendation service.

## Development

```bash
pytest
ruff check .
```

## License

The project code is licensed under the [MIT License](LICENSE). The CSV is not covered by that code license; its upstream source and license were not provided. Check those terms before reusing or redistributing the dataset.
