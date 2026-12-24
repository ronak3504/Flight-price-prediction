"""Streamlit app: streamlit run app.py"""

import os
from datetime import date, timedelta
from pathlib import Path

import streamlit as st

from flight_price.config import METADATA_FILE, MODEL_DIR, MODEL_FILE
from flight_price.predict import (
    Flight,
    InvalidFlightError,
    ModelLoadError,
    ModelNotFoundError,
    PricePredictor,
)

STOPS_LABELS = {"zero": "Non-stop", "one": "1 stop", "two_or_more": "2+ stops"}
model_dir = Path(os.environ.get("FLIGHT_MODEL_DIR", MODEL_DIR))


@st.cache_resource(show_spinner="Loading model...")
def load_predictor(directory: str, version: tuple) -> PricePredictor:
    """`version` changes when the model is retrained, which refreshes the cache."""
    return PricePredictor.load(Path(directory))


def artifact_version() -> tuple:
    paths = (model_dir / MODEL_FILE, model_dir / METADATA_FILE)
    return tuple(p.stat().st_mtime_ns if p.is_file() else None for p in paths)


def pretty(value: str) -> str:
    return STOPS_LABELS.get(value, value.replace("_", " "))


st.set_page_config(page_title="Flight Price Predictor", page_icon="✈️")
st.title("Flight Price Predictor")
st.caption(
    "Airline and city names are fictional because the dataset is anonymised. "
    "Prices are in the dataset's own unit, not live fares."
)

try:
    predictor = load_predictor(str(model_dir), artifact_version())
except ModelNotFoundError:
    st.warning("No trained model found yet.")
    st.markdown("Add the dataset as `data/train.csv`, train the model, then reload this page:")
    st.code("python -m flight_price.train", language="bash")
    st.stop()
except ModelLoadError as exc:
    st.error(str(exc))
    st.stop()

inputs = predictor.inputs
options = inputs["options"]
first_day, last_day = inputs["days_left"]
today = date.today()

left, right = st.columns(2)
source = left.selectbox("From", options["source_city"])
destination = right.selectbox(
    "To", [c for c in options["destination_city"] if c != source]
)
airline = left.selectbox("Airline", options["airline"])
flight_class = right.selectbox("Class", options["flight_class"])
departure = left.selectbox("Departure time", options["departure_time"], format_func=pretty)
arrival = right.selectbox("Arrival time", options["arrival_time"], format_func=pretty)
stops = left.selectbox("Stops", options["stops"], format_func=pretty)
travel_date = right.date_input(
    "Travel date",
    value=today + timedelta(days=min(max(14, first_day), last_day)),
    min_value=today + timedelta(days=first_day),
    max_value=today + timedelta(days=last_day),
    help="Only the number of days until departure affects the price.",
)
duration = None
if st.checkbox("I know the flight duration"):
    low, high = inputs["duration"]
    duration = st.number_input(
        "Duration (hours)", min_value=low, max_value=high, value=low, step=0.25
    )

if st.button("Predict price", type="primary"):
    try:
        result = predictor.predict(
            Flight(
                airline=airline,
                source_city=source,
                destination_city=destination,
                departure_time=departure,
                arrival_time=arrival,
                stops=stops,
                flight_class=flight_class,
                days_left=(travel_date - today).days,
                duration=duration,
            )
        )
    except InvalidFlightError as exc:
        st.error(str(exc))
    else:
        st.metric("Predicted price", f"{result.price:,.0f}")
        if result.typical_error is not None:
            st.caption(
                f"On unseen {flight_class} flights, predictions were off by "
                f"{result.typical_error:,.0f} on average."
            )
        for message in result.warnings:
            st.warning(message)

metrics = predictor.metadata["metrics"]
with st.expander("About the model"):
    st.write(
        f"Model: {metrics['model'].replace('_', ' ')}, trained on {metrics['rows']:,} flights. "
        f"Scores below come from {metrics['holdout_rows']:,} flights held out from model selection."
    )
    for col, (label, text) in zip(
        st.columns(3),
        [
            ("R²", f"{metrics['holdout']['r2']:.3f}"),
            ("RMSE", f"{metrics['holdout']['rmse']:,.0f}"),
            ("MAE", f"{metrics['holdout']['mae']:,.0f}"),
        ],
    ):
        col.metric(label, text)
