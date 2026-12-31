import os
import re

import pandas as pd
import requests
import streamlit as st

from client import Client, plot_learning_curves
from schemas import ExperimentConfig

BASE_URL = os.getenv("BASE_URL", "http://127.0.0.1:8000")
MODEL_OPTIONS = ["Random Forest", "Gradient Boosting"]
MAX_FEATURES_OPTIONS = ["all", "sqrt", "log2", "custom integer", "custom float"]


@st.cache_data
def load_data(file):
    return pd.read_csv(file, nrows=0)


client = Client(BASE_URL)

st.title("Model Training and Prediction")

experiment_option = st.sidebar.selectbox(
    "Experiment", options=["start new"] + client.get_names()
)

if experiment_option == "start new":
    with st.sidebar:
        experiment_name = st.text_input(
            "Experiment name", value="housing_01", max_chars=60
        )
        if experiment_name in client.get_names():
            st.error(
                f"Experiment with name {experiment_name} already exists. Choose a different name."
            )

        model_choice = st.selectbox("Choose a model", options=MODEL_OPTIONS)
        n_estimators = st.number_input(
            "Number of estimators", min_value=1, max_value=500, value=100
        )
        max_depth = st.number_input("Max depth", min_value=1, max_value=60, value=15)
        rate = (
            st.number_input(
                "Learning rate",
                min_value=0.001,
                max_value=1.0,
                value=0.1,
                format="%.3f",
            )
            if model_choice == "Gradient Boosting"
            else 0.1
        )
        max_features = st.selectbox("Max features", options=MAX_FEATURES_OPTIONS)
        if max_features == "custom float":
            max_features = st.number_input(
                "Enter custom value", min_value=0.01, max_value=1.0, format="%.2f"
            )
        elif max_features == "custom integer":
            max_features = st.number_input(
                "Enter custom value", min_value=1, format="%d"
            )

        st.header("Upload Training Data")
        train_file = st.file_uploader("Upload your training CSV file", type=["csv"])

        target_column = None
        if train_file is not None:
            try:
                train_data = load_data(train_file)
            except ValueError:
                st.error("Cannot read the CSV header.")
                st.stop()
            target_column = st.sidebar.selectbox(
                "Select target column", train_data.columns
            )

        submitted = st.button("Register Experiment")

        if submitted:
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,60}", experiment_name):
                st.warning("Use letters, digits, underscores or hyphens.")
            elif experiment_name in client.get_names():
                st.error(
                    f"Cannot register: Experiment '{experiment_name}' already exists!"
                )
            elif train_file is None:
                st.warning("Choose a training CSV first.")
            else:
                experiment_config = ExperimentConfig(
                    name=experiment_name,
                    ml_model=model_choice,
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    max_features=max_features,
                    target_column=target_column,
                    learning_rate=rate,
                )
                try:
                    client.register_experiment(experiment_config, train_file)
                except requests.HTTPError as error:
                    st.error(error.response.json()["detail"])
                    st.stop()
                st.sidebar.success(
                    f"Saved {experiment_config.name}. Refresh and select it to start training."
                )

    st.stop()

experiment_config = client.load_experiment_config(experiment_option)

with st.sidebar:
    st.selectbox(
        "Choose a model",
        options=MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(experiment_config.ml_model),
        disabled=True,
    )
    st.number_input(
        "Number of estimators",
        min_value=1,
        value=experiment_config.n_estimators,
        disabled=True,
    )
    st.number_input(
        "Max depth", min_value=1, value=experiment_config.max_depth, disabled=True
    )
    st.text_input(
        "Max features", value=str(experiment_config.max_features), disabled=True
    )

if client.is_training_needed(experiment_config.name):
    st.info("Train the model to view learning curves and make predictions.")
    if st.button("Train Model"):
        with st.spinner("Training model..."):
            client.train_model(experiment_config.name)
    else:
        st.stop()

st.subheader("Learning Curves")
curves = {experiment_option: client.get_convergence_history(experiment_option)}
with st.expander("Compare other trained experiments"):
    for name in client.get_names():
        if (
            name != experiment_option
            and not client.is_training_needed(name)
            and st.checkbox(name)
        ):
            curves[name] = client.get_convergence_history(name)
st.plotly_chart(plot_learning_curves(curves), use_container_width=True)

st.subheader("Inference on your data")
test_file = st.file_uploader("Upload your test CSV file", type=["csv"])

if test_file is not None:
    try:
        with st.spinner("Making predictions..."):
            predictions = client.predict(experiment_config.name, test_file)
    except requests.HTTPError as error:
        st.error(error.response.json()["detail"])
        st.stop()
    output = pd.DataFrame({"prediction": predictions})
    st.dataframe(output)
    st.download_button(
        "Download predictions", output.to_csv(index=False), "predictions.csv"
    )
