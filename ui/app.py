"""Streamlit interface for the Iris Classifier API."""

import os

import requests
import streamlit as st


API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

st.set_page_config(
    page_title="Iris Classifier",
    page_icon="🌸",
    layout="centered",
)

st.title("🌸 Iris Flower Classifier")
st.write(
    "Enter the four flower measurements in centimetres. "
    "The API will predict the Iris species and save the inference."
)

with st.form("iris_measurements"):
    left, right = st.columns(2)
    with left:
        sepal_length = st.number_input(
            "Sepal length (cm)", min_value=0.1, max_value=10.0,
            value=5.1, step=0.1, format="%.1f",
        )
        sepal_width = st.number_input(
            "Sepal width (cm)", min_value=0.1, max_value=10.0,
            value=3.5, step=0.1, format="%.1f",
        )
    with right:
        petal_length = st.number_input(
            "Petal length (cm)", min_value=0.1, max_value=10.0,
            value=1.4, step=0.1, format="%.1f",
        )
        petal_width = st.number_input(
            "Petal width (cm)", min_value=0.1, max_value=10.0,
            value=0.2, step=0.1, format="%.1f",
        )

    submitted = st.form_submit_button(
        "Predict Iris species", type="primary", use_container_width=True
    )

if submitted:
    payload = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }

    try:
        with st.spinner("Sending measurements to the classifier..."):
            response = requests.post(
                f"{API_URL}/predict",
                json=payload,
                timeout=15,
            )
        response.raise_for_status()
        result = response.json()
        species = result["prediction"]

        st.success(f"Predicted species: **{species.title()}**")
        st.caption(f"Inference record #{result['inference_id']} saved successfully.")
    except requests.exceptions.ConnectionError:
        st.error(
            "Could not connect to the API. Make sure the Docker Compose stack is running."
        )
    except requests.exceptions.Timeout:
        st.error("The API request timed out. Please try again.")
    except requests.exceptions.HTTPError as exc:
        detail = "The API returned an error."
        try:
            detail = response.json().get("detail", detail)
        except (ValueError, AttributeError):
            pass
        st.error(f"Prediction failed: {detail}")
    except (KeyError, ValueError):
        st.error("The API returned an unexpected response. Please check the API logs.")

with st.expander("About the Iris classes"):
    st.markdown(
        "- **Setosa**\n"
        "- **Versicolor**\n"
        "- **Virginica**"
    )

st.caption(f"API endpoint: `{API_URL}`")
