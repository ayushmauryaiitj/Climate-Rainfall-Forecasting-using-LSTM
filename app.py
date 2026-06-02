import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="Climate Rainfall Forecasting",
    layout="wide"
)

st.title("🌧 Climate Rainfall Forecasting using Deep LSTM")

st.markdown("""
This project predicts future rainfall patterns using
Deep Learning (LSTM) and historical climate data.

### Features Used
- Temperature
- Relative Humidity
- Wind Speed
- Historical Rainfall

### Model
- 2 Layer LSTM
- PyTorch
- Time Series Forecasting

### Evaluation
- MAE
- RMSE
- R² Score
""")

st.subheader("Training Loss")

st.image("outputs/loss_curve.png")

st.subheader("Actual vs Predicted Rainfall")

st.image("outputs/prediction_plot.png")

st.subheader("Historical Rainfall Trend")
st.image("outputs/rainfall_trend.png")

st.subheader("Training Loss")
st.image("outputs/loss_curve.png")

st.subheader("Actual vs Predicted")
st.image("outputs/prediction_plot.png")

st.metric("R² Score", "0.64")
st.metric("RMSE", "0.116")
st.metric("MAE", "0.076")