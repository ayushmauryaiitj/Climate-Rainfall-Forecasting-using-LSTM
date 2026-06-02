# 🌧 Climate Rainfall Forecasting using Deep LSTM Networks

## 📌 Project Overview

This project focuses on forecasting future rainfall patterns using Deep Learning and historical climate data.

A stacked Long Short-Term Memory (LSTM) neural network was developed using PyTorch to learn temporal relationships between multiple climate variables and predict future precipitation values.

The project demonstrates the application of Deep Learning for Climate Data Analysis and Time-Series Forecasting.

---

## 🚀 Live Demo

Streamlit App:

https://climate-rainfall-forecasting-using-lstm.streamlit.app/

---

## 🎯 Problem Statement

Accurate rainfall forecasting plays a crucial role in:

- Agriculture Planning
- Water Resource Management
- Climate Risk Assessment
- Environmental Monitoring
- Disaster Preparedness

Traditional statistical methods often struggle to capture complex temporal dependencies present in climate data.

This project explores the use of Deep LSTM Networks for rainfall prediction using historical meteorological observations.

---

## 📊 Dataset Information

The dataset contains approximately 384 monthly climate observations.

### Features

| Feature | Description |
|----------|------------|
| Temperature | Monthly average temperature |
| Relative Humidity | Monthly humidity level |
| Wind Speed | Monthly average wind speed |
| Precipitation | Monthly rainfall amount |

---

## 🛠 Technology Stack

### Programming Language

- Python

### Libraries

- Pandas
- NumPy
- Matplotlib
- Scikit-Learn
- PyTorch
- Streamlit

### Machine Learning

- Deep Learning
- LSTM Networks
- Time-Series Forecasting

---

## 🔬 Methodology

### 1. Data Collection

Climate dataset containing meteorological observations was loaded and analyzed.

### 2. Data Preprocessing

- Feature Selection
- Missing Value Handling
- Min-Max Scaling
- Sequence Generation

### 3. Time-Series Construction

Sliding Window Technique was used to convert the climate data into sequential training samples.

Sequence Length:

```text
12 Months
```

### 4. Deep Learning Model

Architecture:

```text
Input Layer
      ↓
LSTM Layer (64 Units)
      ↓
Dropout (0.2)
      ↓
LSTM Layer (64 Units)
      ↓
Fully Connected Layer
      ↓
Rainfall Prediction
```

### 5. Model Training

Loss Function:

```text
Mean Squared Error (MSE)
```

Optimizer:

```text
Adam Optimizer
```

Epochs:

```text
50
```

---

## 📈 Exploratory Data Analysis

### Historical Rainfall Trend

The project includes visualization of long-term rainfall patterns to understand seasonality and variability.

Generated Output:

- Rainfall Trend Graph

---

## 📉 Model Evaluation

Evaluation Metrics Used:

### Mean Absolute Error (MAE)

Measures average prediction error.

### Root Mean Squared Error (RMSE)

Measures prediction accuracy while penalizing larger errors.

### R² Score

Measures how well the model explains rainfall variability.

### Results

| Metric | Value |
|----------|--------|
| MAE | 0.076 |
| RMSE | 0.116 |
| R² Score | 0.64 |

---

## 📷 Generated Outputs

The project automatically generates:

### Training Loss Curve

Shows convergence of the LSTM model during training.

### Actual vs Predicted Rainfall

Compares model predictions against observed rainfall values.

### Historical Rainfall Trend

Visualizes rainfall patterns across the dataset.

---

## 🌐 Streamlit Dashboard

Interactive dashboard developed using Streamlit.

Features:

- Climate Data Visualization
- Historical Rainfall Trends
- Training Performance Visualization
- Actual vs Predicted Comparison
- Forecast Presentation

---

## 📂 Project Structure

```text
Climate-Rainfall-Forecasting-using-LSTM
│
├── data
│   └── rainfalldata.csv
│
├── models
│   └── rainfall_lstm.pth
│
├── outputs
│   ├── loss_curve.png
│   ├── prediction_plot.png
│   └── rainfall_trend.png
│
├── train.py
├── predict.py
├── eda.py
├── app.py
├── requirements.txt
└── README.md
```

---

## ▶️ Installation

Clone Repository

```bash
git clone https://github.com/ayushmauryaiitj/Climate-Rainfall-Forecasting-using-LSTM.git
```

Move to project folder

```bash
cd Climate-Rainfall-Forecasting-using-LSTM
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

Train Model

```bash
python train.py
```

Generate EDA Visualizations

```bash
python eda.py
```

Run Prediction

```bash
python predict.py
```

Launch Dashboard

```bash
streamlit run app.py
```

---

## 🔮 Future Improvements

- Transformer-Based Forecasting
- Multi-Step Rainfall Prediction
- Climate Risk Analytics
- Flood Prediction Module
- Drought Prediction Module
- Real-Time Weather API Integration

---

## 👨‍💻 Author

Ayush Maurya

B.S. Applied AI & Data Science

Indian Institute of Technology Jodhpur

GitHub:
https://github.com/ayushmauryaiitj

LinkedIn:
https://linkedin.com/in/ayushmauryaiitj

---

## ⭐ Project Highlights

✅ Deep Learning Application

✅ Climate Data Analytics

✅ Time-Series Forecasting

✅ PyTorch Implementation

✅ Streamlit Deployment

✅ Research-Oriented Workflow

✅ End-to-End Machine Learning Pipeline