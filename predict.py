import torch
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from train import RainfallLSTM

df = pd.read_csv("data/rainfalldata.csv")

features = [
    "temperature",
    "relative humidity",
    "wind speed",
    "precipitation"
]

data = df[features].values

scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

sequence_length = 12

last_sequence = scaled_data[-sequence_length:]

X = torch.tensor(
    last_sequence.reshape(1, sequence_length, 4),
    dtype=torch.float32
)

model = RainfallLSTM()

model.load_state_dict(
    torch.load("models/rainfall_lstm.pth")
)

model.eval()

with torch.no_grad():
    prediction = model(X)

print("Next Month Rainfall Prediction:")
print(prediction.item())