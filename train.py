import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt

# Load Data
df = pd.read_csv("data/rainfalldata.csv")

# Features
features = [
    "temperature",
    "relative humidity",
    "wind speed",
    "precipitation"
]

data = df[features].values

# Scaling
scaler = MinMaxScaler()
scaled_data = scaler.fit_transform(data)

# Create Sequences
sequence_length = 12

X = []
y = []

for i in range(len(scaled_data) - sequence_length):
    X.append(scaled_data[i:i+sequence_length])
    y.append(scaled_data[i+sequence_length, 3])

X = np.array(X)
y = np.array(y)

# Train Test Split
train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

# Tensor Conversion
X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1,1)
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1,1)

train_loader = DataLoader(
    TensorDataset(X_train,y_train),
    batch_size=16,
    shuffle=True
)

# LSTM Model
class RainfallLSTM(nn.Module):
    def __init__(self):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=4,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            dropout=0.2
        )

        self.fc = nn.Linear(64,1)

    def forward(self,x):
        out,_ = self.lstm(x)
        out = out[:,-1,:]
        out = self.fc(out)
        return out

model = RainfallLSTM()

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training
epochs = 50

losses = []

for epoch in range(epochs):

    model.train()

    epoch_loss = 0

    for X_batch,y_batch in train_loader:

        optimizer.zero_grad()

        output = model(X_batch)

        loss = criterion(output,y_batch)

        loss.backward()

        optimizer.step()

        epoch_loss += loss.item()

    losses.append(epoch_loss)

    print(f"Epoch {epoch+1}/{epochs} Loss: {epoch_loss:.4f}")

# Save Model
torch.save(model.state_dict(),"models/rainfall_lstm.pth")

# Plot Loss
plt.figure(figsize=(8,5))
plt.plot(losses)
plt.title("Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.savefig("outputs/loss_curve.png")

# Evaluation
model.eval()

with torch.no_grad():
    predictions = model(X_test).numpy()

mae = mean_absolute_error(y_test,predictions)
rmse = np.sqrt(mean_squared_error(y_test,predictions))
r2 = r2_score(y_test,predictions)

print("\nResults")
print("MAE :",mae)
print("RMSE:",rmse)
print("R2  :",r2)

plt.figure(figsize=(10,5))
plt.plot(y_test.numpy(),label="Actual")
plt.plot(predictions,label="Predicted")
plt.legend()
plt.savefig("outputs/prediction_plot.png")