import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/rainfalldata.csv")

plt.figure(figsize=(10,5))

plt.plot(df["precipitation"])

plt.title("Rainfall Trend")

plt.savefig("outputs/rainfall_trend.png")