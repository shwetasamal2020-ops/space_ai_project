import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# STEP 1: Load dataset
file_path = "train_FD001.txt"   # change if needed
data = pd.read_csv(file_path, sep=" ", header=None)

# STEP 2: Clean data
data = data.dropna(axis=1)

# STEP 3: Add column names
cols = ["engine_id", "cycle"] + [f"sensor_{i}" for i in range(1, len(data.columns)-1)]
data.columns = cols

print("Data Loaded ")
print(data.head())

# STEP 4: Select sensor data
sensor_data = data.iloc[:, 2:]

# STEP 5: Normalize data
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scaled_data = scaler.fit_transform(sensor_data)

# STEP 6: Train anomaly detection model
from sklearn.ensemble import IsolationForest
model = IsolationForest(n_estimators=100, contamination=0.05, random_state=42)
model.fit(scaled_data)

# STEP 7: Predict anomalies
data["anomaly"] = model.predict(scaled_data)

# STEP 8: Label output
data["anomaly_label"] = data["anomaly"].map({1: "Normal ", -1: "Anomaly "})

print("\nAnomaly Result:")
print(data["anomaly_label"].value_counts())

# STEP 9: Visualization
plt.figure(figsize=(10,5))

normal = data[data["anomaly"] == 1]
anomaly = data[data["anomaly"] == -1]

plt.plot(normal["sensor_1"][:200], label="Normal")
plt.scatter(anomaly.index[:50], anomaly["sensor_1"][:50],
            label="Anomaly", marker="o")

plt.legend()
plt.title("Anomaly Detection Output")
plt.show()

# STEP 10: Save output
data.to_csv("output.csv", index=False)

print("\n Project Completed! Output saved as output.csv")
# ================= TIME SERIES FORECASTING =================

from sklearn.linear_model import LinearRegression

# Use cycle as time
X = data["cycle"].values.reshape(-1, 1)
y = data["sensor_1"].values   # predicting sensor_1

# Train model
model_lr = LinearRegression()
model_lr.fit(X, y)

# Predict future (next 50 cycles)
future_cycles = np.arange(data["cycle"].max()+1, data["cycle"].max()+51).reshape(-1, 1)
future_predictions = model_lr.predict(future_cycles)

# ================= VISUALIZATION =================
import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))

# Original data
plt.plot(data["cycle"][:200], data["sensor_1"][:200], label="Original Data")

# Future prediction
plt.plot(future_cycles, future_predictions, label="Forecast", linestyle="dashed")

plt.legend()
plt.title("Time Series Forecasting (Sensor 1)")
plt.xlabel("Cycle")
plt.ylabel("Sensor Value")
plt.show()
sensor_mean = data["sensor_1"].mean()

def decision_system(row):
    if row["anomaly"] == -1:
        if row["sensor_1"] > sensor_mean:
            return "CRITICAL 🚨 - Shutdown System"
        else:
            return "WARNING ⚠️ - Check System"
    else:
        return "NORMAL "

data["decision"] = data.apply(decision_system, axis=1)
# SAVE FINAL OUTPUT
data.to_csv("output.csv", index=False)

print(" Output file created successfully!")