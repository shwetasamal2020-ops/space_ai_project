import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.title("🚀 AI Mission Control Dashboard")

# Load data
data = pd.read_csv("output.csv")

st.write("### 📊 Dataset Preview")
st.dataframe(data.head())

# Show anomaly count
st.write("### 🚨 Anomaly Summary")
st.write(data["anomaly_label"].value_counts())

# Plot sensor data
st.write("### 📈 Sensor Data Visualization")

fig, ax = plt.subplots()

normal = data[data["anomaly"] == 1]
anomaly = data[data["anomaly"] == -1]

ax.plot(normal["sensor_1"][:200], label="Normal")
ax.scatter(anomaly.index[:50], anomaly["sensor_1"][:50],
           label="Anomaly", marker="o")

ax.legend()
ax.set_title("Sensor 1 Monitoring")

st.pyplot(fig)

# Decision display
st.write(" AI Decision System Output")
st.dataframe(data[["sensor_1", "anomaly_label", "decision"]].head(20))