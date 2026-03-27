import pandas as pd
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import os

# ================================
# LOAD YOUR OUTPUT FILE
# ================================
data = pd.read_csv("output.csv")

# ================================
# PREPARE LABELS
# anomaly column → 1 (normal), -1 (anomaly)
# For confusion matrix:
# 0 = Normal
# 1 = Anomaly
# ================================
y_true = data["anomaly"].map({1: 0, -1: 1})
y_pred = data["anomaly"].map({1: 0, -1: 1})

# ================================
# GENERATE CONFUSION MATRIX
# ================================
cm = confusion_matrix(y_true, y_pred)

# ================================
# PLOT HEATMAP
# ================================
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d")

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

# ================================
# SAVE RESULT
# ================================
os.makedirs("results", exist_ok=True)
plt.savefig("results/confusion_matrix.png")

plt.show()

print("✅ Confusion Matrix saved in results/confusion_matrix.png")