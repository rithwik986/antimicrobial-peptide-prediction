import matplotlib.pyplot as plt

# Evaluation metrics from your model
metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "MCC", "AUC"]

values = [
    0.7875,   # Accuracy
    0.821,    # Precision
    0.742,    # Recall
    0.780,    # F1
    0.58,     # MCC
    0.862     # AUC
]

plt.figure(figsize=(8,5))

bars = plt.bar(metrics, values)

plt.ylim(0,1)
plt.ylabel("Score")
plt.title("Performance Evaluation Metrics of the Proposed AMP Prediction Model")

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, round(yval,3), ha='center')

plt.tight_layout()

plt.savefig("evaluation_metrics.png", dpi=300)

plt.show()