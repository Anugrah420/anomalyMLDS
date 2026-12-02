
import json
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Load JSON files
# --------------------------------------------------

with open("outputs/results.json", "r") as f:
    results = json.load(f)

with open("outputs/confusion_matrix.json", "r") as f:
    cm_data = json.load(f)

# Extract values from the actual JSON structure
evaluation = results["evaluation"]

cm = cm_data["matrix"]

TN = cm[0][0]
FP = cm[0][1]
FN = cm[1][0]
TP = cm[1][1]

precision = evaluation["precision"]
recall = evaluation["recall"]
f1 = evaluation["f1"]
accuracy = evaluation["accuracy"]
specificity = evaluation["specificity"]
average_precision = evaluation["average_precision"]

# Create output folder
Path("graphs").mkdir(exist_ok=True)


# --------------------------------------------------
# 2. Confusion Matrix
# --------------------------------------------------

plt.figure(figsize=(7, 6))

plt.imshow(cm, cmap="Blues")

plt.title("Confusion Matrix")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

plt.xticks([0, 1], ["Normal", "Flagged"])
plt.yticks([0, 1], ["Normal", "Flagged"])

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            f"{cm[i][j]:,}",
            ha="center",
            va="center",
            fontsize=15,
            color="black"
        )

plt.colorbar(label="Number of Consumers")
plt.tight_layout()

plt.savefig("graphs/confusion_matrix.png", dpi=300)
plt.show()


# --------------------------------------------------
# 3. Performance Metrics
# --------------------------------------------------

metric_names = [
    "Precision",
    "Recall",
    "F1-score",
    "Accuracy",
    "Specificity",
    "Average Precision"
]

metric_values = [
    precision,
    recall,
    f1,
    accuracy,
    specificity,
    average_precision
]

plt.figure(figsize=(11, 6))

bars = plt.bar(metric_names, metric_values)

plt.title("Model Performance")
plt.ylabel("Score")
plt.ylim(0, 1)

plt.grid(axis="y", linestyle="--", alpha=0.4)

for bar, value in zip(bars, metric_values):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.015,
        f"{value:.3f}",
        ha="center"
    )

plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig("graphs/performance_metrics.png", dpi=300)
plt.show()


# --------------------------------------------------
# 4. Actual vs Predicted Consumer Counts
# --------------------------------------------------

categories = ["Normal", "Flagged"]

actual_counts = [
    TN + FP,
    FN + TP
]

predicted_counts = [
    TN + FN,
    FP + TP
]

x = range(len(categories))
width = 0.35

plt.figure(figsize=(8, 5))

plt.bar(
    [i - width / 2 for i in x],
    actual_counts,
    width,
    label="Actual"
)

plt.bar(
    [i + width / 2 for i in x],
    predicted_counts,
    width,
    label="Predicted"
)

plt.title("Actual vs Predicted Consumer Classification")
plt.xlabel("Consumer Class")
plt.ylabel("Number of Consumers")

plt.xticks(list(x), categories)
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

plt.savefig("graphs/actual_vs_predicted.png", dpi=300)
plt.show()


# --------------------------------------------------
# 5. Print Summary
# --------------------------------------------------

print("\nGraphs saved in the graphs folder.")

print("\nConfusion Matrix:")
print(cm)

print(f"\nPrecision:         {precision:.4f}")
print(f"Recall:            {recall:.4f}")
print(f"F1-score:          {f1:.4f}")
print(f"Accuracy:          {accuracy:.4f}")
print(f"Specificity:       {specificity:.4f}")
print(f"Average Precision: {average_precision:.4f}")

print("\nActual consumers:")
print(f"Normal:   {TN + FP:,}")
print(f"Flagged: {FN + TP:,}")

print("\nPredicted consumers:")
print(f"Normal:   {TN + FN:,}")
print(f"Flagged: {FP + TP:,}")

print("\nNOTE: These are hypothetical assumed results,")
print("not actual measured model performance.")
