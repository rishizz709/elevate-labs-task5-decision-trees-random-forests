
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_graphviz
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

os.makedirs("data", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

print("=" * 65)
print("ELEVATE LABS - TASK 5: DECISION TREES AND RANDOM FORESTS")
print("=" * 65)

# 1. Load dataset
dataset = load_breast_cancer(as_frame=True)
df = dataset.frame.copy()

df.to_csv("data/breast_cancer_dataset.csv", index=False)

X = df.drop(columns=["target"])
y = df["target"]

class_names = list(dataset.target_names)

print("\n1. DATASET INFORMATION")
print("Dataset shape:", df.shape)
print("Number of features:", X.shape[1])
print("Number of samples:", X.shape[0])
print("Missing values:", df.isnull().sum().sum())
print("\nClass distribution:")
print(y.value_counts())

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n2. TRAIN-TEST SPLIT")
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))

# 3. Decision Tree Classifier
print("\n3. DECISION TREE CLASSIFIER")

decision_tree = DecisionTreeClassifier(
    criterion="gini",
    max_depth=None,
    random_state=42
)

decision_tree.fit(X_train, y_train)

dt_train_predictions = decision_tree.predict(X_train)
dt_predictions = decision_tree.predict(X_test)

dt_train_accuracy = accuracy_score(y_train, dt_train_predictions)
dt_accuracy = accuracy_score(y_test, dt_predictions)

print("Training Accuracy:", round(dt_train_accuracy, 4))
print("Testing Accuracy:", round(dt_accuracy, 4))
print("\nClassification Report:")
print(classification_report(
    y_test,
    dt_predictions,
    target_names=class_names
))

# 4. Visualize Decision Tree
plt.figure(figsize=(24, 12))

plot_tree(
    decision_tree,
    feature_names=X.columns,
    class_names=class_names,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=7
)

plt.title("Decision Tree Visualization (First 3 Levels)")
plt.tight_layout()
plt.savefig("outputs/decision_tree.png", dpi=300)
plt.close()

# Export tree in Graphviz DOT format
dot_data = export_graphviz(
    decision_tree,
    out_file=None,
    feature_names=X.columns,
    class_names=class_names,
    filled=True,
    rounded=True,
    special_characters=True
)

with open("outputs/decision_tree.dot", "w", encoding="utf-8") as file:
    file.write(dot_data)

# 5. Analyze overfitting and tree depth
print("\n4. OVERFITTING ANALYSIS")

depth_values = [1, 2, 3, 5, 10, None]
depth_results = []

for depth in depth_values:
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, model.predict(X_train))
    test_acc = accuracy_score(y_test, model.predict(X_test))

    depth_results.append({
        "Max Depth": str(depth),
        "Training Accuracy": train_acc,
        "Testing Accuracy": test_acc
    })

    print(
        f"Depth: {str(depth):5s} | "
        f"Train: {train_acc:.4f} | Test: {test_acc:.4f}"
    )

depth_df = pd.DataFrame(depth_results)
depth_df.to_csv("outputs/overfitting_analysis.csv", index=False)

# Overfitting visualization
plt.figure(figsize=(9, 6))

plt.plot(
    depth_df["Max Depth"],
    depth_df["Training Accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_df["Max Depth"],
    depth_df["Testing Accuracy"],
    marker="s",
    label="Testing Accuracy"
)

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree Overfitting Analysis")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/overfitting_analysis.png", dpi=300)
plt.close()

# 6. Random Forest Classifier
print("\n5. RANDOM FOREST CLASSIFIER")

random_forest = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    n_jobs=-1
)

random_forest.fit(X_train, y_train)

rf_train_predictions = random_forest.predict(X_train)
rf_predictions = random_forest.predict(X_test)

rf_train_accuracy = accuracy_score(y_train, rf_train_predictions)
rf_accuracy = accuracy_score(y_test, rf_predictions)

print("Training Accuracy:", round(rf_train_accuracy, 4))
print("Testing Accuracy:", round(rf_accuracy, 4))

print("\nRandom Forest Classification Report:")
print(classification_report(
    y_test,
    rf_predictions,
    target_names=class_names
))

# 7. Model comparison
print("\n6. MODEL COMPARISON")

def calculate_metrics(name, actual, predicted):
    return {
        "Model": name,
        "Accuracy": accuracy_score(actual, predicted),
        "Precision": precision_score(actual, predicted),
        "Recall": recall_score(actual, predicted),
        "F1 Score": f1_score(actual, predicted)
    }

comparison = pd.DataFrame([
    calculate_metrics("Decision Tree", y_test, dt_predictions),
    calculate_metrics("Random Forest", y_test, rf_predictions)
])

print(comparison.to_string(index=False))
comparison.to_csv("outputs/model_comparison.csv", index=False)

# Model accuracy visualization
plt.figure(figsize=(8, 5))

plt.bar(
    comparison["Model"],
    comparison["Accuracy"]
)

plt.ylabel("Accuracy")
plt.ylim(0, 1.05)
plt.title("Decision Tree vs Random Forest")
plt.tight_layout()
plt.savefig("outputs/model_comparison.png", dpi=300)
plt.close()

# 8. Feature importance
print("\n7. FEATURE IMPORTANCE")

importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Decision Tree Importance": decision_tree.feature_importances_,
    "Random Forest Importance": random_forest.feature_importances_
})

importance_df = importance_df.sort_values(
    "Random Forest Importance",
    ascending=False
)

print(importance_df.head(10).to_string(index=False))

importance_df.to_csv("outputs/feature_importance.csv", index=False)

top_features = importance_df.head(10).sort_values(
    "Random Forest Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Random Forest Importance"]
)

plt.xlabel("Feature Importance")
plt.title("Top 10 Random Forest Features")
plt.tight_layout()
plt.savefig("outputs/feature_importance.png", dpi=300)
plt.close()

# 9. Cross-validation
print("\n8. CROSS-VALIDATION")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

dt_cv_scores = cross_val_score(
    DecisionTreeClassifier(random_state=42),
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

rf_cv_scores = cross_val_score(
    RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),
    X,
    y,
    cv=cv,
    scoring="accuracy"
)

print("Decision Tree CV Scores:", np.round(dt_cv_scores, 4))
print("Decision Tree Mean CV:", round(dt_cv_scores.mean(), 4))

print("\nRandom Forest CV Scores:", np.round(rf_cv_scores, 4))
print("Random Forest Mean CV:", round(rf_cv_scores.mean(), 4))

cv_results = pd.DataFrame({
    "Fold": range(1, 6),
    "Decision Tree": dt_cv_scores,
    "Random Forest": rf_cv_scores
})

cv_results.to_csv("outputs/cross_validation.csv", index=False)

# 10. Confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, predictions, title in zip(
    axes,
    [dt_predictions, rf_predictions],
    ["Decision Tree", "Random Forest"]
):
    cm = confusion_matrix(y_test, predictions)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax
    )

    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("outputs/confusion_matrices.png", dpi=300)
plt.close()

# 11. Final summary
print("\n9. PROJECT SUMMARY")
print("-" * 65)

print("Decision Tree Test Accuracy:", round(dt_accuracy, 4))
print("Random Forest Test Accuracy:", round(rf_accuracy, 4))
print("Decision Tree Mean CV:", round(dt_cv_scores.mean(), 4))
print("Random Forest Mean CV:", round(rf_cv_scores.mean(), 4))

print("\nAll datasets, graphs and reports saved successfully!")
print("TASK 5 COMPLETED SUCCESSFULLY!")
print("=" * 65)
