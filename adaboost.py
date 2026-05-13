# AdaBoost Classification

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Dataset
X, y = make_classification(
    n_samples=200,
    n_features=4,
    n_informative=3,
    n_redundant=0,
    random_state=42
)

# Convert to DataFrame
data = pd.DataFrame(
    X,
    columns=[
        'Feature1',
        'Feature2',
        'Feature3',
        'Feature4'
    ]
)

data['Class'] = y

# Independent and Dependent Variables
X = data[['Feature1', 'Feature2', 'Feature3', 'Feature4']]
y = data['Class']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# AdaBoost Model
model = AdaBoostClassifier(
    n_estimators=50,
    random_state=42
)

# Training
model.fit(X_train, y_train)

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Accuracy
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)

# Precision, Recall, F1 Score
precision = precision_score(y_test, y_test_pred)
recall = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)

print("\nPrecision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)

# Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)

print("\nConfusion Matrix:")
print(cm)

# Classification Report
print("\nClassification Report:\n")
print(classification_report(y_test, y_test_pred))

# Feature Importance Plot
plt.figure(figsize=(7,5))

importance = model.feature_importances_

plt.bar(
    ['Feature1', 'Feature2', 'Feature3', 'Feature4'],
    importance
)

plt.xlabel("Features")
plt.ylabel("Importance")
plt.title("AdaBoost Feature Importance")

plt.show()