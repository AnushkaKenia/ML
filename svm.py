# Support Vector Machine (SVM)

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# Dataset
X, y = make_classification(
    n_samples=200,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    n_clusters_per_class=1,
    random_state=42
)

# Convert to DataFrame
data = pd.DataFrame(
    X,
    columns=[
        'Feature1',
        'Feature2'
    ]
)

data['Class'] = y

# Independent and Dependent Variables
X = data[['Feature1', 'Feature2']]
y = data['Class']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# SVM Model
model = SVC(
    kernel='linear'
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

# Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)

print("\nConfusion Matrix:")
print(cm)

# Training Plot
plt.figure(figsize=(7,5))

plt.scatter(
    X_train[:,0],
    X_train[:,1],
    c=y_train
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("SVM Training Data")

plt.show()

# Testing Plot
plt.figure(figsize=(7,5))

plt.scatter(
    X_test[:,0],
    X_test[:,1],
    c=y_test_pred
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("SVM Testing Data")

plt.show()