# Decision Tree Classification

# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, confusion_matrix

# Dataset
np.random.seed(10)

data = pd.DataFrame({
    'Study_Hours': np.random.randint(1, 10, 50),
    'Attendance': np.random.randint(60, 100, 50),
    'Assignments': np.random.randint(1, 10, 50)
})

# Target Variable
data['Result'] = np.where(
    (
        data['Study_Hours'] +
        data['Attendance']/10 +
        data['Assignments']
    ) > 20,
    1,
    0
)

# Independent and Dependent Variables
X = data[['Study_Hours', 'Attendance', 'Assignments']]
y = data['Result']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Model
model = DecisionTreeClassifier(
    criterion='gini',
    random_state=42
)

# Training
model.fit(X_train, y_train)

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Evaluation
train_accuracy = accuracy_score(y_train, y_train_pred)
test_accuracy = accuracy_score(y_test, y_test_pred)

print("Training Accuracy:", train_accuracy)
print("Testing Accuracy:", test_accuracy)

# Confusion Matrix
cm = confusion_matrix(y_test, y_test_pred)

print("\nConfusion Matrix:")
print(cm)

# Decision Tree Plot
plt.figure(figsize=(18,4))

plot_tree(
    model,
    feature_names=[
        'Study_Hours',
        'Attendance',
        'Assignments'
    ],
    class_names=['Fail', 'Pass'],
    filled=True
)

plt.title("Decision Tree Classification")

plt.show()