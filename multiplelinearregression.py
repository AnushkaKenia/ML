# Multiple Linear Regression

# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Dataset
np.random.seed(10)

data = pd.DataFrame({
    'Study_Hours': np.random.randint(1, 10, 50),
    'Sleep_Hours': np.random.randint(4, 9, 50),
    'Attendance': np.random.randint(60, 100, 50),
    'Assignments': np.random.randint(1, 10, 50)
})

# Target Variable
data['Marks'] = (
    5 * data['Study_Hours'] +
    3 * data['Sleep_Hours'] +
    0.5 * data['Attendance'] +
    2 * data['Assignments'] +
    np.random.randint(-5, 5, 50)
)

# Independent and Dependent Variables
X = data[['Study_Hours', 'Sleep_Hours', 'Attendance', 'Assignments']]
y = data['Marks']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Model
model = LinearRegression()

# Training
model.fit(X_train, y_train)

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Evaluation
rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
r2 = r2_score(y_test, y_test_pred)

print("RMSE:", rmse)
print("R2 Score:", r2)

# Training Graph
plt.figure(figsize=(6,5))

plt.scatter(y_train, y_train_pred)

plt.plot(
    [y_train.min(), y_train.max()],
    [y_train.min(), y_train.max()]
)

plt.xlabel("Actual Training Marks")
plt.ylabel("Predicted Training Marks")
plt.title("Training Data")

plt.show()

# Testing Graph
plt.figure(figsize=(6,5))

plt.scatter(y_test, y_test_pred)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)

plt.xlabel("Actual Testing Marks")
plt.ylabel("Predicted Testing Marks")
plt.title("Testing Data")

plt.show()