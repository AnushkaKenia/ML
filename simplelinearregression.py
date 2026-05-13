# Simple Linear Regression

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
    'Study_Hours': np.random.randint(1, 10, 50)
})

# Target Variable
data['Marks'] = (
    8 * data['Study_Hours'] +
    np.random.randint(-5, 5, 50)
)

# Independent and Dependent Variables
X = data[['Study_Hours']]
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

plt.scatter(X_train, y_train)

plt.plot(X_train, y_train_pred)

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Training Data")

plt.show()

# Testing Graph
plt.figure(figsize=(6,5))

plt.scatter(X_test, y_test)

plt.plot(X_test, y_test_pred)

plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.title("Testing Data")

plt.show()