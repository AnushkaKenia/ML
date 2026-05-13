# Random Forest Regression

# Import Libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Dataset
np.random.seed(42)

data = pd.DataFrame({
    'Experience': np.random.randint(1, 20, 100),
    'Projects': np.random.randint(1, 15, 100),
    'SkillScore': np.random.randint(50, 100, 100),
    'WorkHours': np.random.randint(4, 12, 100)
})

# Target Variable
data['Salary'] = (
    4000 * data['Experience'] +
    2500 * data['Projects'] +
    800 * data['SkillScore'] +
    1500 * data['WorkHours'] +
    np.random.randint(-10000, 10000, 100)
)

# Independent and Dependent Variables
X = data[['Experience', 'Projects', 'SkillScore', 'WorkHours']]
y = data['Salary']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Random Forest Regressor
model = RandomForestRegressor(
    n_estimators=50,
    random_state=42
)

# Training
model.fit(X_train, y_train)

# Predictions
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)

# Evaluation
train_r2 = r2_score(y_train, y_train_pred)
test_r2 = r2_score(y_test, y_test_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_test_pred)
)

print("Training R2 Score:", train_r2)
print("Testing R2 Score:", test_r2)
print("RMSE:", rmse)

# Actual vs Predicted Plot
plt.figure(figsize=(7,5))

plt.scatter(
    y_test,
    y_test_pred
)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()]
)

plt.xlabel("Actual Salary")
plt.ylabel("Predicted Salary")
plt.title("Random Forest Regression")

plt.show()