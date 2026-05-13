# Expectation Maximization (EM)

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture

# Dataset
X, y = make_blobs(
    n_samples=200,
    centers=3,
    n_features=2,
    cluster_std=2,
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

# Original Data
print("Original Data:\n")
print(data.head())

# Feature Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(data)

# EM Model
model = GaussianMixture(
    n_components=3,
    random_state=42
)

# Training
model.fit(X_scaled)

# Predictions
labels = model.predict(X_scaled)

probs = model.predict_proba(X_scaled)

# Cluster Labels
print("\nCluster Labels:")
print(labels[:10])

# Probabilities
print("\nProbabilities:\n")
print(probs[:5])

# Before EM Plot
plt.figure(figsize=(7,5))

plt.scatter(
    data['Feature1'],
    data['Feature2']
)

plt.xlabel("Feature1")
plt.ylabel("Feature2")
plt.title("Before EM Clustering")

plt.show()

# After EM Plot
plt.figure(figsize=(7,5))

plt.scatter(
    data['Feature1'],
    data['Feature2'],
    c=labels
)

plt.xlabel("Feature1")
plt.ylabel("Feature2")
plt.title("After EM Clustering")

plt.show()