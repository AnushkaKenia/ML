# Singular Value Decomposition (SVD)

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD

# Dataset
X, y = make_blobs(
    n_samples=200,
    centers=3,
    n_features=4,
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

# Original Data
print("Original Data:\n")
print(data.head())

# Feature Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(data)

# SVD Model
model = TruncatedSVD(n_components=2)

X_svd = model.fit_transform(X_scaled)

# SVD DataFrame
svd_data = pd.DataFrame(
    X_svd,
    columns=[
        'Singular Vector 1',
        'Singular Vector 2'
    ]
)

# Data After Applying SVD
print("\nData After Applying SVD:\n")
print(svd_data.head())

# Explained Variance Ratio
print("\nExplained Variance Ratio:")
print(model.explained_variance_ratio_)

print("\nCumulative Variance:")
print(model.explained_variance_ratio_.sum())

# SVD Plot
plt.figure(figsize=(7,5))

plt.scatter(
    X_svd[:,0],
    X_svd[:,1],
    c=y
)

plt.xlabel("Singular Vector 1")
plt.ylabel("Singular Vector 2")
plt.title("SVD Matrix Decomposition")

plt.show()