# Principal Component Analysis (PCA)

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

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
print("Original Data:\n")
print(data.head())

# Feature Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(data)

# PCA Model
model = PCA(n_components=2)

X_pca = model.fit_transform(X_scaled)

# PCA DataFrame
pca_data = pd.DataFrame(
    X_pca,
    columns=[
        'Principal Component 1',
        'Principal Component 2'
    ]
)

# Data After Applying PCA
print("Data After Applying PCA:\n")
print(pca_data.head())

# Explained Variance
print("\nExplained Variance Ratio:")
print(model.explained_variance_ratio_)

# PCA Plot
plt.figure(figsize=(7,5))

plt.scatter(
    X_pca[:,0],
    X_pca[:,1],
    c=y
)

plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA Dimensionality Reduction")

plt.show()