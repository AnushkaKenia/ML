# Linear Discriminant Analysis (LDA)

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# Dataset
X, y = make_blobs(
    n_samples=200,
    centers=3,
    n_features=4,
    cluster_std=2,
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

# LDA Model
model = LinearDiscriminantAnalysis(n_components=2)

X_lda = model.fit_transform(X_scaled, y)

# LDA DataFrame
lda_data = pd.DataFrame(
    X_lda,
    columns=[
        'LD1',
        'LD2'
    ]
)

# Data After Applying LDA
print("\nData After Applying LDA:\n")
print(lda_data.head())

# Before LDA Plot
plt.figure(figsize=(7,5))

plt.scatter(
    data['Feature1'],
    data['Feature2'],
    c=y
)

plt.xlabel("Feature1")
plt.ylabel("Feature2")
plt.title("Before LDA")

plt.show()

# After LDA Plot
plt.figure(figsize=(7,5))

plt.scatter(
    X_lda[:,0],
    X_lda[:,1],
    c=y
)

plt.xlabel("Linear Discriminant 1")
plt.ylabel("Linear Discriminant 2")
plt.title("After LDA")

plt.show()