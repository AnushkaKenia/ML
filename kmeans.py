# K-Means Clustering

# Import Libraries
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Dataset
X, y = make_blobs(
    n_samples=300,
    centers=3,
    n_features=2,
    cluster_std=2,
    random_state=42
)

# Original Dataset Plot
plt.figure(figsize=(7,5))

plt.scatter(
    X[:,0],
    X[:,1]
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Original Dataset")

plt.show()

# Feature Scaling
scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

# Elbow Method
inertia = []

k_values = range(1,11)

for k in k_values:

    model = KMeans(
        n_clusters=k,
        random_state=42
    )

    model.fit(X_scaled)

    inertia.append(model.inertia_)

# Elbow Plot
plt.figure(figsize=(7,5))

plt.plot(
    k_values,
    inertia,
    marker='o'
)

plt.xlabel("Number of Clusters (K)")
plt.ylabel("WCSS")
plt.title("Elbow Method")

plt.show()

# Final Model
model = KMeans(
    n_clusters=3,
    random_state=42
)

# Predictions
labels = model.fit_predict(X_scaled)

# Cluster Plot
plt.figure(figsize=(7,5))

plt.scatter(
    X_scaled[:,0],
    X_scaled[:,1],
    c=labels
)

plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("K-Means Clustering")

plt.show()

# Silhouette Score
score = silhouette_score(X_scaled, labels)

print("Silhouette Score:", score)