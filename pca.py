import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.datasets import make_blobs

X,y=make_blobs(
    n_samples=200,
    centers=3,
    n_features=4,
    random_state=42
)

data=pd.DataFrame(
    X,
    columns=['Feature 1','Feature 2', 'Feature 3', 'Feature 4']
)
print("Original Data:")
print(data.head())

sc=StandardScaler()
X_scaled=sc.fit_transform(data)

model=PCA(n_components=2)
X_pca=model.fit_transform(X_scaled)

pca_data=pd.DataFrame(
    X_pca,columns=['Singular Vector 1','Singular Vector 2']
)
print("\nData After Applying PCA:")
print(pca_data.head())

print("Explained Variance Ratio:")
print(model.explained_variance_ratio_)
print("Cumulative Variance:")
print(model.explained_variance_ratio_.sum())

plt.scatter(X_pca[:,0],X_pca[:,1],c=y)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("SVD Matrix Decomposition")
plt.show()
