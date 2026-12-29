import pandas as pd
import matplotlib.pyplot as plt
import joblib
from sklearn.decomposition import PCA

df = pd.read_csv("cars_clustered.csv")
scaler=joblib.load("scaler.pkl")

features = ["year", "mileage", "tax", "mpg", "engineSize", "car_age", "mileage_per_year"]
X = df[features].dropna()
X_scaled=scaler.transform(X)
pca=PCA(n_components=2)
X_pca=pca.fit_transform(X_scaled)
PC1=X_pca[:,0]
PC2=X_pca[:,1]

df.loc[X.index, "PC1"]=PC1
df.loc[X.index, "PC2"]=PC2
print(pd.DataFrame(pca.components_, columns=features, index=["PC1", "PC2"]))
print(pca.explained_variance_ratio_)
print(pca.explained_variance_ratio_.sum())

plt.figure(figsize=(8, 4))
plt.scatter(PC1, PC2, c=df.loc[X.index, "cluster"])
plt.title("PCA Clusters")
plt.xlabel("PC1")
plt.ylabel("PC2")
plt.tight_layout()
plt.savefig("pca_clusters.png")
plt.show()

df.to_csv("cars_pca_analysis.csv", index=False)
joblib.dump(pca, "pca_model.pkl")