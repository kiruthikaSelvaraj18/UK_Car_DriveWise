import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

df = pd.read_csv("cars_clustered.csv")
scaler = joblib.load("scaler.pkl")

features = ["year", "mileage", "tax", "mpg", "engineSize", "car_age", "mileage_per_year"]
X = df[features].dropna()
X_scaled = scaler.transform(X)

car_idx = 0
display_cols = ["model", "year", "price", "mileage", "mpg", "engineSize", "cluster"]

target_row_index = X.index[car_idx]
target_cluster = df.loc[target_row_index, "cluster"]

print("=== Selected Test Car ===")
print(df.loc[[target_row_index], display_cols])

print("\n=== Method 1: Cluster-Based Recommendations ===")
cluster_recs = df[(df["cluster"] == target_cluster) & (df.index != target_row_index)]
print(cluster_recs[display_cols].head(5))

print("\n=== Method 2: Cosine Similarity Recommendations ===")
scores = cosine_similarity(X_scaled[car_idx].reshape(1, -1), X_scaled).flatten()
top_indices = scores.argsort()[::-1][1:6]

cosine_recs = df.loc[X.index[top_indices], display_cols].copy()
cosine_recs["similarity_score"] = scores[top_indices].round(4)
print(cosine_recs)