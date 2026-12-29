import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df=pd.read_csv("cars_cleaned.csv")
df["car_age"]=df["year"].max()-df["year"]
df["mileage_per_year"]=df["mileage"]/(df["car_age"]+1)
print(df[["year","car_age","mileage","mileage_per_year"]].describe())
corr_matrix=df[["price", "year", "car_age", "mileage", "mileage_per_year", "tax", "mpg", "engineSize"]].corr()
print(corr_matrix["price"].sort_values(ascending=False))
print(df.groupby("brand")["price"].mean().sort_values(ascending=False))
print(df.groupby("fuelType")["price"].mean().sort_values(ascending=False))
print(df.groupby("transmission")["price"].mean().sort_values(ascending=False))

plt.figure(figsize=(8,5))
df["price"].hist(bins=50)
plt.title("Price Histogram")
plt.xlabel("price")  
plt.ylabel("Number of cars")
plt.savefig("price_hist.png")
plt.show()

plt.figure(figsize=(10,8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.savefig("corr_map.png")
plt.show()

plt.figure(figsize=(10,8))
sns.boxplot(data=df, x="brand", y="price")
plt.title("Brand vs Price")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("brand_vs_price.png")
plt.show()

df.to_csv('cars_eda.csv', index=False)