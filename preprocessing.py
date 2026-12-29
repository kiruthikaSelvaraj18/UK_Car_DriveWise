import pandas as pd
import numpy as np
df=pd.read_csv('cars_cleaned.csv')
columns=["year","price","mileage","tax","mpg","engineSize"]
print(df[columns].skew())
Q1=df["mileage"].quantile(0.25)
Q3=df["mileage"].quantile(0.75)
IQR=Q3-Q1
lower=Q1-1.5*IQR
upper=Q3+1.5*IQR
print(Q1,Q3,IQR,lower,upper)
df["mileage"]=df["mileage"].clip(lower,upper)
print(df["mileage"].max())
print(df["mileage"].skew())

Q1=df["mpg"].quantile(0.25)
Q3=df["mpg"].quantile(0.75)
IQR=Q3-Q1
lower=Q1-1.5*IQR
upper=Q3+1.5*IQR
print(Q1,Q3,IQR,lower,upper)
df["mpg"]=df["mpg"].clip(lower,upper)
print(df["mpg"].max())
print(df["mpg"].skew())

df["engineSize_log"]=np.log1p(df["engineSize"])
print(df["engineSize_log"].skew())
df["mileage_log"]=np.log1p(df["mileage"])
print(df["mileage_log"].skew())

print(df.select_dtypes(include="object").columns)
print(df.nunique())

df.drop(columns=['mileage_log'], inplace=True)
model_freq=df["model"].value_counts()
df["model_freq"]=df["model"].map(model_freq)
df=pd.get_dummies(df, columns=["transmission","fuelType","brand"], drop_first=True, dtype=int)
print(df.shape)
print(df.columns)

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_scaled=df.copy()
num_cols = ["year", "mileage", "tax", "mpg", "engineSize_log", "model_freq"]
df_scaled[num_cols]=scaler.fit_transform(df[num_cols])
print(df_scaled[num_cols].mean())
print(df_scaled[num_cols].std())

df_scaled.to_csv('cars_preprocessed.csv', index=False)