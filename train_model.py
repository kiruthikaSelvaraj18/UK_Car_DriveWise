import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import shap

df=pd.read_csv("cars_eda.csv")
y=df["price"]
X=df.drop(columns=["price","year"])
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(X_train.shape, X_test.shape)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
num_cols=["car_age","mileage","mileage_per_year","tax","mpg","engineSize"]
cat_cols=["brand","fuelType","transmission","model"]
preprocessor=ColumnTransformer(transformers=[("num", StandardScaler(), num_cols), ("cat",OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)])
pipe=Pipeline(steps=[("preprocessor", preprocessor), ("model", LinearRegression())])
pipe.fit(X_train, y_train)

lr_pred=pipe.predict(X_test)
from sklearn.metrics import mean_absolute_error
lr_mae=mean_absolute_error(y_test, lr_pred)
print (lr_mae)
from sklearn.metrics import r2_score
lr_r2=r2_score(y_test,lr_pred)
print (lr_r2)
from sklearn.metrics import root_mean_squared_error
lr_rmse=root_mean_squared_error(y_test, lr_pred)
print (lr_rmse)

from sklearn.ensemble import RandomForestRegressor
rf_pipe=Pipeline(steps=[("preprocessor", preprocessor), ("model", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1))])
rf_pipe.fit(X_train, y_train)
rf_pred=rf_pipe.predict(X_test)
from sklearn.metrics import mean_absolute_error
rf_mae=mean_absolute_error(y_test, rf_pred)
print (rf_mae)
from sklearn.metrics import r2_score
rf_r2=r2_score(y_test,rf_pred)
print (rf_r2)
from sklearn.metrics import root_mean_squared_error
rf_rmse=root_mean_squared_error(y_test, rf_pred)
print (rf_rmse)

from sklearn.ensemble import HistGradientBoostingRegressor
hgb_pipe=Pipeline(steps=[("preprocessor", preprocessor), ("model", HistGradientBoostingRegressor(random_state=42))])
hgb_pipe.fit(X_train, y_train)
hgb_pred=hgb_pipe.predict(X_test)
from sklearn.metrics import mean_absolute_error
hgb_mae=mean_absolute_error(y_test, hgb_pred)
print (hgb_mae)
from sklearn.metrics import r2_score
hgb_r2=r2_score(y_test,hgb_pred)
print (hgb_r2)
from sklearn.metrics import root_mean_squared_error
hgb_rmse=root_mean_squared_error(y_test, hgb_pred)
print (hgb_rmse)

joblib.dump(rf_pipe, "car_price_model.pkl")
loaded_price_model = joblib.load("car_price_model.pkl")
loaded_pred = loaded_price_model.predict(X_test)
print(loaded_pred)

preprocessor_step=rf_pipe.named_steps["preprocessor"]
rf_model=rf_pipe.named_steps["model"]
feature_names=preprocessor_step.get_feature_names_out()
importances=rf_model.feature_importances_
fi_df=pd.DataFrame({"feature":feature_names, "importance":importances})
fi_df=fi_df.sort_values(by="importance", ascending=False).head(15)
print(fi_df)

sns.barplot(data=fi_df, x="importance", y="feature")
plt.title("Top 15 Feature Importances")
plt.tight_layout()
plt.savefig("feature importance.png")
plt.show()

X_sample=X_test.sample(200, random_state=42)
X_sample_transformed=preprocessor_step.transform(X_sample)
explainer=shap.TreeExplainer(rf_model)
shap_values=explainer(X_sample_transformed)
shap.summary_plot(shap_values, X_sample_transformed, feature_names=feature_names, show=False)
plt.title("SHAP Summary Chart")
plt.tight_layout()
plt.savefig("shap_summary.png")
plt.show()