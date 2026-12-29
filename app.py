import streamlit as st
import pandas as pd
import joblib
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="UK Car DriveWise",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_resource
def load_model():
    return joblib.load("car_price_model.pkl")

@st.cache_resource
def load_scaler():
    return joblib.load("scaler.pkl")

@st.cache_data
def load_data():
    return pd.read_csv("cars_eda.csv")

@st.cache_data
def load_clustered_data():
    return pd.read_csv("cars_clustered.csv")

model = load_model()
scaler = load_scaler()
df = load_data()
df_clustered = load_clustered_data()

features = ["year", "mileage", "tax", "mpg", "engineSize", "car_age", "mileage_per_year"]

if "page" not in st.session_state:
    st.session_state.page = "Home"

def go_to(page_name):
    st.session_state.page = page_name

st.sidebar.title("UK Car DriveWise")
if st.sidebar.button("Home", use_container_width=True):
    go_to("Home")
if st.sidebar.button("Price Prediction", use_container_width=True):
    go_to("Predict")
if st.sidebar.button("Clustering & PCA", use_container_width=True):
    go_to("Clustering")
if st.sidebar.button("Car Recommender", use_container_width=True):
    go_to("Recommender")
if st.sidebar.button("Exit", use_container_width=True):
    go_to("Exit")

if st.session_state.page == "Home":
    st.title("UK Car DriveWise")
    st.write(
        "DriveWise: Price Intelligence, Market Segmentation and Smart Recommendations "
        "for the UK Used Car Market."
    )
    st.write(
        "Use the sidebar on the left—or click the button below—to enter car details "
        "and get an instant price prediction."
    )
    st.button("Go to Price Prediction", on_click=go_to, args=("Predict",))

elif st.session_state.page == "Predict":
    st.title("Car Price Prediction")
    st.write("Select the vehicle specifications below to estimate its market value.")

    col1, col2 = st.columns(2)
    with col1:
        brand = st.selectbox("Brand", sorted(df["brand"].unique()))
        car_model = st.selectbox("Model", sorted(df["model"].unique()))
        transmission = st.selectbox("Transmission", sorted(df["transmission"].unique()))
        fuelType = st.selectbox("Fuel Type", sorted(df["fuelType"].unique()))

    with col2:
        year = st.number_input("Year", min_value=1990, max_value=2025, value=2019)
        mileage = st.number_input("Mileage", min_value=0, max_value=300000, value=30000)
        tax = st.number_input("Tax (£)", min_value=0, max_value=600, value=150)
        mpg = st.number_input("MPG", min_value=10.0, max_value=150.0, value=50.0)
        engineSize = st.number_input("Engine Size", min_value=0.0, max_value=6.5, value=1.5)

    if st.button("Predict Price", type="primary"):
        car_age = 2026 - year
        mileage_per_year = mileage / max(car_age, 1)

        input_data = pd.DataFrame([{
            "brand": brand,
            "model": car_model,
            "transmission": transmission,
            "fuelType": fuelType,
            "year": year,
            "mileage": mileage,
            "tax": tax,
            "mpg": mpg,
            "engineSize": engineSize,
            "car_age": car_age,
            "mileage_per_year": mileage_per_year
        }])

        prediction = model.predict(input_data)[0]
        st.success(f"Estimated Price: £{prediction:,.2f}")

elif st.session_state.page == "Clustering":
    st.title("Market Segmentation: K-Means Clustering & PCA")
    st.write("The dataset is grouped into 4 distinct segments using K-Means (k = 4) and visualized in 2D using PCA.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Elbow Method (Optimal k)")
        st.image("elbow_method.png", use_container_width=True)
    with col2:
        st.subheader("PCA 2D Projection (68.3% Variance Retained)")
        st.image("pca_clusters.png", use_container_width=True)

    st.subheader("Cluster Summary (Averages)")
    summary = (
        df_clustered.groupby("cluster")[["price", "year", "mileage", "tax", "mpg", "engineSize"]]
        .mean()
        .reset_index()
    )
    summary["cluster"] = summary["cluster"].astype(int).astype(str)
    summary["price"] = summary["price"].apply(lambda x: f"£{x:,.2f}")
    summary["year"] = summary["year"].apply(lambda x: f"{int(round(x))}")
    summary["mileage"] = summary["mileage"].apply(lambda x: f"{x:,.0f}")
    summary["tax"] = summary["tax"].apply(lambda x: f"£{x:,.2f}")
    summary["mpg"] = summary["mpg"].apply(lambda x: f"{x:.1f}")
    summary["engineSize"] = summary["engineSize"].apply(lambda x: f"{x:.2f}")
    st.table(summary)

    st.subheader("Cluster Descriptions")
    st.markdown("""
    * **Cluster 0 — Older, High-Mileage Budget Cars:** Oldest vehicles (around 2012) with the highest mileage (about 71,871 miles), lowest price (about £8,665), larger engines (about 1.95 L), and higher road tax (about £163).
    * **Cluster 1 — Nearly New, Low-Mileage Cars:** Newest (around 2018–2019) and highest-priced (about £21,448) vehicles with very low mileage (about 7,458 miles) and moderate tax (about £146).
    * **Cluster 2 — Fuel-Efficient, Low-Tax Eco Cars:** Mid-aged (around 2015–2016) affordable cars (about £11,180) with very low road tax (about £19), highest fuel economy (about 67.5 MPG), and smallest engines (about 1.51 L).
    * **Cluster 3 — Mid-Range All-Rounders:** Moderately priced (about £15,566) cars from around 2016–2017 with balanced mileage (about 29,489 miles), mid-sized engines (about 1.79 L), standard tax (about £152), and about 53.9 MPG.
    """)

    st.subheader("PCA Takeaway")
    st.write(
        "PC1 (45.4% variance) captures **Age & Usage** (driven by mileage, car age, and year). "
        "PC2 (22.9% variance) captures **Fuel Efficiency & Engine/Tax** (driven by MPG, tax, and engine size). "
        "Together, they retain **68.3%** of the original information across the 7 numeric features."
    )

elif st.session_state.page == "Recommender":
    st.title("Smart Car Recommender")
    st.write("Choose a brand and car below to compare K-Means Cluster-Based recommendations against Cosine Similarity.")

    valid_df = df_clustered.dropna(subset=features).copy()
    X_scaled = scaler.transform(valid_df[features])

    col_sel1, col_sel2 = st.columns(2)
    with col_sel1:
        selected_brand = st.selectbox("Select Brand", sorted(valid_df["brand"].unique()))

    brand_cars = valid_df[valid_df["brand"] == selected_brand].copy()
    brand_cars["label"] = (
        brand_cars["model"].astype(str)
        + " | "
        + brand_cars["year"].astype(int).astype(str)
        + " | £"
        + brand_cars["price"].apply(lambda x: f"{x:,.0f}")
        + " | "
        + brand_cars["mileage"].apply(lambda x: f"{x:,.0f} mi")
    )

    with col_sel2:
        selected_label = st.selectbox("Select Car", brand_cars["label"].tolist())

    target_row_index = brand_cars[brand_cars["label"] == selected_label].index[0]
    car_pos = valid_df.index.get_loc(target_row_index)
    target_cluster = valid_df.loc[target_row_index, "cluster"]

    display_cols = ["brand", "model", "year", "price", "mileage", "mpg", "engineSize", "cluster"]

    def format_car_table(table_df):
        out = table_df.copy()
        out["year"] = out["year"].apply(lambda x: f"{int(x)}")
        out["price"] = out["price"].apply(lambda x: f"£{x:,.2f}")
        out["mileage"] = out["mileage"].apply(lambda x: f"{x:,.0f}")
        out["mpg"] = out["mpg"].apply(lambda x: f"{x:.1f}")
        out["engineSize"] = out["engineSize"].apply(lambda x: f"{x:.1f}")
        out["cluster"] = out["cluster"].apply(lambda x: f"{int(x)}")
        return out

    st.subheader("Selected Car")
    st.table(format_car_table(valid_df.loc[[target_row_index], display_cols]))

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Method 1: Cluster-Based")
        cluster_pool = valid_df[
            (valid_df["cluster"] == target_cluster) & (valid_df.index != target_row_index)
        ]
        cluster_recs = cluster_pool.sample(n=min(5, len(cluster_pool)), random_state=int(car_pos))
        st.table(format_car_table(cluster_recs[display_cols]))

    with col2:
        st.subheader("Method 2: Cosine Similarity")
        scores = cosine_similarity(X_scaled[car_pos].reshape(1, -1), X_scaled).flatten()
        top_positions = scores.argsort()[::-1]
        top_positions = [p for p in top_positions if p != car_pos][:5]

        cosine_recs = valid_df.iloc[top_positions][display_cols].copy()
        cosine_recs = format_car_table(cosine_recs)
        cosine_recs["similarity"] = scores[top_positions].round(4).astype(str)
        st.table(cosine_recs)

elif st.session_state.page == "Exit":
    st.title("Thank You for Visiting")
    st.write("Thanks for checking the car models and estimated prices on UK Car DriveWise.")
    st.write("You can close this browser tab now, or go back to Home to continue searching cars.")
    if st.button("Go to Home"):
        st.session_state.page = "Home"
        st.rerun()