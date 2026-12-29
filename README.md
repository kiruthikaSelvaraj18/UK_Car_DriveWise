# UK Car DriveWise

A Streamlit web app for exploring the UK used car market with price prediction, market segmentation, and car recommendations.

## What It Does
- **Price Prediction:** Uses a trained Random Forest pipeline (`R² ≈ 0.9626`) to estimate a car's market price from brand, model, year, mileage, tax, MPG, engine size, transmission, and fuel type.
- **Clustering & PCA:** Groups cars into 4 K-Means segments (older high-mileage budget, nearly new low-mileage, fuel-efficient low-tax eco, and mid-range all-rounders) and visualizes them in 2D using PCA (68.3% variance retained across PC1: age/usage and PC2: fuel efficiency/engine/tax).
- **Car Recommender:** Lets you pick a brand and car to compare Cluster-Based suggestions against Cosine Similarity matches side by side.

## How to Run Locally
1. Install dependencies:
   ```bash
   pip install -r requirements.txt