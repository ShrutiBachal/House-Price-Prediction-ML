# ==============================
# PREDICTION MODULE
# ==============================

import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os
from src.processing import feature_engineering, encode_data


MODEL_PATH = "models/best_model.pkl"


# ------------------------------
# LOAD MODEL
# ------------------------------
def load_model():
    print("📥 Loading model...")
    bundle = joblib.load(MODEL_PATH)
    print("✅ Model loaded\n")
    return bundle


# ------------------------------
# PREPROCESS INPUT
# ------------------------------
def preprocess_input(input_data):
    df = pd.DataFrame([input_data])

    # Feature engineering
    df = feature_engineering(df)

    # Encoding
    df = encode_data(df)

    return df


# ------------------------------
# PREDICT
# ------------------------------
def predict_price(input_data):
    bundle = load_model()

    model = bundle["model"]
    scaler = bundle["scaler"]
    model_type = bundle["model_type"]

    df = preprocess_input(input_data)

    if model_type == "lr":
        features = bundle["lr_features"]
        df = df.reindex(columns=features, fill_value=0)

        df_scaled = scaler.transform(df)
        prediction = model.predict(df_scaled)

    else:
        features = bundle["rf_features"]
        df = df.reindex(columns=features, fill_value=0)

        prediction = model.predict(df)

    return prediction[0]

# ------------------------------
# VISUALIZATION
# ------------------------------
def visualize_prediction(price):
    plt.figure(figsize=(8,5))
    try:
        df = pd.read_csv("data/processed/processed_data.csv")
        sns.histplot(df["price"], kde=True, color="blue", alpha=0.4, label="Historical Prices")
        plt.axvline(x=price, color="red", linestyle="--", linewidth=2, label=f"Predicted: {price:,.2f}")
        plt.title("Predicted House Price vs. Market Distribution")
        plt.ylabel("Frequency")
        plt.legend()
    except Exception as e:
        sns.barplot(x=["Predicted Price"], y=[price])
        plt.title("Predicted House Price")
        plt.ylabel("Price")

    plt.xlabel("Price")
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/predicted_house_price.png")
    plt.show()