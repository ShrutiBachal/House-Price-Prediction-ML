# ==============================
# DATA PROCESSING MODULE
# ==============================

import pandas as pd
import numpy as np
import os
import seaborn as sns
import matplotlib.pyplot as plt


# ------------------------------
# LOAD DATA
# ------------------------------
def load_data(path):
    print("📥 Loading dataset...")
    df = pd.read_csv(path)
    print("✅ Data loaded\n")
    return df


# ------------------------------
# CLEAN DATA (with outliers)
# ------------------------------
def remove_outliers_iqr(df, columns):
    df_clean = df.copy()

    for col in columns:
        Q1 = df_clean[col].quantile(0.25)
        Q3 = df_clean[col].quantile(0.75)
        IQR = Q3 - Q1

        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR

        df_clean = df_clean[
            (df_clean[col] >= lower) & (df_clean[col] <= upper)
        ]

    return df_clean


def clean_data(df):
    print("🧹 Cleaning data...")

    # Remove duplicates
    df = df.drop_duplicates()

    # # Remove outliers only from numeric columns (excluding price)
    # num_cols = df.drop("price", axis=1).select_dtypes(include="number").columns
    # df = remove_outliers_iqr(df, num_cols)

    print("✅ Cleaning completed\n")
    return df


# ------------------------------
# FEATURE ENGINEERING
# ------------------------------
def feature_engineering(df):
    print("⚙️ Feature engineering...")

    # Luxury score
    df["luxury_score"] = (
        (df["airconditioning"] == "yes").astype(int) +
        (df["guestroom"] == "yes").astype(int) +
        (df["basement"] == "yes").astype(int) +
        (df["hotwaterheating"] == "yes").astype(int)
    )

    # Premium location
    df["is_premium_location"] = df["prefarea"]
    df.drop("prefarea", axis=1, inplace=True)

    # Furnishing level (ordinal)
    mapping = {
        "unfurnished": 0,
        "semi-furnished": 1,
        "furnished": 2
    }
    df["furnishing_level"] = df["furnishingstatus"].map(mapping)
    df.drop("furnishingstatus", axis=1, inplace=True)

    print("✅ Feature engineering completed\n")
    return df


# ------------------------------
# ENCODING
# ------------------------------
def encode_data(df):
    print("🔄 Encoding categorical variables...")

    df = pd.get_dummies(df, columns=[
        "mainroad",
        "guestroom",
        "basement",
        "hotwaterheating",
        "airconditioning",
        "is_premium_location"
    ], drop_first=True, dtype=int)

    print("✅ Encoding completed\n")
    return df


# ------------------------------
# SAVE DATA
# ------------------------------
def save_data(df, path):
    print("💾 Saving processed data...")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)

    print(f"✅ Saved to {path}\n")


# ------------------------------
# VISUALIZATION
# ------------------------------
def generate_correlation_heatmap(df):
    print("📊 Generating correlation heatmap...")
    plt.figure(figsize=(12, 10))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", cbar=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    os.makedirs("outputs", exist_ok=True)
    plt.savefig("outputs/correlation_heatmap.png")
    plt.close()
    print("✅ Heatmap saved to outputs/correlation_heatmap.png\n")