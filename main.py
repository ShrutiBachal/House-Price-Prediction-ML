# ==============================
# MAIN PIPELINE RUNNER
# ==============================

from src.processing import (
    load_data,
    clean_data,
    feature_engineering,
    encode_data,
    save_data
)

RAW_PATH = "data/raw/housing.csv"
PROCESSED_PATH = "data/processed/processed_data.csv"


def main():
    df = load_data(RAW_PATH)

    df = clean_data(df)

    df = feature_engineering(df)

    df = encode_data(df)

    save_data(df, PROCESSED_PATH)

    print("🚀 Pipeline completed successfully!")


if __name__ == "__main__":
    main()