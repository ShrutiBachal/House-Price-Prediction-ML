from src.processing import *
from src.train import *

RAW_PATH = "data/raw/housing.csv"
PROCESSED_PATH = "data/processed/processed_data.csv"
MODEL_PATH = "models/best_model.pkl"

def main():
    df = load_data(RAW_PATH)
    df = clean_data(df)
    df = feature_engineering(df)
    df = encode_data(df)
    save_data(df, PROCESSED_PATH)

    # Train model
    train(PROCESSED_PATH, MODEL_PATH)


if __name__ == "__main__":
    main()