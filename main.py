from src.processing import *
from src.train import *
from src.predict import *

RAW_PATH = "data/raw/housing.csv"
PROCESSED_PATH = "data/processed/processed_data.csv"
MODEL_PATH = "models/best_model.pkl"

def main():
    df = load_data(RAW_PATH)
    df = clean_data(df)
    generate_correlation_heatmap(df)
    df = feature_engineering(df)
    df = encode_data(df)
    save_data(df, PROCESSED_PATH)

    # Train model
    train(PROCESSED_PATH, MODEL_PATH)

    new_house = {
        "area": 1500,
        "bedrooms": 3,
        "bathrooms": 2,
        "stories": 2,
        "parking": 1,
        "mainroad": "yes",
        "guestroom": "no",
        "basement": "yes",
        "hotwaterheating": "no",
        "airconditioning": "yes",
        "prefarea": "yes",
        "furnishingstatus": "semi-furnished"
    }

    price = predict_price(new_house)

    print("\n💰 Predicted Price:", round(price, 2))

    visualize_prediction(price)

if __name__ == "__main__":
    main()