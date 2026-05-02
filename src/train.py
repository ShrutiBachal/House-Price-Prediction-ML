from src.processing import *
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import os


import matplotlib.pyplot as plt

def evaluate_model(model, X_test, y_test, name):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"[{name}] MSE: {mse:.2f} | R2: {r2:.4f}")

    # Visualization: Actual vs Predicted
    plt.figure(figsize=(6,6))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title(f"{name} - Actual vs Predicted")
    os.makedirs("outputs", exist_ok=True)
    plt.savefig(f"outputs/{name.lower().replace(' ', '_')}_actual_vs_predicted.png")
    plt.close()

    return r2, mse

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)


# ------------------------------
# MAIN TRAINING FUNCTION
# ------------------------------
def train(PROCESSED_PATH, MODEL_PATH):

    df = load_data(PROCESSED_PATH)
    X = df.drop("price", axis=1)
    y = df["price"]

    # Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Remove outliers (train only)
    num_cols = ["area", "bedrooms", "stories", "parking"]
    X_train = remove_outliers_iqr(X_train, num_cols)
    y_train = y_train.loc[X_train.index]

    # ------------------------------
    # FEATURE SELECTION
    # ------------------------------

    # Linear Regression (use luxury_score)
    lr_features = [
        "area", "bedrooms", "bathrooms", "stories", "parking",
        "luxury_score", "furnishing_level",
        "mainroad_yes", "is_premium_location_yes"
    ]

    # Random Forest (use detailed features)
    rf_features = [
        "area", "bedrooms", "bathrooms", "stories", "parking",
        "furnishing_level", "mainroad_yes",
        "guestroom_yes", "basement_yes",
        "hotwaterheating_yes", "airconditioning_yes",
        "is_premium_location_yes"
    ]

    # Prepare datasets
    X_lr_train = X_train[lr_features]
    X_lr_test = X_test[lr_features]

    X_rf_train = X_train[rf_features]
    X_rf_test = X_test[rf_features]

    # ------------------------------
    # SCALING (ONLY FOR LR)
    # ------------------------------
    scaler = StandardScaler()

    X_lr_train = scaler.fit_transform(X_lr_train)
    X_lr_test = scaler.transform(X_lr_test)

    # ------------------------------
    # TRAIN MODELS
    # ------------------------------
    print("\n🤖 Training models...")

    lr = LinearRegression()
    lr.fit(X_lr_train, y_train)

    rf = RandomForestRegressor(
        n_estimators=200,
        max_depth=10,
        random_state=42
    )
    rf.fit(X_rf_train, y_train)

    # ------------------------------
    # EVALUATION
    # ------------------------------
    lr_r2, lr_mse = evaluate_model(lr, X_lr_test, y_test, "Linear Regression")
    rf_r2, rf_mse = evaluate_model(rf, X_rf_test, y_test, "Random Forest")

    # Save evaluation results
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/evaluation.txt", "w", encoding="utf-8") as f:
        f.write("Model Evaluation Results\n")
        f.write("========================\n")
        f.write(f"Linear Regression: MSE = {lr_mse:.2f}, R2 = {lr_r2:.4f}\n")
        f.write(f"Random Forest    : MSE = {rf_mse:.2f}, R2 = {rf_r2:.4f}\n")

    # ------------------------------
    # SELECT BEST MODEL
    # ------------------------------
    if lr_r2 > rf_r2:
        bundle = {
            "model": lr,
            "scaler": scaler,
            "model_type": "lr",
            "lr_features": lr_features
        }
        print("\n🏆 Best Model: Linear Regression")
    else:
        bundle = {
            "model": rf,
            "scaler": None,
            "model_type": "rf",
            "rf_features": rf_features
        }
        print("\n🏆 Best Model: Random Forest")

    # ------------------------------
    # SAVE MODEL
    # ------------------------------
    save_model(bundle, MODEL_PATH)

    print("\n🚀 Training completed successfully!")