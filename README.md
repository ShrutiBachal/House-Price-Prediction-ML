# 🏠 House Price Prediction using Regression Models

---

## 📌 Project Overview

This project builds an **end-to-end Machine Learning pipeline** to predict house prices using structured housing data. It simulates a real-world real estate pricing system by incorporating data preprocessing, feature engineering, model training, evaluation, and prediction.

The project is designed with a **modular and production-like structure**, separating data processing, model training, and prediction logic.

---

## 🎯 Problem Statement

House price estimation is often:

* Inconsistent
* Time-consuming
* Dependent on human judgment

This project solves the problem by:

👉 Building a **data-driven predictive system** using regression models to estimate property prices accurately.

---

## 🏢 Industry Relevance

This system can be used in:

* 🏠 Real Estate Platforms (automated price estimation)
* 🏦 Banks (loan valuation & risk analysis)
* 📊 Investors (market trend analysis)
* 🤝 Brokers (pricing recommendations)

---

## 🛠️ Tech Stack

* **Language:** Python
* **Libraries:**

  * Pandas
  * NumPy
  * Matplotlib
  * Seaborn
  * Scikit-learn
  * Joblib

---

## 📊 Dataset

* Real-world housing dataset (Kaggle)
* Stored in: `data/raw/`
* Processed dataset saved in: `data/processed/`

### Features Used

* Area
* Bedrooms
* Bathrooms
* Stories
* Parking
* Main Road Access
* Guest Room
* Basement
* Air Conditioning
* Hot Water Heating
* Preferred Area
* Furnishing Status

---

## ⚙️ Feature Engineering

The following features were created:

* **Luxury Score** → combination of amenities
* **Furnishing Level** → ordinal encoding
* **Premium Location Flag** → derived from location
* **One-hot encoding** for categorical features

---

## 🧹 Data Processing Pipeline

✔ Remove duplicates
✔ Feature engineering
✔ Encoding categorical variables
✔ Save processed dataset

⚠️ Outlier removal is applied **only on training data** to prevent data leakage.

---

## 🤖 Models Used

* Linear Regression
* Random Forest Regressor

---

## 🧠 Model Strategy

Different feature strategies were used:

* **Linear Regression** → uses engineered features (e.g., `luxury_score`)
* **Random Forest** → uses detailed individual features

---

## 📈 Results

| Model             | R² Score | RMSE   | MAE    |
| ----------------- | -------- | ------ | ------ |
| Linear Regression | ~0.65    | ~1.04M | ~0.81M |
| Random Forest     | ~0.60    | ~1.10M | ~0.83M |

👉 **Best Model:** Linear Regression

📌 Insight:
The dataset shows a mostly **linear relationship**, making Linear Regression more effective than Random Forest.

---

## 🏗️ Project Structure

```text
House-Price-Prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── eda.ipynb
│
├── src/
│   ├── data_processing.py
│   ├── model_training.py
│   ├── predict.py
│
├── models/
│   └── model_bundle.pkl
│
├── images/
├── main.py
├── requirements.txt
└── README.md
```

---

## ▶️ How to Run

### 1. Clone Repository

```bash
git clone https://github.com/your-username/House-Price-Prediction-ML.git
cd House-Price-Prediction-ML
```

### 2. Setup Environment

```bash
python -m venv venv
```

```bash
# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Full Pipeline

```bash
python main.py
```

---

## 🔮 Prediction

Run prediction script:

```bash
python src/predict.py
```

✔ Accepts new house input
✔ Applies same preprocessing
✔ Outputs predicted price
✔ Displays visualization

---

## 📊 Output

### ✔ Terminal Output

* [Terminal output](images/terminal_op.png)

### ✔ Visualizations

* [Price Distribution](outputs/price_distribution.png)
* [Correlation Heatmap](outputs/correlation_heatmap.png)
* [Actual vs Predicted Graph](outputs/actual_vs_predicted.png)

---

## 🧠 Learning Outcomes

* End-to-end ML pipeline design
* Data leakage handling
* Feature engineering techniques
* Model comparison and evaluation
* Modular code structure
* Real-world ML system design

---

## 🚀 Future Improvements

* Add XGBoost / Gradient Boosting
* Hyperparameter tuning
* Deploy using Streamlit
* Add REST API for predictions
* Use larger real-world datasets

---

## ⭐ Conclusion

This project demonstrates a **complete ML workflow** from raw data to prediction, following best practices like:

✔ Avoiding data leakage
✔ Modular architecture
✔ Feature engineering
✔ Model comparison

---
