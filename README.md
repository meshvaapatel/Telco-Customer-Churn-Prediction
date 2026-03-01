# 📊 Customer Churn Prediction (Deep Learning)

An end-to-end Deep Learning application to predict customer attrition. This project uses an **Artificial Neural Network (ANN)** to analyze customer behavior and identifies those at high risk of leaving a service.

---

## 🚀 Overview
This project takes raw telco data, preprocesses it for a neural network, trains a classification model, and deploys it via a **Streamlit** web dashboard. It is optimized to run efficiently on systems with 8GB RAM.

## 🛠️ Tech Stack
* **Language:** Python 3.x
* **Deep Learning:** TensorFlow / Keras
* **Data Science:** Pandas, Scikit-Learn, NumPy
* **Model Deployment:** Streamlit
* **Serialization:** Joblib (for Scalers)

## 📁 Project Structure
```text
├── data/
│   └── telco_churn.csv       # Dataset from Kaggle
├── train.py                  # Data cleaning & Model training script
├── app.py                    # Streamlit Web Application
├── churn_model.h5            # Saved Keras model
├── scaler.pkl                # Saved StandardScaler object
├── requirements.txt          # List of dependencies
└── README.md                 # Project documentation
