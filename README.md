# Credit Card Fraud Detection System

## Project Overview

This project builds a **Machine Learning system to detect fraudulent credit card transactions**.
It includes data preprocessing, feature engineering, model training, evaluation, and API deployment using **FastAPI**.

The goal is to detect fraudulent transactions accurately while handling **highly imbalanced data**.

---

## Dataset

The dataset used is the **Credit Card Fraud Detection dataset** containing transactions made by European cardholders.

Features include:

* V1–V28 (PCA transformed features)
* Amount (transaction amount)
* Time (transaction time)
* Class (target variable)

Class distribution:

* 0 → Normal transactions
* 1 → Fraud transactions

The dataset is **highly imbalanced**.

---

## Technologies Used

* Python
* NumPy
* Pandas
* Scikit-learn
* XGBoost
* FastAPI
* Matplotlib
* Joblib

---

## Machine Learning Workflow

1. Data Loading
2. Feature Engineering
3. Train-Test Split
4. Model Training
5. Model Evaluation
6. Cross Validation
7. ROC-AUC Analysis
8. Threshold Tuning
9. Model Saving
10. API Deployment

---

## Feature Engineering

Two additional features were created:

* **log_amount** → log transformation of Amount (to reduce skewness)
* **Hour** → extracted from Time feature

Original features removed:

* Time
* Amount

---

## Models Implemented

* Logistic Regression
* Random Forest
* XGBoost

Models were evaluated using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC-AUC

---

## Model Evaluation

Since fraud detection is an **imbalanced classification problem**, the main evaluation metrics used were:

* Recall
* F1 Score
* ROC-AUC

Threshold tuning was applied to improve fraud detection performance.

---

## API Deployment

The trained model was deployed using **FastAPI**.

Endpoints:

### Home Endpoint

GET /

Returns API status.

### Prediction Endpoint

POST /predict

Accepts transaction features and returns fraud prediction.

Example request:

```
{
 "V1": -1.359807,
 "V2": -0.072781,
 "V3": 2.536346,
 ...
 "log_amount": 2.3,
 "Hour": 13
}
```

Example response:

```
{
 "prediction": 0,
 "fraud_probability": 0.002
}
```

---

## Project Structure

```
credit-card-fraud-detection
│
├── app.py
├── credit_card_fraud_detection.py
├── fraud_detection_model.pkl
├── creditcard.csv
├── requirements.txt
└── README.md
```

---

## How to Run the Project

Install dependencies:

```
pip install -r requirements.txt
```

Run the FastAPI server:

```
uvicorn app:app --reload
```

Open the API documentation:

```
http://127.0.0.1:8000/docs
```

---

## Future Improvements

* Docker deployment
* Cloud deployment (AWS / GCP)
* Model monitoring
* Data drift detection

---

## Author

Subash
Machine Learning / AI Engineer
