import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score, roc_curve, f1_score)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

df = pd.read_csv("creditcard.csv")

print("Dataset Shape:", df.shape)
print("\nClass Distribution:")
print(df["Class"].value_counts())

# Handle skewed Amount
df["log_amount"] = np.log1p(df["Amount"])

# Convert Time into Hour
df["Hour"] = (df["Time"] // 3600).astype(int)

# Drop original columns
df.drop(["Time", "Amount"], axis=1, inplace=True)

X = df.drop("Class", axis=1)
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# Logistic Regression
log_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(
        random_state=42,
        class_weight="balanced",
        max_iter=1000
    ))
])

# Random Forest
rf_pipeline = Pipeline([
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=3,
        class_weight="balanced",
        random_state=42
    ))
])

# XGBoost
xgb_pipeline = Pipeline([
    ("model", XGBClassifier(
        n_estimators=200,
        max_depth=3,
        learning_rate=0.1,
        random_state=42,
        scale_pos_weight=len(y_train[y_train==0]) / len(y_train[y_train==1]),
        eval_metric="logloss",
    ))
])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    "Logistic Regression": log_pipeline,
    "Random Forest": rf_pipeline,
    "XGBoost": xgb_pipeline
}

print("\nCross Validation ROC-AUC Scores:")

for name, model in models.items():
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=skf,
        scoring="roc_auc"
    )
    print(f"{name}: {scores.mean():.4f}")

xgb_pipeline.fit(X_train, y_train)

y_pred = xgb_pipeline.predict(X_test)
y_prob = xgb_pipeline.predict_proba(X_test)[:, 1]

print("\nFinal XGBoost Results")
print("ROC-AUC:", roc_auc_score(y_test, y_prob))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y_test, y_prob):.4f}")
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - XGBoost")
plt.legend()
plt.show()

threshold_range = np.arange(0.1, 0.9, 0.01)

best_f1 = 0
best_threshold = 0

for t in threshold_range:
    y_temp = (y_prob >= t).astype(int)
    f1 = f1_score(y_test, y_temp)

    if f1 > best_f1:
        best_f1 = f1
        best_threshold = t

print("\nBest Threshold:", best_threshold)
print("Best F1 Score:", best_f1)

# Apply best threshold
y_best = (y_prob >= best_threshold).astype(int)

print("\nConfusion Matrix (Best Threshold):")
print(confusion_matrix(y_test, y_best))

print("\nClassification Report (Best Threshold):")
print(classification_report(y_test, y_best))

feature_importance = pd.Series(
    xgb_pipeline.named_steps["model"].feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

joblib.dump(xgb_pipeline, "fraud_detection_model.pkl")
print("\nModel Saved Successfully!")

model = joblib.load("fraud_detection_model.pkl")
print(model)
