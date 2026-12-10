import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

print("Loading Generalized Diabetes Dataset (100k+ Records)...")
df = pd.read_csv('../data/diabetes_prediction_dataset.csv')

# Features: gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level
X = df.drop(columns=['diabetes'])
y = df['diabetes']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"Training on {len(X_train)} records...")
# Base Model 1: Optimized XGBoost
xgb_base = XGBClassifier(
    n_estimators=300,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss'
)

# Base Model 2: Random Forest
rf_base = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)

# Base Model 3: LightGBM
lgb_base = LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.05, random_state=42, verbose=-1)

# Meta Model: Logistic Regression
meta_model = LogisticRegression(max_iter=1000)

model = StackingClassifier(
    estimators=[('xgb', xgb_base), ('rf', rf_base), ('lgb', lgb_base)],
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Evaluating Diabetes ML Model...")
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc * 100:.2f}%")
print(classification_report(y_test, y_pred))

# Save the model
os.makedirs('../models', exist_ok=True)
joblib.dump(model, '../models/diabetes_hybrid.pkl')
print("Model saved to models/diabetes_hybrid.pkl successfully!")
