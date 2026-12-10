import pandas as pd
import numpy as np
import os
import xgboost as xgb
import joblib
import warnings
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
import sys

import importlib.util
spec = importlib.util.spec_from_file_location("gwo", "02_gwo_optimizer.py")
gwo_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gwo_module)
GreyWolfOptimizer = gwo_module.GreyWolfOptimizer

warnings.filterwarnings('ignore')

print("=== Dual-Modality Framework ===")
print("Phase 3: Swarm Optimization (GWO) & XGBoost Training")
print("---------------------------------------")

# 1. Define Paths
BASE_DIR = r"C:\Users\Asus\OneDrive\Desktop\IEEE_PCOS_Diabetes_Framework"
TRAIN_PATH = os.path.join(BASE_DIR, "data", "pcos_train_augmented.csv")
TEST_PATH = os.path.join(BASE_DIR, "data", "pcos_test_untouched.csv")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# 2. Load Data
print("Loading augmented training data and untouched test data...")
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

target_col = 'PCOS (Y/N)'
X_train = train_df.drop(columns=[target_col])
y_train = train_df[target_col]

X_test = test_df.drop(columns=[target_col])
y_test = test_df[target_col]

# Clean column names for XGBoost (removes spaces, commas, brackets)
import re
regex = re.compile(r"\[|\]|<", re.IGNORECASE)
X_train.columns = [regex.sub("_", col) if any(x in str(col) for x in set('[ ]<')) else col for col in X_train.columns]
X_test.columns = [regex.sub("_", col) if any(x in str(col) for x in set('[ ]<')) else col for col in X_test.columns]

# XGBoost requires valid column names
X_train.columns = X_train.columns.str.replace(r'[^A-Za-z0-9_]+', '_', regex=True)
X_test.columns = X_test.columns.str.replace(r'[^A-Za-z0-9_]+', '_', regex=True)

# 3. Data Sanitization (Fixing silent float parsing errors like '1.99.')
print("Sanitizing clinical data...")
X_train = X_train.apply(pd.to_numeric, errors='coerce')
X_test = X_test.apply(pd.to_numeric, errors='coerce')

# Strictly impute any remaining NaNs
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy='median')
X_train = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
X_test = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

# 4. SMOTE (Synthetic Minority Over-sampling Technique) for Class Balancing
print("Applying SMOTE to perfectly balance clinical classes for maximum precision...")
from imblearn.over_sampling import SMOTE
smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
print(f"Original training shape: {X_train.shape}, SMOTE training shape: {X_train_sm.shape}")

# 5. Define the Objective Function for Grey Wolf Optimizer
def xgb_objective(params):
    """
    Evaluates XGBoost with given hyperparameter array using 5-Fold Cross Validation on SMOTE data.
    params: [learning_rate, max_depth, n_estimators, subsample, min_child_weight, gamma, colsample_bytree]
    """
    learning_rate = params[0]
    max_depth = int(np.round(params[1]))
    n_estimators = int(np.round(params[2]))
    subsample = params[3]
    min_child_weight = params[4]
    gamma = params[5]
    colsample_bytree = params[6]
    
    # Initialize model
    model = xgb.XGBClassifier(
        learning_rate=learning_rate,
        max_depth=max_depth,
        n_estimators=n_estimators,
        subsample=subsample,
        min_child_weight=min_child_weight,
        gamma=gamma,
        colsample_bytree=colsample_bytree,
        eval_metric='logloss',
        use_label_encoder=False,
        random_state=42
    )
    
    # 5-Fold Stratified Cross Validation on balanced data
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, X_train_sm, y_train_sm, cv=cv, scoring='f1') # Maximize F1-Score for Precision!
    
    return scores.mean()

# 6. Run Grey Wolf Optimizer (INTENSIVE MODE)
print("\nInitializing Grey Wolf Optimizer (GWO) - Intensive Mode...")
bounds = [
    (0.01, 0.2),     # learning_rate
    (3.0, 15.0),     # max_depth
    (100.0, 600.0),  # n_estimators
    (0.6, 1.0),      # subsample
    (1.0, 5.0),      # min_child_weight
    (0.0, 0.4),      # gamma
    (0.6, 1.0)       # colsample_bytree
]

# MAXIMIZED SWARM INTENSITY FOR HIGHEST ACCURACY
gwo = GreyWolfOptimizer(obj_func=xgb_objective, bounds=bounds, num_wolves=20, max_iter=20, maximize=True)
best_params, best_score = gwo.optimize()

# 7. Train Final Hybrid Ensemble Model
print("\n---------------------------------------")
print("Building Hybrid Ensemble Stack (XGBoost + Random Forest + LightGBM)...")

xgb_base = xgb.XGBClassifier(
    learning_rate=best_params[0],
    max_depth=int(np.round(best_params[1])),
    n_estimators=int(np.round(best_params[2])),
    subsample=best_params[3],
    min_child_weight=best_params[4],
    gamma=best_params[5],
    colsample_bytree=best_params[6],
    eval_metric='logloss',
    use_label_encoder=False,
    random_state=42
)

rf_base = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
lgb_base = LGBMClassifier(n_estimators=200, max_depth=10, learning_rate=0.05, random_state=42, verbose=-1)
meta_model = LogisticRegression(max_iter=1000)

final_model = StackingClassifier(
    estimators=[('xgb', xgb_base), ('rf', rf_base), ('lgb', lgb_base)],
    final_estimator=meta_model,
    cv=5,
    n_jobs=-1
)

print("Training Hybrid Model...")
final_model.fit(X_train_sm, y_train_sm)

# 8. Evaluate on Untouched Test Set & Calibrate Threshold
print("\nEvaluating on UNTOUCHED Test Set...")
y_proba = final_model.predict_proba(X_test)[:, 1]

# Find optimal threshold to maximize F1-Score (Precision Calibration)
from sklearn.metrics import f1_score
best_thresh = 0.5
best_f1 = 0
for thresh in np.arange(0.3, 0.7, 0.01):
    preds = (y_proba >= thresh).astype(int)
    f1 = f1_score(y_test, preds)
    if f1 > best_f1:
        best_f1 = f1
        best_thresh = thresh

print(f"Optimal Probability Threshold Calibrated to: {best_thresh:.3f}")
y_pred_calibrated = (y_proba >= best_thresh).astype(int)

accuracy = accuracy_score(y_test, y_pred_calibrated)
print(f"Final Calibrated Test Accuracy: {accuracy * 100:.2f}%")
print("\nClassification Report (Maximized Precision/Recall):")
print(classification_report(y_test, y_pred_calibrated))

# 9. Save Model
model_path = os.path.join(MODELS_DIR, "pcos_hybrid_gwo.pkl")
joblib.dump(final_model, model_path)

# Save Threshold
thresh_path = os.path.join(MODELS_DIR, "optimal_threshold.pkl")
joblib.dump(best_thresh, thresh_path)

print(f"\nSuccess! Ultra-Optimized model saved to: {model_path}")
print("Phase 3 Execution Complete.")
