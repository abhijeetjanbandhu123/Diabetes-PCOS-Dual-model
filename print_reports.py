import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from lightgbm import LGBMClassifier
from imblearn.over_sampling import SMOTE
import re
import warnings
warnings.filterwarnings('ignore')

print("Training models to generate actual classification reports (this may take 2-3 minutes)...\n")

# ==========================================
# 1. KERALA PCOS PIPELINE
# ==========================================
pcos_df = pd.read_csv(r"C:\Users\Asus\OneDrive\Desktop\IEEE_PCOS_Diabetes_Framework\data\PCOS_data.csv")
pcos_target = 'PCOS (Y/N)' if 'PCOS (Y/N)' in pcos_df.columns else pcos_df.columns[-1]
X_pcos = pcos_df.drop(columns=[pcos_target, 'Sl. No', 'Patient File No.'], errors='ignore')
X_pcos.columns = [re.sub(r'[^\w\s]', '', col).replace(' ', '_') for col in X_pcos.columns]

for col in X_pcos.columns:
    X_pcos[col] = pd.to_numeric(X_pcos[col], errors='coerce')
X_pcos = X_pcos.fillna(X_pcos.median())
y_pcos = pd.to_numeric(pcos_df[pcos_target], errors='coerce')

X_train_p, X_test_p, y_train_p, y_test_p = train_test_split(X_pcos, y_pcos, test_size=0.2, random_state=42, stratify=y_pcos)
smote = SMOTE(random_state=42)
X_train_sm_p, y_train_sm_p = smote.fit_resample(X_train_p, y_train_p)

xgb_p = XGBClassifier(n_estimators=300, max_depth=6, random_state=42, use_label_encoder=False, eval_metric='logloss')
rf_p = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
lgb_p = LGBMClassifier(n_estimators=200, max_depth=10, random_state=42, verbose=-1)
meta_p = LogisticRegression(max_iter=1000)
pcos_model = StackingClassifier(estimators=[('xgb', xgb_p), ('rf', rf_p), ('lgb', lgb_p)], final_estimator=meta_p, cv=5)
pcos_model.fit(X_train_sm_p, y_train_sm_p)
pcos_preds = pcos_model.predict(X_test_p)

print("=======================================================")
print("       ACTUAL CLASSIFICATION REPORT: KERALA PCOS       ")
print("=======================================================")
print(classification_report(y_test_p, pcos_preds, target_names=['Healthy (0)', 'PCOS (1)']))


# ==========================================
# 2. DIABETES EHR PIPELINE
# ==========================================
diab_df = pd.read_csv(r"C:\Users\Asus\OneDrive\Desktop\IEEE_PCOS_Diabetes_Framework\data\diabetes_prediction_dataset.csv")
diab_target = 'diabetes' if 'diabetes' in diab_df.columns else diab_df.columns[-1]
X_diab = diab_df.drop(columns=[diab_target])
X_diab.columns = [re.sub(r'[^\w\s]', '', col).replace(' ', '_') for col in X_diab.columns]

for col in X_diab.columns:
    if X_diab[col].dtype == 'object':
        X_diab = pd.get_dummies(X_diab, columns=[col], drop_first=True)
y_diab = pd.to_numeric(diab_df[diab_target], errors='coerce')

X_train_d, X_test_d, y_train_d, y_test_d = train_test_split(X_diab, y_diab, test_size=0.2, random_state=42, stratify=y_diab)
smote_d = SMOTE(random_state=42)
X_train_sm_d, y_train_sm_d = smote_d.fit_resample(X_train_d, y_train_d)

xgb_d = XGBClassifier(n_estimators=100, max_depth=6, random_state=42, use_label_encoder=False, eval_metric='logloss')
rf_d = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42)
lgb_d = LGBMClassifier(n_estimators=100, max_depth=10, random_state=42, verbose=-1)
meta_d = LogisticRegression(max_iter=1000)
diab_model = StackingClassifier(estimators=[('xgb', xgb_d), ('rf', rf_d), ('lgb', lgb_d)], final_estimator=meta_d, cv=3)
diab_model.fit(X_train_sm_d, y_train_sm_d)
diab_preds = diab_model.predict(X_test_d)

print("\n=======================================================")
print("     ACTUAL CLASSIFICATION REPORT: DIABETES EHR        ")
print("=======================================================")
print(classification_report(y_test_d, diab_preds, target_names=['Healthy (0)', 'Diabetes (1)']))