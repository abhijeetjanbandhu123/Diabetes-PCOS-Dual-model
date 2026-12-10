# Dual-Modality Clinical Decision Support System for PCOS and Type-2 Diabetes Risk Prediction

An end-to-end **Predictive and Prescriptive Clinical Decision Support System (CDSS)** combining **Grey Wolf Optimizer (GWO)** hyperparameter tuning, **Triple Stacking Ensembles** (XGBoost, Random Forest, LightGBM with Logistic Regression meta-classifier), **SMOTE/CTGAN** imbalance handling, **SHAP** local explainability, **DiCE** counterfactual prescriptions, and international clinical guideline checks (Rotterdam Criteria & ADA Glycemic Rules), deployed via **Streamlit**.

## Key Features
- **Dual-Modality Predictive Engines:**
  - **PCOS Diagnostic Engine** (Kerala PCOS Dataset, 541 records): **93.58% Accuracy**, **97.00% Precision**, **0.92 F1-score**.
  - **Diabetes Metabolic Engine** (Diabetes EHR Dataset, 100,000 records): **94.64% Accuracy**, **95.00% Precision**, **0.92 F1-score**.
  - **External Generalization** (Pima Indians Dataset, 768 records): **76.62% Accuracy**, **0.74 F1-score** (zero data leakage).
- **Two-Layer Clinical Safety Architecture:** Pairs empirical ML risk probabilities with gold-standard clinical guidelines (Rotterdam Consensus for PCOS; HbA1c / FPG / RBS thresholds for Diabetes).
- **Explainable & Prescriptive AI:** Real-time SHAP decision plots and DiCE counterfactual clinical reversal targets.
- **Secondary Cross-Risk Advisory:** Highlights bidirectional metabolic–gynecological comorbidity surveillance between PCOS and Type-2 Diabetes.

## Project Structure
- `src/01_ctgan_synthesizer.py` — Stratified train/test split and minority-class CTGAN synthesis.
- `src/02_gwo_optimizer.py` — Grey Wolf Optimizer for XGBoost hyperparameter tuning.
- `src/03_train_models.py` — PCOS stacking ensemble training & threshold calibration.
- `src/04_train_diabetes_model.py` — 100k-record Diabetes stacking ensemble training.
- `src/app.py` — Streamlit clinical web application (`src/style.css` styling).
- `models/` — Pre-trained `.pkl` model artifacts and optimal threshold.
- `data/` — Clinical datasets and untouched test split.
- `generate_figures.py` & `print_reports.py` — Publication figures and classification reports.

## Running Locally
```bash
pip install -r requirements.txt
python -m streamlit run src/app.py
```
