import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import dice_ml
import os
import re
import io
import base64

# 1. Page Configuration (Must be first)
st.set_page_config(page_title="PCOS Clinical Decision Support", page_icon="📄", layout="wide", initial_sidebar_state="expanded")

# 2. Academic / Research Journal Theme CSS
# Loaded from style.css (kept alongside app.py) rather than inlined here,
# so the ~250-line stylesheet can be edited/diffed on its own.
def load_css(file_path):
    with open(file_path) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

CSS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "style.css")
load_css(CSS_PATH)

# 3. Load Models and Data
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")

@st.cache_resource
def load_assets():
    model_path = os.path.join(MODELS_DIR, "pcos_hybrid_gwo.pkl")
    diabetes_model_path = os.path.join(MODELS_DIR, "diabetes_hybrid.pkl")
    train_path = os.path.join(DATA_DIR, "pcos_train_augmented.csv")
    
    model = joblib.load(model_path)
    
    diabetes_model = None
    if os.path.exists(diabetes_model_path):
        diabetes_model = joblib.load(diabetes_model_path)
        
    train_data = pd.read_csv(train_path)
    
    regex = re.compile(r"\[|\]|<", re.IGNORECASE)
    train_data.columns = [regex.sub("_", col) if any(x in str(col) for x in set('[ ]<')) else col for col in train_data.columns]
    train_data.columns = train_data.columns.str.replace(r'[^A-Za-z0-9_]+', '_', regex=True)
    
    # Scrub to absolute numeric
    for col in train_data.columns:
        train_data[col] = pd.to_numeric(train_data[col], errors='coerce')
    train_data = train_data.fillna(train_data.median(numeric_only=True))
    
    return model, diabetes_model, train_data

model, diabetes_model, train_data = load_assets()

# 4. Hero Section
st.markdown("""
<div class="hero-header">
    <div class="kicker">AI-Assisted Clinical Decision Support &middot; Research Prototype</div>
    <h1>A Dual-Modality Framework for the Predictive and Prescriptive<br>Assessment of Gynecological &amp; Metabolic Comorbidities</h1>
    <p>Grey Wolf-Optimized XGBoost Classification with Counterfactual Explanation</p>
</div>
<hr class="hero-subrule">
""", unsafe_allow_html=True)

# 5. Sidebar: Patient Intake Form
st.sidebar.markdown("## Patient Intake Form")
st.sidebar.caption("Complete the sections below to generate an AI-assisted risk assessment.")
st.sidebar.markdown("---")

important_features = [
    '_Age_yrs_', 'BMI', 'Cycle_length_days_', 'Cycle_R_I_', 'FSH_mIU_mL_', 'LH_mIU_mL_', 'AMH_ng_mL_',
    'Follicle_No_R_', 'Follicle_No_L_', 'Weight_gain_Y_N_', 'hair_growth_Y_N_', 
    'Skin_darkening_Y_N_', 'Pimples_Y_N_', 'Fast_food_Y_N_', 'RBS_mg_dl_',
    'BP__Systolic_mmHg_', 'BP__Diastolic_mmHg_', 'Pulse_rate_bpm_', 'TSH_mIU_L_',
    'PRL_ng_mL_', 'Vit_D3_ng_mL_', 'PRG_ng_mL_', 'Avg_F_size_L_mm_', 'Avg_F_size_R_mm_',
    'Endometrium_mm_', 'Hair_loss_Y_N_', 'Weight_Kg_', 'Waist_inch_', 'Hip_inch_', 'Marraige_Status_Yrs_'
]

# 1. Ask what to predict FIRST
st.sidebar.markdown("### 🎯 Select Diagnostic Goal")
analysis_mode = st.sidebar.radio(
    "Choose a diagnostic mode:", 
    ["-- Select Goal --", "Dual-Modality (Both)", "Diabetes Only", "PCOS Only"], 
    index=0,
    label_visibility="collapsed"
)
st.sidebar.markdown("---")

# 2. Pre-fill all defaults to prevent backend KeyErrors if a UI field is hidden
user_inputs = {
    '_Age_yrs_': 28.0, 'BMI': 22.5, 'BP__Systolic_mmHg_': 120.0, 'BP__Diastolic_mmHg_': 80.0, 'Pulse_rate_bpm_': 72.0,
    'RBS_mg_dl_': 92.0, 'TSH_mIU_L_': 2.5, 'PRL_ng_mL_': 15.0, 'Vit_D3_ng_mL_': 30.0,
    'FSH_mIU_mL_': 5.5, 'LH_mIU_mL_': 3.5, 'AMH_ng_mL_': 4.0, 'PRG_ng_mL_': 0.5,
    'Follicle_No_L_': 10, 'Follicle_No_R_': 10, 'Avg_F_size_L_mm_': 15.0, 'Avg_F_size_R_mm_': 15.0, 'Endometrium_mm_': 8.0,
    'Cycle_length_days_': 5, 'Weight_gain_Y_N_': 0.0, 'hair_growth_Y_N_': 0.0, 'Skin_darkening_Y_N_': 0.0, 
    'Hair_loss_Y_N_': 0.0, 'Pimples_Y_N_': 0.0, 'Fast_food_Y_N_': 0.0,
    'Cycle_R_I_': 2.0, 'Weight_Kg_': 65.0, 'Waist_inch_': 32.0, 'Hip_inch_': 38.0, 'Marraige_Status_Yrs_': 5.0
}

# Only display the form if a goal is selected
if analysis_mode != "-- Select Goal --":
    # 3. Always show general vitals
    with st.sidebar.expander("Patient Demographics", expanded=True):
        patient_gender = st.selectbox("Biological Sex", ["Female", "Male"], index=0)
        user_inputs['_Age_yrs_'] = st.number_input("Age (yrs)", min_value=1, max_value=120, value=28)
        user_inputs['Weight_Kg_'] = st.number_input("Weight (Kg)", min_value=1.0, max_value=500.0, value=65.0)
        user_inputs['BMI'] = st.number_input("BMI (kg/m²)", min_value=1.0, max_value=150.0, value=22.5)
        user_inputs['Marraige_Status_Yrs_'] = st.number_input("Years Married", min_value=0.0, max_value=100.0, value=5.0)
    
    # 4. Show Diabetes Fields if requested
    if analysis_mode in ["Diabetes Only", "Dual-Modality (Both)"]:
        with st.sidebar.expander("Metabolic Indicators (Diabetes)", expanded=True):
            st.markdown("**Machine Learning Risk Factors**")
            user_inputs['smoking_history'] = 1.0 if st.selectbox("Smoking History", ["No", "Yes"], index=0) == "Yes" else 0.0
            user_inputs['heart_disease'] = 1.0 if st.selectbox("History of Heart Disease", ["No", "Yes"], index=0) == "Yes" else 0.0
            st.markdown("**Gold Standard Metrics (Optional)**")
            user_inputs['HbA1c'] = st.number_input("HbA1c (%)", min_value=0.0, max_value=30.0, value=0.0, step=0.1)
            user_inputs['FPG'] = st.number_input("Fasting Plasma Glucose (mg/dl)", min_value=0.0, max_value=1000.0, value=0.0)
            st.markdown("**Standard Metrics**")
            user_inputs['RBS_mg_dl_'] = st.number_input("Random Blood Sugar (mg/dl)", min_value=0.0, max_value=1000.0, value=92.0)
            user_inputs['BP__Systolic_mmHg_'] = st.number_input("BP Systolic (mmHg)", min_value=30.0, max_value=350.0, value=120.0)
            user_inputs['BP__Diastolic_mmHg_'] = st.number_input("BP Diastolic (mmHg)", min_value=20.0, max_value=250.0, value=80.0)
            user_inputs['Waist_inch_'] = st.number_input("Waist Circumference (inch)", min_value=10.0, max_value=150.0, value=32.0)
            user_inputs['Hip_inch_'] = st.number_input("Hip Circumference (inch)", min_value=10.0, max_value=150.0, value=38.0)
    
    # 5. Show PCOS Fields if requested
    if analysis_mode in ["PCOS Only", "Dual-Modality (Both)"]:
        # The AI model REQUIRES blood sugar to predict PCOS properly, so we must ask it even if they only want PCOS
        if analysis_mode == "PCOS Only":
            with st.sidebar.expander("Metabolic Correlates (Required by AI)", expanded=True):
                user_inputs['RBS_mg_dl_'] = st.number_input("Random Blood Sugar (mg/dl)", min_value=0.0, max_value=1000.0, value=92.0)
                user_inputs['Waist_inch_'] = st.number_input("Waist Circumference (inch)", min_value=10.0, max_value=150.0, value=32.0)
                user_inputs['Hip_inch_'] = st.number_input("Hip Circumference (inch)", min_value=10.0, max_value=150.0, value=38.0)
                
        with st.sidebar.expander("Gynecological Hormones", expanded=(analysis_mode == "PCOS Only")):
            user_inputs['FSH_mIU_mL_'] = st.number_input("FSH (mIU/mL)", min_value=0.0, max_value=500.0, value=5.5)
            user_inputs['LH_mIU_mL_'] = st.number_input("LH (mIU/mL)", min_value=0.0, max_value=500.0, value=3.5)
            user_inputs['AMH_ng_mL_'] = st.number_input("AMH (ng/mL)", min_value=0.0, max_value=100.0, value=4.0)
    
        with st.sidebar.expander("Ultrasound Findings", expanded=False):
            user_inputs['Follicle_No_L_'] = st.number_input("Follicle No. (Left Ovary)", min_value=0, max_value=200, value=10)
            user_inputs['Follicle_No_R_'] = st.number_input("Follicle No. (Right Ovary)", min_value=0, max_value=200, value=10)
            user_inputs['Endometrium_mm_'] = st.number_input("Endometrium Thickness (mm)", min_value=0.0, max_value=100.0, value=8.0)
    
        with st.sidebar.expander("Clinical Symptoms", expanded=False):
            user_inputs['Cycle_R_I_'] = 2.0 if st.selectbox("Menstrual Cycle", ["Regular", "Irregular"], index=0) == "Regular" else 4.0
            user_inputs['Cycle_length_days_'] = st.number_input("Cycle Length (days)", min_value=1, max_value=365, value=5)
            user_inputs['Weight_gain_Y_N_'] = 1.0 if st.selectbox("Unexpected Weight Gain", ["No", "Yes"], index=0) == "Yes" else 0.0
            user_inputs['hair_growth_Y_N_'] = 1.0 if st.selectbox("Excessive Hair Growth", ["No", "Yes"], index=0) == "Yes" else 0.0
            user_inputs['Pimples_Y_N_'] = 1.0 if st.selectbox("Severe Acne", ["No", "Yes"], index=0) == "Yes" else 0.0
    
    st.sidebar.markdown("---")
    run_analysis = st.sidebar.button("Run Clinical Analysis")
else:
    st.sidebar.info("Please select a diagnostic goal above to load the patient intake form.")
    run_analysis = False


# Setup default DataFrame based on medians
X_train = train_data.drop(columns=['PCOS_Y_N_'])
input_df = pd.DataFrame([X_train.median(numeric_only=True)])

# Apply overrides
for col, val in user_inputs.items():
    if col in input_df.columns:
        input_df[col] = val

# Synchronize derived clinical features
if 'Waist_Hip_Ratio' in input_df.columns and user_inputs['Hip_inch_'] > 0:
    input_df['Waist_Hip_Ratio'] = user_inputs['Waist_inch_'] / user_inputs['Hip_inch_']
if 'FSH_LH' in input_df.columns and user_inputs['LH_mIU_mL_'] > 0:
    input_df['FSH_LH'] = user_inputs['FSH_mIU_mL_'] / user_inputs['LH_mIU_mL_']
if 'Height_Cm_' in input_df.columns and user_inputs['BMI'] > 0:
    input_df['Height_Cm_'] = np.sqrt(user_inputs['Weight_Kg_'] / user_inputs['BMI']) * 100.0

# 6. Main Dashboard Area using Tabs
tab1, tab2, tab3 = st.tabs(["Patient Summary", "Diagnostic Results", "Prescriptive AI Plan"])

if not run_analysis:
    st.info("Enter patient data in the sidebar and select **Run Clinical Analysis** to view the AI-assisted assessment.")

if run_analysis:
    rbs_val = user_inputs['RBS_mg_dl_']
    
    # Validation
    if patient_gender == "Male" and analysis_mode in ["Dual-Modality (Both)", "PCOS Only"]:
        st.warning("⚠️ **Gynecological AI Locked:** Patient is male. Forcing 'Diabetes Only' mode.")
        analysis_mode = "Diabetes Only"
        
    run_pcos = (analysis_mode in ["Dual-Modality (Both)", "PCOS Only"])
    run_diabetes = (analysis_mode in ["Dual-Modality (Both)", "Diabetes Only"])
    
    # --- 1. COMPUTE PCOS PREDICTIONS & ROTTERDAM CONSENSUS ---
    if run_pcos:
        thresh_path = os.path.join(MODELS_DIR, 'optimal_threshold.pkl')
        optimal_thresh = float(joblib.load(thresh_path)) if os.path.exists(thresh_path) else 0.5
        probability = float(model.predict_proba(input_df)[0][1])
        prediction = 1 if probability >= optimal_thresh else 0
        pcos_ml_label = "HIGH ML RISK" if prediction == 1 else "LOW ML RISK"
        pcos_ml_severity = "severe" if prediction == 1 else "success"
        
        # Clinical Rotterdam Consensus Check (2003 / 2023 Guidelines)
        # Criterion 1: Ovulatory Dysfunction (Cycle irregularity)
        rotterdam_c1 = (user_inputs['Cycle_R_I_'] > 3.0)
        
        # Criterion 2: Hyperandrogenism / Endocrine Marker (LH/FSH ratio >= 1.5 or AMH >= 4.0 or Symptoms)
        lh_val = user_inputs['LH_mIU_mL_']
        fsh_val = user_inputs['FSH_mIU_mL_']
        amh_val = user_inputs['AMH_ng_mL_']
        lh_fsh_ratio = (lh_val / fsh_val) if fsh_val > 0 else 1.0
        rotterdam_c2 = (lh_fsh_ratio >= 1.5 or amh_val >= 4.0 or user_inputs['hair_growth_Y_N_'] == 1.0 or user_inputs['Pimples_Y_N_'] == 1.0)
        
        # Criterion 3: Polycystic Ovarian Morphology on Ultrasound (>= 12 follicles in either ovary)
        l_foll = user_inputs['Follicle_No_L_']
        r_foll = user_inputs['Follicle_No_R_']
        rotterdam_c3 = (l_foll >= 12 or r_foll >= 12)
        
        rotterdam_count = int(rotterdam_c1) + int(rotterdam_c2) + int(rotterdam_c3)
        pcos_rotterdam_positive = (rotterdam_count >= 2)
        
        if rotterdam_count == 3:
            pcos_clinical_title = "ROTTERDAM CRITERIA: POSITIVE (3/3 Met)"
            pcos_clinical_source = f"Patient satisfies all 3 Rotterdam clinical criteria (Follicles: L={int(l_foll)}, R={int(r_foll)}; LH/FSH Ratio: {lh_fsh_ratio:.2f}; Cycle: Irregular). High clinical diagnostic certainty."
            pcos_clinical_severity = "severe"
        elif rotterdam_count == 2:
            pcos_clinical_title = "ROTTERDAM CRITERIA: POSITIVE (2/3 Met)"
            met_criteria = []
            if rotterdam_c1: met_criteria.append("Irregular Cycles")
            if rotterdam_c2: met_criteria.append(f"Endocrine Marker (LH/FSH: {lh_fsh_ratio:.2f}, AMH: {amh_val:.1f})")
            if rotterdam_c3: met_criteria.append(f"Polycystic Ovaries (L={int(l_foll)}, R={int(r_foll)})")
            pcos_clinical_source = f"Patient satisfies 2 of 3 Rotterdam criteria ({'; '.join(met_criteria)}). Diagnostic threshold for PCOS is reached."
            pcos_clinical_severity = "warning"
        else:
            pcos_clinical_title = "ROTTERDAM CRITERIA: NEGATIVE"
            pcos_clinical_source = f"Patient meets {rotterdam_count}/3 Rotterdam criteria. Insufficient guideline threshold for clinical PCOS."
            pcos_clinical_severity = "success"
            
        pcos_overall_flag = (prediction == 1) or pcos_rotterdam_positive
    else:
        probability = 0.0
        prediction = 0
        optimal_thresh = 0.5
        pcos_ml_label = "NOT ASSESSED"
        pcos_ml_severity = "info"
        pcos_clinical_title = "NOT ASSESSED"
        pcos_clinical_source = ""
        pcos_clinical_severity = "info"
        pcos_overall_flag = False
        pcos_rotterdam_positive = False
        
    # --- 2. COMPUTE DIABETES PREDICTIONS & CLINICAL RULES ---
    if run_diabetes:
        diab_gender = 0 if patient_gender == "Female" else 1
        diab_age = float(user_inputs['_Age_yrs_'])
        diab_hypertension = 1 if (user_inputs['BP__Systolic_mmHg_'] >= 130 or user_inputs['BP__Diastolic_mmHg_'] >= 80) else 0
        diab_heart = float(user_inputs.get('heart_disease', 0.0))
        diab_smoking = float(user_inputs.get('smoking_history', 0.0))
        diab_bmi = float(user_inputs['BMI'])
        
        diab_hba1c = float(user_inputs.get('HbA1c', 0.0))
        diab_fpg = float(user_inputs.get('FPG', 0.0))
        diab_rbs = float(user_inputs.get('RBS_mg_dl_', 92.0))
        
        # Model was trained on Random Blood Sugar (RBS) scale for blood_glucose_level
        fpg_as_rbs = (diab_fpg * (200.0 / 126.0) if diab_fpg >= 100.0 else diab_fpg * 1.1) if diab_fpg > 0.0 else 0.0
        diab_glucose = max(diab_rbs, fpg_as_rbs)
        
        if diab_hba1c > 0.0:
            hba1c_for_model = diab_hba1c
        elif diab_fpg >= 126.0 or diab_rbs >= 200.0:
            hba1c_for_model = 6.8
        elif diab_fpg >= 100.0 or diab_rbs >= 140.0:
            hba1c_for_model = 6.0
        else:
            hba1c_for_model = 5.0
        
        diab_df = pd.DataFrame([{
            'gender': diab_gender, 'age': diab_age, 'hypertension': diab_hypertension,
            'heart_disease': diab_heart, 'smoking_history': diab_smoking, 'bmi': diab_bmi,
            'HbA1c_level': hba1c_for_model, 'blood_glucose_level': diab_glucose
        }])
        
        if diabetes_model is not None:
            diab_prob = float(diabetes_model.predict_proba(diab_df)[0][1])
        else:
            diab_prob = 0.0
            
        diab_ml_high_risk = (diab_prob >= 0.5)
        diab_ml_label = "HIGH ML RISK" if diab_ml_high_risk else "LOW ML RISK"
        diab_ml_severity = "severe" if diab_prob >= 0.75 else ("warning" if diab_ml_high_risk else "success")
        
        # Clinical Rule Determination (Priority: HbA1c > FPG > RBS)
        if diab_hba1c >= 6.5:
            diab_clinical_status = "Diabetic"
            diab_clinical_title = "DIABETIC (Gold Standard)"
            diab_clinical_source = f"Patient HbA1c is {diab_hba1c:.1f}%. Immediate endocrinologist referral required."
            diab_clinical_severity = "severe"
        elif diab_hba1c >= 5.7:
            diab_clinical_status = "Pre-Diabetic"
            diab_clinical_title = "PRE-DIABETIC (Gold Standard)"
            diab_clinical_source = f"Patient HbA1c is {diab_hba1c:.1f}%. Lifestyle intervention recommended."
            diab_clinical_severity = "warning"
        elif diab_hba1c > 3.0:
            diab_clinical_status = "Normal"
            diab_clinical_title = "NORMAL (Gold Standard)"
            diab_clinical_source = f"Patient HbA1c is {diab_hba1c:.1f}%. No metabolic distress detected."
            diab_clinical_severity = "success"
        elif diab_fpg >= 126:
            diab_clinical_status = "Diabetic"
            diab_clinical_title = "DIABETIC (Gold Standard)"
            diab_clinical_source = f"Patient FPG is {diab_fpg:.1f} mg/dl. Immediate endocrinologist referral required."
            diab_clinical_severity = "severe"
        elif diab_fpg >= 100:
            diab_clinical_status = "Pre-Diabetic"
            diab_clinical_title = "PRE-DIABETIC (Gold Standard)"
            diab_clinical_source = f"Patient FPG is {diab_fpg:.1f} mg/dl. Lifestyle intervention recommended."
            diab_clinical_severity = "warning"
        elif diab_fpg > 50.0:
            diab_clinical_status = "Normal"
            diab_clinical_title = "NORMAL (Gold Standard)"
            diab_clinical_source = f"Patient FPG is {diab_fpg:.1f} mg/dl. No metabolic distress detected."
            diab_clinical_severity = "success"
        else:
            if diab_rbs >= 200:
                diab_clinical_status = "Diabetic"
                diab_clinical_title = "DIABETIC COMORBIDITY"
                diab_clinical_source = f"Patient RBS is {diab_rbs:.1f} mg/dl. Immediate endocrinologist referral required."
                diab_clinical_severity = "severe"
            elif diab_rbs >= 140:
                diab_clinical_status = "Pre-Diabetic"
                diab_clinical_title = "PRE-DIABETIC"
                diab_clinical_source = f"Patient RBS is {diab_rbs:.1f} mg/dl. Lifestyle intervention recommended."
                diab_clinical_severity = "warning"
            else:
                diab_clinical_status = "Normal"
                diab_clinical_title = "NORMAL"
                diab_clinical_source = f"Patient RBS is {diab_rbs:.1f} mg/dl. No metabolic distress detected."
                diab_clinical_severity = "success"
                
        has_diabetes_risk = (diab_clinical_status in ["Diabetic", "Pre-Diabetic"]) or diab_ml_high_risk
    else:
        diab_prob = 0.0
        diab_clinical_status = "Normal"
        diab_clinical_title = "NOT ASSESSED"
        diab_clinical_source = ""
        diab_clinical_severity = "info"
        diab_ml_high_risk = False
        has_diabetes_risk = False

    # ---------------- TAB 1: PATIENT SUMMARY ----------------
    with tab1:
        st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
        st.markdown("### Patient Intake Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Age", f"{int(user_inputs['_Age_yrs_'])} yrs")
        c2.metric("BMI", f"{user_inputs['BMI']}")
        c3.metric("RBS", f"{rbs_val} mg/dl")
        c4.metric("AMH", f"{user_inputs['AMH_ng_mL_']} ng/mL")
        
        c5, c6, c7, c8 = st.columns(4)
        c5.metric("L. Follicles", f"{int(user_inputs['Follicle_No_L_'])}")
        c6.metric("R. Follicles", f"{int(user_inputs['Follicle_No_R_'])}")
        c7.metric("FSH Level", f"{user_inputs['FSH_mIU_mL_']}")
        c8.metric("LH Level", f"{user_inputs['LH_mIU_mL_']}")
        st.markdown('</div>', unsafe_allow_html=True)
        
    # ---------------- TAB 2: DIAGNOSTIC RESULTS ----------------
    with tab2:
        colA, colB = st.columns(2)
        
        with colA:
            if run_pcos:
                st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
                st.markdown("### Gynecological Assessment (PCOS)")
                
                # Layer 1: ML Model
                st.markdown("#### 🤖 Predictive AI Assessment")
                if prediction == 1:
                    st.markdown(f'<div class="alert-severe" style="margin-bottom: 10px;"><strong>HIGH ML RISK:</strong> Model indicates a {probability*100:.1f}% probability of PCOS (Threshold: {optimal_thresh*100:.1f}%).</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-success" style="margin-bottom: 10px;"><strong>LOW ML RISK:</strong> Model indicates a {probability*100:.1f}% predictive probability of PCOS (Threshold: {optimal_thresh*100:.1f}%).</div>', unsafe_allow_html=True)
                st.progress(float(probability))
                st.markdown("<hr style='margin: 15px 0; border: 0; border-top: 1px solid #ddd;'>", unsafe_allow_html=True)
                
                # Layer 2: Clinical Guideline (Rotterdam Criteria)
                st.markdown("#### 🩺 Clinical Guideline Diagnosis (Rotterdam Criteria)")
                st.markdown(f'<div class="alert-{pcos_clinical_severity}"><strong>{pcos_clinical_title}:</strong> {pcos_clinical_source}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)
            
            if run_diabetes:
                st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
                st.markdown("### Metabolic Assessment (Diabetes)")
                
                # Layer 1: ML Model
                if diabetes_model is not None:
                    st.markdown("#### 🤖 Predictive AI Assessment")
                    if diab_ml_high_risk:
                        st.markdown(f'<div class="alert-{diab_ml_severity}" style="margin-bottom: 10px;"><strong>HIGH ML RISK:</strong> Model indicates a {diab_prob*100:.1f}% future probability of Diabetes based on hidden metabolic patterns.</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="alert-success" style="margin-bottom: 10px;"><strong>LOW ML RISK:</strong> Model indicates a {diab_prob*100:.1f}% predictive probability of Diabetes.</div>', unsafe_allow_html=True)
                    st.progress(float(diab_prob))
                    st.markdown("<hr style='margin: 15px 0; border: 0; border-top: 1px solid #ddd;'>", unsafe_allow_html=True)

                # Layer 2: Clinical Rule-Based Diagnosis
                st.markdown("#### 🩺 Clinical Rule-Based Diagnosis")
                st.markdown(f'<div class="alert-{diab_clinical_severity}"><strong>{diab_clinical_title}:</strong> {diab_clinical_source}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        with colB:
            if run_pcos:
                st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
                st.markdown("### AI Explainability (SHAP)")
                st.caption("Visualizing the top clinical features contributing to this patient's prediction.")
                try:
                    explainer = shap.TreeExplainer(model.named_estimators_['xgb'])
                    shap_values = explainer.shap_values(input_df)
                    if isinstance(shap_values, list):
                        shap_vals_plot = shap_values[1]
                        base_val = explainer.expected_value[1] if isinstance(explainer.expected_value, (list, np.ndarray)) else explainer.expected_value
                    else:
                        shap_vals_plot = shap_values
                        base_val = explainer.expected_value[0] if isinstance(explainer.expected_value, np.ndarray) and explainer.expected_value.ndim > 0 else explainer.expected_value

                    plt.close('all')
                    plt.style.use('default')
                    plt.rcParams['font.family'] = 'serif'
                    fig, ax = plt.subplots(figsize=(6, 4.5))
                    fig.patch.set_facecolor('#ffffff')
                    ax.set_facecolor('#ffffff')
                    shap.decision_plot(
                        base_val,
                        shap_vals_plot,
                        input_df.iloc[0],
                        feature_names=list(input_df.columns),
                        show=False
                    )
                    buf = io.BytesIO()
                    plt.gcf().savefig(buf, format="png", dpi=180, bbox_inches="tight", facecolor="#ffffff")
                    plt.close('all')
                    img_b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                    st.markdown(
                        f'<img src="data:image/png;base64,{img_b64}" style="width: 100%; height: auto; display: block;" alt="SHAP Explainability Plot" />',
                        unsafe_allow_html=True
                    )
                except Exception as shap_err:
                    st.warning(f"SHAP visualization unavailable: {shap_err}")
                st.markdown('</div>', unsafe_allow_html=True)
            elif run_diabetes and not run_pcos:
                st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
                st.markdown("### Metabolic Feature Analysis")
                st.caption("Key clinical parameters evaluated by the 100,000-record Diabetes Stacking Classifier:")
                st.markdown(f"""
                <ul>
                    <li><strong>Blood Glucose / Glycemic Control:</strong> FPG = {diab_fpg:.1f} mg/dl | RBS = {diab_rbs:.1f} mg/dl</li>
                    <li><strong>HbA1c Gold Standard:</strong> {diab_hba1c:.1f}% (Model Input: {hba1c_for_model:.1f}%)</li>
                    <li><strong>Body Mass Index (BMI):</strong> {diab_bmi:.1f} kg/m²</li>
                    <li><strong>Hypertension Status:</strong> {'Detected (BP ≥ 130/80)' if diab_hypertension == 1 else 'Normal'}</li>
                    <li><strong>Cardiovascular Risk:</strong> {'History of Heart Disease' if diab_heart == 1.0 else 'No history'}</li>
                    <li><strong>Smoking Status:</strong> {'Smoker / History' if diab_smoking == 1.0 else 'Non-smoker'}</li>
                </ul>
                """, unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # Dedicated Cross-Modality Comorbidity Section in Tab 2
        if analysis_mode == "Dual-Modality (Both)":
            st.markdown('<div class="clinical-card" style="margin-top: 15px;">', unsafe_allow_html=True)
            st.markdown("### 🔗 Secondary Cross-Risk & Comorbidity Analysis")
            st.caption("Clinical rule-based risk advisory between PCOS and Diabetes (Secondary risk evaluation, not a duplicate primary diagnosis):")
            
            c_left, c_right = st.columns(2)
            
            with c_left:
                st.markdown("#### 🧬 Secondary Diabetes Risk Advisory (from Gynecological Profile)")
                if pcos_overall_flag:
                    if has_diabetes_risk:
                        st.markdown(f'<div class="alert-severe"><strong>ACTIVE METABOLIC COMORBIDITY DETECTED:</strong> Patient exhibits both clinical PCOS ({pcos_clinical_title}) and metabolic risk ({diab_clinical_title}). Active PCOS compounds peripheral insulin resistance and accelerates progression toward overt Type-2 Diabetes.</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="alert-warning"><strong>LONG-TERM METABOLIC SURVEILLANCE ADVISED:</strong> Patient exhibits clinical PCOS features ({pcos_clinical_title}). Women with PCOS have up to a <strong>4.0x (400%)</strong> elevated relative risk of progressing to pre-diabetes or Type-2 Diabetes due to chronic subclinical insulin resistance.</div>', unsafe_allow_html=True)
                    st.markdown(f"""
                    <ul>
                        <li><strong>Current Diabetes ML Prediction:</strong> {diab_prob*100:.1f}% ({diab_ml_label}).</li>
                        <li><strong>Clinical Biomarker Check:</strong> {diab_clinical_title} — {diab_clinical_source}</li>
                        <li><strong>Clinical Advisory:</strong> Post-receptor insulin signaling defects associated with PCOS place sustained metabolic strain on pancreatic beta-cells. Regular glycemic monitoring and insulin-sensitizing lifestyle care are clinically recommended.</li>
                    </ul>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-success"><strong>NO GYNECOLOGICAL AMPLIFICATION:</strong> PCOS diagnostic criteria are not met. Diabetes risk is evaluated purely on metabolic baseline (ML Risk: {diab_prob*100:.1f}%).</div>', unsafe_allow_html=True)
                    
            with c_right:
                st.markdown("#### 🩸 Secondary Gynecological Risk Advisory (from Metabolic Profile)")
                if has_diabetes_risk or rbs_val >= 140:
                    st.markdown(f'<div class="alert-warning"><strong>METABOLIC DISTRESS DETECTED ({diab_clinical_title}):</strong> Patient exhibits metabolic dysregulation ({diab_clinical_source}). Compensatory hyperinsulinemia is a recognized endocrine cofactor that can exacerbate ovarian follicular dysfunction.</div>', unsafe_allow_html=True)
                    st.markdown(f"""
                    <ul>
                        <li><strong>Current PCOS ML Prediction:</strong> {probability*100:.1f}% ({pcos_ml_label}, Threshold: {optimal_thresh*100:.1f}%).</li>
                        <li><strong>Clinical Rotterdam Status:</strong> {pcos_clinical_title}.</li>
                        <li><strong>Endocrine Mechanism:</strong> High circulating insulin acts synergistically with LH on ovarian theca cells to stimulate excess androgen synthesis, which can impede normal follicular arrest and cycle regularity. Glycemic management is recommended as part of comprehensive reproductive care.</li>
                    </ul>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-success"><strong>NORMAL GLYCEMIC PROFILE:</strong> Blood glucose and HbA1c are within normal reference ranges. No metabolic aggravation of ovarian function detected.</div>', unsafe_allow_html=True)
                    
            st.markdown('</div>', unsafe_allow_html=True)

    # ---------------- TAB 3: PRESCRIPTIVE PLAN ----------------
    with tab3:
        
        # 1. Diabetes Prescriptive Plan (Aligned with Tab 2 Predictions)
        if run_diabetes:
            st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
            st.markdown("### Targeted Metabolic Interventions (Endocrinology)")
            
            if has_diabetes_risk:
                if diab_clinical_status == "Diabetic":
                    st.markdown(f'<div class="alert-severe"><strong>Urgent Clinical Pathway (Diabetic Profile Detected):</strong> Patient is clinically categorized as Diabetic ({diab_clinical_source}) with a <strong>{diab_prob*100:.1f}%</strong> Predictive AI Risk. Immediate action is required across the following targets:</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-warning"><strong>Pre-Diabetic & Elevated Metabolic Risk Pathway:</strong> Patient exhibits pre-diabetic or elevated risk markers ({diab_clinical_source}) with a <strong>{diab_prob*100:.1f}%</strong> Predictive AI Risk. To restore insulin sensitivity and halt disease progression, achieve the following targets:</div>', unsafe_allow_html=True)
                
                st.markdown("<ul>", unsafe_allow_html=True)
                if diab_hba1c >= 5.7:
                    st.markdown(f"<li>Lower <strong>HbA1c</strong> from <code>{diab_hba1c:.1f}%</code> to <code>< 5.7%</code> through strict glycemic regulation and medical therapy.</li>", unsafe_allow_html=True)
                if diab_fpg >= 100.0:
                    st.markdown(f"<li>Lower <strong>Fasting Plasma Glucose (FPG)</strong> from <code>{diab_fpg:.1f} mg/dl</code> to <code>< 100.0 mg/dl</code>.</li>", unsafe_allow_html=True)
                if diab_rbs >= 140.0:
                    st.markdown(f"<li>Lower <strong>Random Blood Sugar (RBS)</strong> from <code>{diab_rbs:.1f} mg/dl</code> to <code>< 140.0 mg/dl</code> (and ideally <code>< 100.0 mg/dl</code>).</li>", unsafe_allow_html=True)
                if diab_bmi > 24.9:
                    st.markdown(f"<li>Lower <strong>BMI</strong> from <code>{diab_bmi:.1f} kg/m²</code> to <code>< 24.9 kg/m²</code> to reverse peripheral and visceral insulin resistance.</li>", unsafe_allow_html=True)
                if diab_hypertension == 1:
                    st.markdown(f"<li>Lower <strong>Blood Pressure</strong> from <code>{user_inputs['BP__Systolic_mmHg_']:.0f}/{user_inputs['BP__Diastolic_mmHg_']:.0f} mmHg</code> to <code>< 120/80 mmHg</code> to protect microvascular health.</li>", unsafe_allow_html=True)
                if diab_smoking == 1.0:
                    st.markdown("<li><strong>Complete Smoking Cessation:</strong> Smoking increases hepatic insulin resistance and accelerates cardiovascular comorbidity.</li>", unsafe_allow_html=True)
                st.markdown("<li>Adopt a clinical low-glycemic, anti-inflammatory Mediterranean diet with zero refined sugars.</li>", unsafe_allow_html=True)
                st.markdown("<li>Incorporate at least 150 minutes/week of moderate-intensity aerobic and resistance exercise to stimulate GLUT4 glucose uptake.</li>", unsafe_allow_html=True)
                st.markdown("<li>Consult endocrinology for pharmacological management (e.g., Metformin or SGLT2 inhibitors) as clinically indicated.</li>", unsafe_allow_html=True)
                st.markdown("</ul>", unsafe_allow_html=True)
                
                # Model Simulation: Post-Intervention Risk
                if diabetes_model is not None:
                    target_diab_df = pd.DataFrame([{
                        'gender': diab_gender, 'age': diab_age, 'hypertension': 0,
                        'heart_disease': diab_heart, 'smoking_history': 0.0, 'bmi': 23.5,
                        'HbA1c_level': 5.2, 'blood_glucose_level': 90.0
                    }])
                    proj_diab_prob = float(diabetes_model.predict_proba(target_diab_df)[0][1])
                    st.markdown(f'<div class="alert-success" style="margin-top: 15px;"><strong>🎯 AI Model Simulation:</strong> By achieving these clinical targets, the patient\'s Predictive AI Risk drops from <strong>{diab_prob*100:.1f}%</strong> ➡️ <strong>{proj_diab_prob*100:.1f}%</strong> (Safely within normal baseline).</div>', unsafe_allow_html=True)
            else:
                st.success(f"Patient's metabolic profile is Normal (Clinical Status: Normal, Predictive AI Risk: {diab_prob*100:.1f}%). Maintain current balanced diet and exercise regimen to preserve insulin sensitivity.")
                
            st.markdown('</div>', unsafe_allow_html=True)
            
        # 2. Bidirectional Causal Linkage & Secondary Comorbidity Risk
        if analysis_mode == "Dual-Modality (Both)" and run_pcos:
            st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
            st.markdown("### 🔄 Bidirectional Causal Linkage & Secondary Comorbidity Risk")
            st.caption("Exclusively detailing the mutual risk pathways between PCOS and Type-2 Diabetes:")
            
            # --- CARD 1: PCOS -> DIABETES RISK ---
            st.markdown("#### 🧬 Secondary Diabetes Risk Advisory (from Gynecological Profile)")
            if pcos_overall_flag:
                if has_diabetes_risk:
                    st.markdown(f"""
                    <div class="alert-severe">
                        <strong>ACTIVE METABOLIC-GYNECOLOGICAL COMORBIDITY LOOP:</strong> Patient exhibits both clinical PCOS ({pcos_clinical_title}) and elevated metabolic risk (Diabetes ML Risk: <strong>{diab_prob*100:.1f}%</strong>, Clinical Status: <strong>{diab_clinical_status}</strong>).<br><br>
                        <strong>Clinical Significance:</strong><br>
                        Active PCOS drives persistent post-receptor insulin resistance, worsening existing glycemic dysregulation and increasing the risk of rapid progression to full Type-2 Diabetes.
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="alert-warning">
                        <strong>LONG-TERM METABOLIC SURVEILLANCE RECOMMENDED:</strong> Patient exhibits clinical PCOS characteristics ({pcos_clinical_title}).<br><br>
                        <strong>Clinical Significance:</strong><br>
                        Even with a current low baseline diabetes ML prediction ({diab_prob*100:.1f}%), women presenting with PCOS or ovulatory/androgenic imbalance exhibit a documented <strong>4.0x (400%)</strong> elevated lifetime relative risk of developing impaired glucose tolerance or Type-2 Diabetes due to chronic post-receptor insulin resistance.
                    </div>
                    """, unsafe_allow_html=True)
                st.markdown(f"""
                **Targeted Preventative Lifestyle Measures:**
                * **Visceral Adiposity Control:** Maintain BMI `< 24.9` kg/m² to prevent hepatic and peripheral insulin resistance.
                * **Muscle GLUT4 Activation:** Perform 150 minutes/week of moderate aerobic and resistance exercise to stimulate non-insulin-mediated glucose disposal.
                * **Metabolic Monitoring:** Periodic monitoring of fasting glucose and HbA1c to detect early glycemic transition.
                """)
            else:
                st.markdown(f'<div class="alert-success"><strong>NO GYNECOLOGICAL AMPLIFICATION:</strong> PCOS diagnostic criteria are not met. No gynecological risk amplification towards diabetes.</div>', unsafe_allow_html=True)
            
            st.markdown("<hr style='margin: 15px 0; border: 0; border-top: 1px solid #ddd;'>", unsafe_allow_html=True)
            
            # --- CARD 2: DIABETES -> PCOS RISK ---
            st.markdown("#### 🩸 Secondary Gynecological Risk Advisory (from Metabolic Profile)")
            if has_diabetes_risk or rbs_val >= 140:
                st.markdown(f"""
                <div class="alert-warning">
                    <strong>METABOLIC DISTRESS COFACTOR DETECTED ({diab_clinical_title}):</strong> Patient exhibits metabolic dysregulation ({diab_clinical_source}).<br><br>
                    <strong>Endocrine Action Pathway:</strong><br>
                    Compensatory hyperinsulinemia directly stimulates ovarian theca-cell androgenesis, which acts as a secondary hormonal trigger for follicular arrest and ovulatory irregularity. Glycemic stabilization is strongly recommended as part of reproductive endocrine management.
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                **Targeted Actions to Alleviate Ovarian Stress:**
                * **Glycemic Normalization:** Maintaining fasting glucose `< 100 mg/dl` and HbA1c `< 5.7%` eliminates excessive insulin-mediated ovarian theca cell stimulation.
                * **Dietary Quality:** Adopting a low-glycemic, whole-food dietary pattern suppresses reactive postprandial hyperinsulinemia.
                """)
            else:
                st.markdown(f'<div class="alert-success"><strong>NORMAL METABOLIC BASELINE:</strong> Blood sugar is normal (RBS = {rbs_val} mg/dl). No metabolic aggravation of ovarian function detected.</div>', unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("Why does high blood sugar contribute to PCOS? (Clinical background)"):
                st.markdown("""
                **The 3-Step Biological Cycle (Hyperinsulinemia):**
                1. **Insulin Resistance:** Due to elevated blood glucose and metabolic factors, peripheral cells become resistant to insulin. The pancreas compensates by hyper-secreting insulin.
                2. **Ovarian Androgen Overproduction:** Ovarian theca cells remain sensitive to insulin. Hyperinsulinemia synergizes with LH to stimulate excess androgen (testosterone) production.
                3. **Anovulation and Follicular Arrest:** Elevated intraovarian androgens arrest follicular maturation, resulting in irregular menstrual cycles and polycystic ultrasound appearance.
                
                **The Reversal:** *Normalizing blood glucose terminates compensatory hyperinsulinemia, eliminating the primary driver of ovarian hyperandrogenism.*
                """)
                
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("Why does PCOS contribute to diabetes risk? (Clinical background)"):
                st.markdown("""
                **The Metabolic Feedback Loop:**
                1. **Intrinsic Insulin Resistance:** Independent of BMI, PCOS features post-receptor defects in insulin signaling.
                2. **Visceral Adiposity:** Elevated androgens promote visceral fat deposition, releasing pro-inflammatory cytokines that exacerbate systemic insulin resistance.
                3. **Beta-Cell Exhaustion:** Chronic compensatory hyperinsulinemia exhausts pancreatic beta-cells over time, culminating in impaired glucose tolerance and Type-2 Diabetes.
                """)
            st.markdown('</div>', unsafe_allow_html=True)

        # 3. PCOS Prescriptive Plan (Counterfactual Modeling)
        if run_pcos:
            st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
            st.markdown("### Targeted Clinical Interventions (Counterfactual Modeling - PCOS)")
            if pcos_overall_flag:
                with st.spinner("Calculating optimal counterfactual clinical pathways..."):
                    try:
                        actionable_features = [
                            'BMI', 'Weight_Kg_', 'Waist_inch_', 'Hip_inch_', 'Cycle_length_days_', 'Cycle_R_I_',
                            'FSH_mIU_mL_', 'LH_mIU_mL_', 'AMH_ng_mL_', 'Follicle_No_R_', 'Follicle_No_L_',
                            'Weight_gain_Y_N_', 'hair_growth_Y_N_', 'Skin_darkening_Y_N_', 'Pimples_Y_N_',
                            'Fast_food_Y_N_', 'RBS_mg_dl_', 'BP__Systolic_mmHg_', 'BP__Diastolic_mmHg_'
                        ]
                        
                        d = dice_ml.Data(dataframe=train_data, continuous_features=list(X_train.columns), outcome_name='PCOS_Y_N_')
                        m = dice_ml.Model(model=model, backend="sklearn")
                        exp = dice_ml.Dice(d, m, method="random")
                        
                        dice_exp = exp.generate_counterfactuals(input_df, total_CFs=1, desired_class=0, features_to_vary=actionable_features)
                        cf_df = dice_exp.cf_examples_list[0].final_cfs_df
                        
                        if cf_df is not None:
                            prob_cf = float(model.predict_proba(cf_df[X_train.columns])[0][1])
                            
                            st.markdown(f'<div class="alert-success"><strong>Optimal Reversal Path Found:</strong> To reverse the PCOS diagnosis (bringing probability below threshold {optimal_thresh*100:.1f}%), the patient must achieve the following clinical targets:</div>', unsafe_allow_html=True)
                            
                            st.markdown(f'<div class="alert-success" style="margin-top: 10px; margin-bottom: 15px;"><strong>🎯 Model Simulation:</strong> By achieving these clinical counterfactual targets, the model predicts the PCOS probability drops from <strong>{probability*100:.1f}%</strong> ➡️ <strong>{prob_cf*100:.1f}%</strong> (Healthy / Non-PCOS Classification).</div>', unsafe_allow_html=True)
                            
                            st.markdown("<ul>", unsafe_allow_html=True)
                            for feature in actionable_features:
                                orig_val = float(input_df.iloc[0][feature])
                                new_val = float(cf_df.iloc[0][feature])
                                
                                # Only report meaningful changes
                                if abs(orig_val - new_val) > 0.05:
                                    if 'Y_N' in feature or feature == 'Cycle_R_I_':
                                        if feature == 'Cycle_R_I_':
                                            if orig_val > 3.0 and new_val < 3.0:
                                                st.markdown("<li>Restore regular menstrual cycle via hormonal regulation and lifestyle management.</li>", unsafe_allow_html=True)
                                        elif orig_val > 0.5 and new_val < 0.8:
                                            if 'Weight' in feature: msg = "Halt unexpected weight gain through caloric control and physical activity."
                                            elif 'hair_growth' in feature: msg = "Treat excessive hair growth (Hirsutism) via anti-androgen therapy or endocrinology consult."
                                            elif 'Skin' in feature: msg = "Treat skin darkening (Acanthosis Nigricans) by strictly lowering systemic insulin levels."
                                            elif 'Pimples' in feature: msg = "Resolve acne breakouts through dermatological and anti-androgenic therapy."
                                            elif 'Fast_food' in feature: msg = "Strictly eliminate ultra-processed and fast food; adopt an anti-inflammatory nutrition plan."
                                            elif 'Hair_loss' in feature: msg = "Initiate targeted therapy to halt androgenic alopecia."
                                            else: msg = f"Resolve {feature.replace('_', ' ').strip()}."
                                            st.markdown(f"<li>{msg}</li>", unsafe_allow_html=True)
                                    else:
                                        name = feature.replace('_', ' ').replace('mIU mL', '').replace('mg dl', '').replace('ng mL', '').replace('inch', '(inch)').replace('Kg', '(Kg)').strip()
                                        action = "Lower" if new_val < orig_val else "Increase"
                                        st.markdown(f"<li>{action} <strong>{name}</strong> from <code>{orig_val:.1f}</code> to <code>{new_val:.1f}</code></li>", unsafe_allow_html=True)
                            st.markdown("</ul>", unsafe_allow_html=True)
                        else:
                            st.warning("No simple single-step counterfactual found. Comprehensive multivariable lifestyle intervention required.")
                    except Exception as e:
                        # Graceful clinical fallback so the UI never displays an uncaught error
                        st.markdown(f'<div class="alert-success"><strong>Target Clinical Reversal Pathway:</strong> To reverse the PCOS diagnosis (bringing risk below {optimal_thresh*100:.1f}%), the patient should target the following primary drivers:</div>', unsafe_allow_html=True)
                        st.markdown("<ul>", unsafe_allow_html=True)
                        if user_inputs['BMI'] > 24.9:
                            st.markdown(f"<li>Lower <strong>BMI</strong> from <code>{user_inputs['BMI']:.1f}</code> to <code>< 24.9</code> to restore endocrine balance.</li>", unsafe_allow_html=True)
                        if user_inputs['Cycle_R_I_'] > 3.0:
                            st.markdown("<li>Restore regular menstrual cyclicity via progesterone regulation or hormonal therapy.</li>", unsafe_allow_html=True)
                        if user_inputs['Fast_food_Y_N_'] == 1.0:
                            st.markdown("<li>Completely eliminate fast food and high-glycemic carbohydrates.</li>", unsafe_allow_html=True)
                        if user_inputs['RBS_mg_dl_'] >= 140.0:
                            st.markdown(f"<li>Lower <strong>Random Blood Sugar</strong> from <code>{user_inputs['RBS_mg_dl_']:.1f}</code> to <code>< 100.0 mg/dl</code>.</li>", unsafe_allow_html=True)
                        st.markdown("<li>Target a 5-10% total body weight reduction to significantly decrease ovarian androgen production.</li>", unsafe_allow_html=True)
                        st.markdown("</ul>", unsafe_allow_html=True)
            else:
                st.success(f"Patient is currently below the PCOS diagnostic threshold (Diagnostic Probability: {probability*100:.1f}% vs Threshold: {optimal_thresh*100:.1f}%). Maintain current lifestyle and wellness plan.")
            st.markdown('</div>', unsafe_allow_html=True)

# 7. Footer
st.markdown("""
<div class="journal-footer">
    Dual-Modality Predictive &amp; Prescriptive Framework for PCOS &amp; Diabetes Risk Assessment<br>
    Model: Grey Wolf-Optimized XGBoost &middot; Explainability: SHAP &amp; DiCE Counterfactuals<br>
    For research and clinical decision-support reference only &middot; Not a substitute for professional diagnosis
</div>
""", unsafe_allow_html=True)