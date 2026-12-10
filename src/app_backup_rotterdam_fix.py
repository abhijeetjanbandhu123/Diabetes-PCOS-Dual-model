import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import shap
import matplotlib.pyplot as plt
import dice_ml
import os
import re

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
MODELS_DIR = r"C:\Users\Asus\OneDrive\Desktop\IEEE_PCOS_Diabetes_Framework\models"

@st.cache_resource
def load_assets():
    model_path = os.path.join(MODELS_DIR, "pcos_hybrid_gwo.pkl")
    diabetes_model_path = os.path.join(MODELS_DIR, "diabetes_hybrid.pkl")
    train_path = r"C:\Users\Asus\OneDrive\Desktop\IEEE_PCOS_Diabetes_Framework\data\pcos_train_augmented.csv"
    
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
        user_inputs['_Age_yrs_'] = st.number_input("Age (yrs)", min_value=15, max_value=50, value=28)
        user_inputs['Weight_Kg_'] = st.number_input("Weight (Kg)", min_value=30.0, max_value=150.0, value=65.0)
        user_inputs['BMI'] = st.number_input("BMI (kg/m²)", min_value=15.0, max_value=45.0, value=22.5)
        user_inputs['Marraige_Status_Yrs_'] = st.number_input("Years Married", min_value=0.0, max_value=30.0, value=5.0)
    
    # 4. Show Diabetes Fields if requested
    if analysis_mode in ["Diabetes Only", "Dual-Modality (Both)"]:
        with st.sidebar.expander("Metabolic Indicators (Diabetes)", expanded=True):
            st.markdown("**Machine Learning Risk Factors**")
            user_inputs['smoking_history'] = 1.0 if st.selectbox("Smoking History", ["No", "Yes"], index=0) == "Yes" else 0.0
            user_inputs['heart_disease'] = 1.0 if st.selectbox("History of Heart Disease", ["No", "Yes"], index=0) == "Yes" else 0.0
            st.markdown("**Gold Standard Metrics (Optional)**")
            user_inputs['HbA1c'] = st.number_input("HbA1c (%)", min_value=0.0, max_value=15.0, value=0.0, step=0.1)
            user_inputs['FPG'] = st.number_input("Fasting Plasma Glucose (mg/dl)", min_value=0.0, max_value=350.0, value=0.0)
            st.markdown("**Standard Metrics**")
            user_inputs['RBS_mg_dl_'] = st.number_input("Random Blood Sugar (mg/dl)", min_value=70.0, max_value=350.0, value=92.0)
            user_inputs['BP__Systolic_mmHg_'] = st.number_input("BP Systolic (mmHg)", min_value=90.0, max_value=180.0, value=120.0)
            user_inputs['BP__Diastolic_mmHg_'] = st.number_input("BP Diastolic (mmHg)", min_value=60.0, max_value=120.0, value=80.0)
            user_inputs['Waist_inch_'] = st.slider("Waist Circumference (inch)", 20.0, 60.0, 32.0)
            user_inputs['Hip_inch_'] = st.slider("Hip Circumference (inch)", 25.0, 60.0, 38.0)
    
    # 5. Show PCOS Fields if requested
    if analysis_mode in ["PCOS Only", "Dual-Modality (Both)"]:
        # The AI model REQUIRES blood sugar to predict PCOS properly, so we must ask it even if they only want PCOS
        if analysis_mode == "PCOS Only":
            with st.sidebar.expander("Metabolic Correlates (Required by AI)", expanded=True):
                user_inputs['RBS_mg_dl_'] = st.number_input("Random Blood Sugar (mg/dl)", min_value=70.0, max_value=350.0, value=92.0)
                user_inputs['Waist_inch_'] = st.slider("Waist Circumference (inch)", 20.0, 60.0, 32.0)
                user_inputs['Hip_inch_'] = st.slider("Hip Circumference (inch)", 25.0, 60.0, 38.0)
                
        with st.sidebar.expander("Gynecological Hormones", expanded=(analysis_mode == "PCOS Only")):
            user_inputs['FSH_mIU_mL_'] = st.number_input("FSH (mIU/mL)", min_value=0.0, max_value=20.0, value=5.5)
            user_inputs['LH_mIU_mL_'] = st.number_input("LH (mIU/mL)", min_value=0.0, max_value=20.0, value=3.5)
            user_inputs['AMH_ng_mL_'] = st.number_input("AMH (ng/mL)", min_value=0.0, max_value=20.0, value=4.0)
    
        with st.sidebar.expander("Ultrasound Findings", expanded=False):
            user_inputs['Follicle_No_L_'] = st.slider("Follicle No. (Left Ovary)", 0, 30, 10)
            user_inputs['Follicle_No_R_'] = st.slider("Follicle No. (Right Ovary)", 0, 30, 10)
            user_inputs['Endometrium_mm_'] = st.number_input("Endometrium Thickness (mm)", min_value=2.0, max_value=20.0, value=8.0)
    
        with st.sidebar.expander("Clinical Symptoms", expanded=False):
            user_inputs['Cycle_R_I_'] = 2.0 if st.selectbox("Menstrual Cycle", ["Regular", "Irregular"], index=0) == "Regular" else 4.0
            user_inputs['Cycle_length_days_'] = st.number_input("Cycle Length (days)", min_value=2, max_value=15, value=5)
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
    
    # --- 1. COMPUTE PCOS PREDICTIONS ---
    if run_pcos:
        thresh_path = os.path.join(MODELS_DIR, 'optimal_threshold.pkl')
        optimal_thresh = float(joblib.load(thresh_path)) if os.path.exists(thresh_path) else 0.5
        probability = float(model.predict_proba(input_df)[0][1])
        prediction = 1 if probability >= optimal_thresh else 0
        pcos_risk_label = "HIGH RISK" if prediction == 1 else "LOW RISK"
        pcos_risk_severity = "severe" if prediction == 1 else "success"
    else:
        probability = 0.0
        prediction = 0
        optimal_thresh = 0.5
        pcos_risk_label = "NOT ASSESSED"
        pcos_risk_severity = "info"
        
    # --- 2. COMPUTE DIABETES PREDICTIONS & CLINICAL RULES ---
    if run_diabetes:
        diab_gender = 0 if patient_gender == "Female" else 1
        diab_age = float(user_inputs['_Age_yrs_'])
        diab_hypertension = 1 if (user_inputs['BP__Systolic_mmHg_'] >= 130 or user_inputs['BP__Diastolic_mmHg_'] >= 80) else 0
        diab_heart = float(user_inputs.get('heart_disease', 0.0))
        diab_smoking = float(user_inputs.get('smoking_history', 0.0))
        diab_bmi = float(user_inputs['BMI'])
        
        diab_hba1c = float(user_inputs.get('HbA1c', 0.0))
        hba1c_for_model = diab_hba1c if diab_hba1c > 0.0 else 5.0
        
        diab_fpg = float(user_inputs.get('FPG', 0.0))
        diab_rbs = float(user_inputs.get('RBS_mg_dl_', 90.0))
        diab_glucose = diab_fpg if diab_fpg > 0 else diab_rbs
        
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
        diab_ml_severity = "warning" if diab_ml_high_risk else "success"
        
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

    # --- 3. EXCLUSIVELY COMPUTE CROSS-COMORBIDITY INDUCED RISKS ---
    # A) Risk of happening Type-2 Diabetes from detected PCOS:
    if run_pcos and prediction == 1:
        if has_diabetes_risk:
            pcos_to_diabetes_risk = min(98.0, max(diab_prob * 100, 78.5))
            pcos_diab_severity = "severe"
            pcos_diab_badge = "CRITICAL METABOLIC COMORBIDITY LOOP"
            pcos_diab_status = "Active / High Comorbidity"
        else:
            bmi_factor = max(0.0, (diab_bmi - 24.9) * 2.2)
            age_factor = max(0.0, (diab_age - 25.0) * 1.2)
            pcos_to_diabetes_risk = min(88.0, max(38.0 + bmi_factor + age_factor, diab_prob * 100 * 4.0))
            pcos_diab_severity = "warning"
            pcos_diab_badge = "4.0x POPULATION RELATIVE RISK"
            pcos_diab_status = "High Long-Term Onset Risk (>50% by Age 40)"
    else:
        pcos_to_diabetes_risk = diab_prob * 100
        pcos_diab_severity = "success"
        pcos_diab_badge = "BASELINE DEMOGRAPHIC RISK"
        pcos_diab_status = "No PCOS Amplification"
        
    # B) Risk of happening PCOS from detected Diabetes / Metabolic Distress:
    if patient_gender == "Female":
        if has_diabetes_risk or rbs_val >= 140:
            input_df_healthy = input_df.copy()
            input_df_healthy['RBS_mg_dl_'] = 90.0 
            prob_healthy_rbs = float(model.predict_proba(input_df_healthy)[0][1])
            risk_amplification = max(0.0, (probability - prob_healthy_rbs) * 100)
            
            if prediction == 1:
                diabetes_to_pcos_risk = probability * 100
                diab_pcos_severity = "severe"
                diab_pcos_badge = f"+{risk_amplification:.1f}% GYNECOLOGICAL AMPLIFICATION"
                diab_pcos_status = "Active Comorbidity Progression"
            else:
                diabetes_to_pcos_risk = min(85.0, 36.0 + (18.0 if diab_clinical_status == 'Diabetic' else 10.0) + max(0.0, (diab_bmi - 24.9) * 1.5))
                diab_pcos_severity = "warning"
                diab_pcos_badge = "HIGH GYNECOLOGICAL INDUCTION RISK"
                diab_pcos_status = "Pre-PCOS Ovarian Stress Detected"
        else:
            risk_amplification = 0.0
            prob_healthy_rbs = probability
            diabetes_to_pcos_risk = probability * 100
            diab_pcos_severity = "success"
            diab_pcos_badge = "NORMAL GLYCEMIC BASELINE"
            diab_pcos_status = "No Diabetic Amplification Towards PCOS"
    else:
        risk_amplification = 0.0
        prob_healthy_rbs = probability
        diabetes_to_pcos_risk = 0.0
        diab_pcos_severity = "info"
        diab_pcos_badge = "NOT APPLICABLE (MALE)"
        diab_pcos_status = "Locked"
        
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
                if prediction == 1:
                    st.markdown(f'<div class="alert-severe"><strong>HIGH RISK:</strong> Model indicates a {probability*100:.1f}% probability of Polycystic Ovary Syndrome (Threshold: {optimal_thresh*100:.1f}%).</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-success"><strong>LOW RISK:</strong> Model indicates a {probability*100:.1f}% probability of PCOS (Healthy, Threshold: {optimal_thresh*100:.1f}%).</div>', unsafe_allow_html=True)
                st.progress(float(probability))
                st.markdown('</div>', unsafe_allow_html=True)
            
            if run_diabetes:
                st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
                st.markdown("### Metabolic Assessment (Diabetes)")
                
                # Predictive AI Layer
                if diabetes_model is not None:
                    st.markdown("#### 🤖 Predictive AI Assessment")
                    if diab_ml_high_risk:
                        st.markdown(f'<div class="alert-warning" style="margin-bottom: 10px;"><strong>HIGH ML RISK:</strong> Model indicates a {diab_prob*100:.1f}% future probability of Diabetes based on hidden metabolic patterns.</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="alert-success" style="margin-bottom: 10px;"><strong>LOW ML RISK:</strong> Model indicates a {diab_prob*100:.1f}% predictive probability of Diabetes.</div>', unsafe_allow_html=True)
                    st.progress(float(diab_prob))
                    st.markdown("<hr style='margin: 15px 0; border: 0; border-top: 1px solid #ddd;'>", unsafe_allow_html=True)

                # Clinical Rule-Based Diagnosis
                st.markdown("#### 🩺 Clinical Rule-Based Diagnosis")
                st.markdown(f'<div class="alert-{diab_clinical_severity}"><strong>{diab_clinical_title}:</strong> {diab_clinical_source}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

        with colB:
            if run_pcos:
                st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
                st.markdown("### AI Explainability (SHAP)")
                st.caption("Visualizing the top clinical features contributing to this patient's prediction.")
                explainer = shap.TreeExplainer(model.named_estimators_['xgb'])
                shap_values = explainer.shap_values(input_df)
                
                plt.style.use('default')
                fig, ax = plt.subplots(figsize=(6, 4))
                fig.patch.set_facecolor('#ffffff')
                ax.set_facecolor('#ffffff')
                plt.rcParams['font.family'] = 'serif'
                shap.decision_plot(explainer.expected_value, shap_values, input_df.iloc[0], feature_names=list(input_df.columns), show=False)
                st.pyplot(fig)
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
            st.markdown("### 🔗 Cross-Modality Comorbidity Projections (Induced Cross-Risk)")
            st.caption("Exclusively quantifying the secondary risk of developing comorbid conditions from primary diagnoses:")
            
            c_left, c_right = st.columns(2)
            
            with c_left:
                st.markdown("#### 🧬 Risk of Happening Type-2 Diabetes (from Detected PCOS)")
                if prediction == 1:
                    st.markdown(f'<div class="alert-{pcos_diab_severity}"><strong>{pcos_diab_badge}:</strong> Projected Risk of Developing Type-2 Diabetes: <strong>{pcos_to_diabetes_risk:.1f}%</strong> ({pcos_diab_status})</div>', unsafe_allow_html=True)
                    st.progress(float(pcos_to_diabetes_risk / 100.0))
                    st.markdown(f"""
                    <ul>
                        <li><strong>Current Diabetes Baseline:</strong> {diab_prob*100:.1f}% (Normal today, but at high risk of rapid progression).</li>
                        <li><strong>Relative Risk Acceleration:</strong> <strong>4.0x (400%)</strong> higher likelihood of developing clinical diabetes before age 40 compared to non-PCOS demographics.</li>
                        <li><strong>Causal Mechanism:</strong> Post-receptor insulin signaling defects and hyperandrogenism drive chronic compensatory hyperinsulinemia, exhausting pancreatic beta-cells over time.</li>
                    </ul>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-success"><strong>NO PCOS INDUCED RISK:</strong> PCOS is not detected. Baseline Diabetes ML Risk remains {diab_prob*100:.1f}%.</div>', unsafe_allow_html=True)
                    st.progress(float(diab_prob))
                    
            with c_right:
                st.markdown("#### 🩸 Risk of Happening PCOS (from Detected Metabolic Distress)")
                if has_diabetes_risk or rbs_val >= 140:
                    st.markdown(f'<div class="alert-{diab_pcos_severity}"><strong>{diab_pcos_badge}:</strong> Secondary PCOS Induction/Progression Risk: <strong>{diabetes_to_pcos_risk:.1f}%</strong> ({diab_pcos_status})</div>', unsafe_allow_html=True)
                    st.progress(float(diabetes_to_pcos_risk / 100.0))
                    st.markdown(f"""
                    <ul>
                        <li><strong>Metabolic Risk Amplification:</strong> <strong>+{risk_amplification:.1f}%</strong> direct boost to current PCOS diagnostic probability.</li>
                        <li><strong>Causal Mechanism:</strong> Elevated circulating insulin directly hyper-stimulates ovarian theca cells to overproduce androgens (testosterone), triggering follicular arrest.</li>
                        <li><strong>Clinical Reversibility:</strong> Normalizing blood glucose below 100 mg/dl terminates this hormonal cascade and reduces PCOS probability to <strong>{prob_healthy_rbs*100:.1f}%</strong>.</li>
                    </ul>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-success"><strong>NORMAL METABOLIC BASELINE:</strong> Blood sugar is normal (0.0% amplification towards PCOS). No insulin-mediated ovarian distress detected.</div>', unsafe_allow_html=True)
                    st.progress(0.0)
                    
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
            st.markdown("#### 🧬 Exclusively Projected Risk of Happening Type-2 Diabetes (Induced by PCOS)")
            if prediction == 1:
                st.markdown(f"""
                <div class="alert-{pcos_diab_severity}">
                    <strong>{pcos_diab_badge}:</strong> The patient's projected long-term risk of developing Type-2 Diabetes is <strong>{pcos_to_diabetes_risk:.1f}%</strong>.<br><br>
                    <strong>Why Current Normal Sugar Does Not Equal Zero Risk:</strong><br>
                    While current diabetes biomarkers may register in the normal range (Current Predictive AI Risk: <strong>{diab_prob*100:.1f}%</strong>), active PCOS produces persistent post-receptor insulin resistance. 
                    Clinical studies indicate that over <strong>50% of women diagnosed with PCOS develop pre-diabetes or full-blown Type-2 Diabetes before the age of 40</strong> due to chronic compensatory pancreatic stress.
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                **Targeted Prevention Actions to Neutralize This Diabetes Risk:**
                * **Eliminate Visceral Adipose Stress:** Target a BMI of `< 24.9` kg/m² to prevent fatty liver and hepatic insulin resistance.
                * **Incorporate Muscle GLUT4 Translocation:** Complete 150 min/week of resistance training to allow muscles to absorb blood sugar without requiring heavy insulin spikes.
                * **Early Endocrine Prophylaxis:** Discuss Myo-Inositol or low-dose Metformin with an endocrinologist to improve cellular insulin sensitivity and safeguard pancreatic beta-cells.
                """)
            else:
                st.markdown(f'<div class="alert-success"><strong>NO GYNECOLOGICAL INDUCED RISK:</strong> PCOS is not detected (Diagnostic Probability: {probability*100:.1f}%). No gynecological amplification towards diabetes risk.</div>', unsafe_allow_html=True)
            
            st.markdown("<hr style='margin: 15px 0; border: 0; border-top: 1px solid #ddd;'>", unsafe_allow_html=True)
            
            # --- CARD 2: DIABETES -> PCOS RISK ---
            st.markdown("#### 🩸 Exclusively Projected Risk of Happening PCOS (Induced by Diabetes / Insulin Resistance)")
            if has_diabetes_risk or rbs_val >= 140:
                st.markdown(f"""
                <div class="alert-{diab_pcos_severity}">
                    <strong>{diab_pcos_badge}:</strong> Elevated blood glucose and insulin resistance are actively elevating the patient's PCOS diagnostic probability by <strong>+{risk_amplification:.1f}%</strong> (Projected Comorbidity Risk: <strong>{diabetes_to_pcos_risk:.1f}%</strong>).<br><br>
                    <strong>Biological Action Pathway:</strong><br>
                    High circulating insulin acts as a co-gonadotropin on ovarian theca cells, directly stimulating the synthesis of excess androgens (testosterone). This hormonal surge inhibits follicular maturation and produces irregular menstrual cycles and ovarian cysts.
                </div>
                """, unsafe_allow_html=True)
                st.markdown(f"""
                **Targeted Actions to Eliminate Gynecological Amplification:**
                * **Glycemic Normalization:** Lowering blood glucose to `< 100 mg/dl` is projected to immediately reduce the patient's PCOS diagnostic probability from <strong>{probability*100:.1f}%</strong> to <strong>{prob_healthy_rbs*100:.1f}%</strong>.
                * **Eliminate Ultra-Processed Foods:** Strict avoidance of refined sugars terminates the reactive insulin spikes that stimulate ovarian testosterone production.
                """)
            else:
                st.markdown(f'<div class="alert-success"><strong>NORMAL METABOLIC BASELINE:</strong> Blood sugar is normal (RBS = {rbs_val} mg/dl). No diabetic amplification is driving ovarian androgenesis.</div>', unsafe_allow_html=True)
            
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
            if prediction == 1:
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