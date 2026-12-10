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
    
    if run_pcos:
        # Load calibrated optimal threshold if it exists
        thresh_path = os.path.join(MODELS_DIR, 'optimal_threshold.pkl')
        if os.path.exists(thresh_path):
            optimal_thresh = joblib.load(thresh_path)
        else:
            optimal_thresh = 0.5
            
        probability = model.predict_proba(input_df)[0][1]
        prediction = 1 if probability >= optimal_thresh else 0
        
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
                    st.markdown(f'<div class="alert-severe"><strong>HIGH RISK:</strong> Model indicates a {probability*100:.1f}% probability of Polycystic Ovary Syndrome.</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="alert-success"><strong>LOW RISK:</strong> Model indicates a {probability*100:.1f}% probability of PCOS (Healthy).</div>', unsafe_allow_html=True)
                st.progress(float(probability))
                st.markdown('</div>', unsafe_allow_html=True)
            
            if run_diabetes:
                st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
                st.markdown("### Metabolic Assessment (Diabetes)")
                
                # --- NEW ML PREDICTION LAYER ---
                if diabetes_model is not None:
                    diab_gender = 0 if patient_gender == "Female" else 1
                    diab_age = user_inputs['_Age_yrs_']
                    diab_hypertension = 1 if (user_inputs['BP__Systolic_mmHg_'] >= 130 or user_inputs['BP__Diastolic_mmHg_'] >= 80) else 0
                    diab_heart = user_inputs.get('heart_disease', 0.0)
                    diab_smoking = user_inputs.get('smoking_history', 0.0)
                    diab_bmi = user_inputs['BMI']
                    
                    diab_hba1c = user_inputs.get('HbA1c', 5.0)
                    if diab_hba1c == 0.0: diab_hba1c = 5.0
                    
                    diab_fpg = user_inputs.get('FPG', 0.0)
                    diab_rbs = user_inputs.get('RBS_mg_dl_', 90.0)
                    diab_glucose = diab_fpg if diab_fpg > 0 else diab_rbs
                    
                    diab_df = pd.DataFrame([{
                        'gender': diab_gender, 'age': diab_age, 'hypertension': diab_hypertension,
                        'heart_disease': diab_heart, 'smoking_history': diab_smoking, 'bmi': diab_bmi,
                        'HbA1c_level': diab_hba1c, 'blood_glucose_level': diab_glucose
                    }])
                    
                    diab_prob = diabetes_model.predict_proba(diab_df)[0][1]
                    
                    st.markdown("#### 🤖 Predictive AI Assessment")
                    if diab_prob >= 0.5:
                        st.markdown(f'<div class="alert-warning" style="margin-bottom: 10px;"><strong>HIGH ML RISK:</strong> Model indicates a {diab_prob*100:.1f}% future probability of Diabetes based on hidden metabolic patterns.</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="alert-success" style="margin-bottom: 10px;"><strong>LOW ML RISK:</strong> Model indicates a {diab_prob*100:.1f}% predictive probability of Diabetes.</div>', unsafe_allow_html=True)
                    st.progress(float(diab_prob))
                    st.markdown("<hr style='margin: 15px 0; border: 0; border-top: 1px solid #ddd;'>", unsafe_allow_html=True)

                st.markdown("#### 🩺 Clinical Rule-Based Diagnosis")
                
                hba1c = user_inputs.get('HbA1c', 0.0)
                fpg = user_inputs.get('FPG', 0.0)
                
                # Priority 1: HbA1c (Gold Standard)
                if hba1c >= 6.5:
                    st.markdown(f'<div class="alert-severe"><strong>DIABETIC (Gold Standard):</strong> Patient HbA1c is {hba1c}%. Immediate endocrinologist referral required.</div>', unsafe_allow_html=True)
                elif hba1c >= 5.7:
                    st.markdown(f'<div class="alert-warning"><strong>PRE-DIABETIC (Gold Standard):</strong> Patient HbA1c is {hba1c}%. Lifestyle intervention recommended.</div>', unsafe_allow_html=True)
                elif hba1c > 3.0:
                    st.markdown(f'<div class="alert-success"><strong>NORMAL (Gold Standard):</strong> Patient HbA1c is {hba1c}%. No metabolic distress detected.</div>', unsafe_allow_html=True)
                
                # Priority 2: FPG (Gold Standard)
                elif fpg >= 126:
                    st.markdown(f'<div class="alert-severe"><strong>DIABETIC (Gold Standard):</strong> Patient FPG is {fpg} mg/dl. Immediate endocrinologist referral required.</div>', unsafe_allow_html=True)
                elif fpg >= 100:
                    st.markdown(f'<div class="alert-warning"><strong>PRE-DIABETIC (Gold Standard):</strong> Patient FPG is {fpg} mg/dl. Lifestyle intervention recommended.</div>', unsafe_allow_html=True)
                elif fpg > 50.0:
                    st.markdown(f'<div class="alert-success"><strong>NORMAL (Gold Standard):</strong> Patient FPG is {fpg} mg/dl. No metabolic distress detected.</div>', unsafe_allow_html=True)
                
                # Priority 3: RBS (Standard Screening)
                else:
                    if rbs_val >= 200:
                        st.markdown(f'<div class="alert-severe"><strong>DIABETIC COMORBIDITY:</strong> Patient RBS is {rbs_val} mg/dl. Immediate endocrinologist referral required.</div>', unsafe_allow_html=True)
                    elif rbs_val >= 140:
                        st.markdown(f'<div class="alert-warning"><strong>PRE-DIABETIC:</strong> Patient RBS is {rbs_val} mg/dl. Lifestyle intervention recommended.</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="alert-success"><strong>NORMAL:</strong> Patient RBS is {rbs_val} mg/dl. No metabolic distress detected.</div>', unsafe_allow_html=True)
                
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
                st.info("SHAP Explainability is disabled in 'Diabetes Only' mode.")

    # ---------------- TAB 3: PRESCRIPTIVE PLAN ----------------
    with tab3:
        
        # 1. Diabetes Prescriptive Plan (Rule-Based)
        if run_diabetes:
            st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
            st.markdown("### Targeted Metabolic Interventions (Endocrinology)")
            
            if rbs_val >= 200:
                st.markdown('<div class="alert-severe"><strong>Urgent Clinical Pathway:</strong> To reverse the Severe Diabetic Comorbidity, the patient must achieve the following clinical targets:</div>', unsafe_allow_html=True)
                st.markdown("<ul>", unsafe_allow_html=True)
                st.markdown(f"<li>Lower <strong>Random Blood Sugar (RBS)</strong> from <code>{rbs_val:.1f}</code> to <code>< 140.0</code> (Immediate goal) and eventually <code>< 100.0</code>.</li>", unsafe_allow_html=True)
                if user_inputs['BMI'] > 25.0:
                    st.markdown(f"<li>Lower <strong>BMI</strong> from <code>{user_inputs['BMI']:.1f}</code> to <code>< 24.9</code> to restore insulin sensitivity.</li>", unsafe_allow_html=True)
                if user_inputs['BP__Systolic_mmHg_'] > 130.0:
                    st.markdown(f"<li>Lower <strong>Systolic BP</strong> from <code>{user_inputs['BP__Systolic_mmHg_']:.1f}</code> to <code>< 120.0</code> to protect vascular health.</li>", unsafe_allow_html=True)
                st.markdown("<li>Initiate pharmacological intervention (e.g., Metformin or Insulin therapy) as per endocrinologist guidelines.</li>", unsafe_allow_html=True)
                st.markdown("<li>Strictly eliminate fast food and adopt a low-glycemic, anti-inflammatory diet.</li>", unsafe_allow_html=True)
                st.markdown("</ul>", unsafe_allow_html=True)
            elif rbs_val >= 140:
                st.markdown('<div class="alert-warning"><strong>Pre-Diabetic Reversal Path:</strong> To reverse the Pre-Diabetic state, the patient must achieve the following clinical targets:</div>', unsafe_allow_html=True)
                st.markdown("<ul>", unsafe_allow_html=True)
                st.markdown(f"<li>Lower <strong>Random Blood Sugar (RBS)</strong> from <code>{rbs_val:.1f}</code> to <code>< 100.0</code>.</li>", unsafe_allow_html=True)
                if user_inputs['BMI'] > 25.0:
                    st.markdown(f"<li>Lower <strong>BMI</strong> from <code>{user_inputs['BMI']:.1f}</code> to <code>< 24.9</code> to restore insulin sensitivity.</li>", unsafe_allow_html=True)
                st.markdown("<li>Implement strict lifestyle and dietary modifications (low-glycemic index foods).</li>", unsafe_allow_html=True)
                st.markdown("<li>Increase cardiovascular exercise to naturally consume excess blood glucose.</li>", unsafe_allow_html=True)
                st.markdown("</ul>", unsafe_allow_html=True)
            else:
                st.success("Patient's metabolic profile is normal. Maintain current diet and exercise regimen to prevent future insulin resistance.")
                
            st.markdown('</div>', unsafe_allow_html=True)
            
        if analysis_mode == "Dual-Modality (Both)" and run_pcos:
            # Comorbidity Linkage
            st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
            st.markdown("### Bidirectional Causal Linkage")
            
            # 1. Diabetes -> PCOS Link
            if rbs_val >= 140:
                input_df_healthy = input_df.copy()
                input_df_healthy['RBS_mg_dl_'] = 90.0 
                prob_healthy_rbs = model.predict_proba(input_df_healthy)[0][1]
                risk_amplification = (probability - prob_healthy_rbs) * 100
                
                st.markdown(f"""
                <div class="alert-warning">
                    <strong>Metabolic ➡️ Gynecological Pathway:</strong><br><br>
                    By computationally simulating a reversal of the patient's Diabetic state (lowering RBS to 90 mg/dl), the model predicts the PCOS probability would drop to <strong>{prob_healthy_rbs*100:.1f}%</strong>.<br><br>
                    Therefore, the Diabetic Comorbidity is directly amplifying the current PCOS risk by <strong>+{risk_amplification:.1f}%</strong>.
                </div>
                """, unsafe_allow_html=True)
            else:
                st.success("Patient's Blood Sugar is normal. No diabetic risk amplification detected towards PCOS.")
                
            # 2. PCOS -> Diabetes Link
            if prediction == 1:
                # Calculate Future Diabetes Risk based on Age and BMI for PCOS patients
                base_diab_risk = 35.0  # Base 35% chance for PCOS patients
                bmi_penalty = max(0, (user_inputs['BMI'] - 24.9)) * 2.5 # +2.5% for every BMI point over normal
                age_penalty = max(0, (user_inputs['_Age_yrs_'] - 25.0)) * 1.5 # +1.5% for every year over 25
                total_diab_risk = min(99.9, base_diab_risk + bmi_penalty + age_penalty)
                
                if rbs_val >= 140:
                    st.markdown(f"""
                    <br><div class="alert-severe">
                        <strong>Gynecological ➡️ Metabolic Pathway:</strong><br><br>
                        The patient already exhibits Diabetic comorbidities. Her active PCOS is worsening her insulin resistance, creating a dangerous feedback loop.
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <br><div class="alert-warning">
                        <strong>Gynecological ➡️ Metabolic Pathway:</strong><br><br>
                        Because the AI has diagnosed PCOS, the patient's baseline risk of developing Type 2 Diabetes is drastically elevated.<br><br>
                        Based on her PCOS status, Age ({user_inputs['_Age_yrs_']}), and BMI ({user_inputs['BMI']}), her projected future probability of developing clinical Diabetes is <strong>{total_diab_risk:.1f}%</strong>.<br><br>
                        <i>(Clinical Note: Women with PCOS have a 4x (400%) higher relative risk of T2D compared to healthy demographics.)</i>
                    </div>
                    """, unsafe_allow_html=True)
            
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("Why does high blood sugar contribute to PCOS? (Clinical background)"):
                st.markdown("""
                **The 3-Step Biological Cycle (Hyperinsulinemia):**
                1. **Insulin Resistance:** Due to high blood sugar and lifestyle factors, your body's cells stop responding properly to insulin. Your pancreas panics and pumps out massive amounts of extra insulin to compensate.
                2. **The Gynecological Trigger:** Your ovaries are highly sensitive to insulin. This massive flood of insulin in your blood artificially over-stimulates the ovaries, causing them to produce excess male hormones (Androgens/Testosterone).
                3. **PCOS Development:** This spike in testosterone shuts down normal ovulation (causing irregular periods, or cysts) and triggers physical symptoms like severe acne and facial hair growth.
                
                **The Cure:** *By lowering your blood sugar (treating the Diabetes), we stop the pancreas from overproducing insulin. This stops the ovaries from making testosterone, effectively breaking the root cause of the PCOS.*
                """)
                
            st.markdown("<br>", unsafe_allow_html=True)
            with st.expander("Why does PCOS contribute to diabetes risk? (Clinical background)"):
                st.markdown("""
                **The Metabolic Burnout Loop:**
                1. **Not Just a Hormone Problem:** While PCOS is famous for affecting the ovaries, it is actually a severe full-body *Metabolic Syndrome*. 
                2. **The Weight Gain Trap:** PCOS physically alters your metabolism, forcing the body to store highly inflammatory fat around the waist and organs, making it incredibly difficult to lose weight.
                3. **Pancreatic Burnout:** This inflammatory belly fat aggressively attacks your body's cells, making them "numb" to insulin (Severe Insulin Resistance). Your pancreas is forced to work 400% harder than a healthy person's just to process a single meal. 
                4. **The Onset of Diabetes:** Eventually, the overworked pancreas burns out entirely, causing your blood sugar to permanently skyrocket, resulting in irreversible Type 2 Diabetes.
                
                **The Clinical Reality:** *This is why over 50% of women diagnosed with PCOS will develop pre-diabetes or full-blown Type 2 Diabetes before they even reach the age of 40.*
                """)
            st.markdown('</div>', unsafe_allow_html=True)

        if run_pcos:
            # DiCE Counterfactuals
            st.markdown('<div class="clinical-card">', unsafe_allow_html=True)
            st.markdown("### Targeted Clinical Interventions (Counterfactual Modeling)")
            if prediction == 1:
                with st.spinner("Calculating optimal clinical pathways..."):
                    try:
                        d = dice_ml.Data(dataframe=train_data, continuous_features=list(X_train.columns), outcome_name='PCOS_Y_N_')
                        m = dice_ml.Model(model=model, backend="sklearn")
                        exp = dice_ml.Dice(d, m, method="random")
                        
                        dice_exp = exp.generate_counterfactuals(input_df, total_CFs=1, desired_class=0, features_to_vary=important_features)
                        cf_df = dice_exp.cf_examples_list[0].final_cfs_df
                        
                        if cf_df is not None:
                            st.markdown('<div class="alert-success"><strong>Optimal Reversal Path Found:</strong> To reverse the PCOS diagnosis (Probability < 50%), the patient must achieve the following clinical targets:</div>', unsafe_allow_html=True)
                            st.markdown("<ul>", unsafe_allow_html=True)
                            for feature in important_features:
                                orig_val = float(input_df.iloc[0][feature])
                                new_val = float(cf_df.iloc[0][feature])
                                
                                # Only report meaningful changes (ignore tiny math noise)
                                if abs(orig_val - new_val) > 0.05:
                                    
                                    # Human readable translation for Symptoms/Binary flags
                                    if 'Y_N' in feature or feature == 'Cycle_R_I_':
                                        
                                        if feature == 'Cycle_R_I_':
                                            if orig_val > 3.0 and new_val < 3.0: # 4.0 is Irregular, 2.0 is Regular
                                                msg = "Restore regular menstrual cycle via hormonal regulation."
                                                st.markdown(f"<li>{msg}</li>", unsafe_allow_html=True)
                                        
                                        # Only suggest fixing a symptom if they actually have it (1.0 -> <0.5)
                                        elif orig_val > 0.5 and new_val < 0.8: 
                                            if 'Weight' in feature: msg = "Halt unexpected weight gain through diet and exercise."
                                            elif 'hair_growth' in feature: msg = "Treat excessive hair growth (Hirsutism) via endocrinology."
                                            elif 'Skin' in feature: msg = "Treat skin darkening (Acanthosis Nigricans) by strictly controlling insulin levels."
                                            elif 'Pimples' in feature: msg = "Clear severe acne breakouts through dermatological or hormonal treatment."
                                            elif 'Fast_food' in feature: msg = "Strictly eliminate fast food and adopt a clean, anti-inflammatory diet."
                                            elif 'Hair_loss' in feature: msg = "Undergo treatment to halt hair loss (Alopecia)."
                                            else: msg = f"Resolve {feature.replace('_', ' ').strip()}."
                                            
                                            st.markdown(f"<li>{msg}</li>", unsafe_allow_html=True)
                                    else:
                                        # Continuous clinical variables (Blood sugar, BMI, Hormones, Waist, etc.)
                                        name = feature.replace('_', ' ').replace('mIU mL', '').replace('mg dl', '').replace('ng mL', '').replace('inch', '(inch)').replace('Kg', '(Kg)').strip()
                                        
                                        if new_val < orig_val:
                                            action = "Lower"
                                        else:
                                            action = "Increase"
                                            
                                        st.markdown(f"<li>{action} <strong>{name}</strong> from <code>{orig_val:.1f}</code> to <code>{new_val:.1f}</code></li>", unsafe_allow_html=True)
                            st.markdown("</ul>", unsafe_allow_html=True)
                        else:
                            st.warning("No simple counterfactual found. Significant lifestyle changes required.")
                    except Exception as e:
                        st.error(f"DiCE calculation failed: {e}")
            else:
                st.success("Patient is currently below the PCOS diagnostic threshold. Maintain current wellness plan.")
            st.markdown('</div>', unsafe_allow_html=True)

# 7. Footer
st.markdown("""
<div class="journal-footer">
    Dual-Modality Predictive &amp; Prescriptive Framework for PCOS &amp; Diabetes Risk Assessment<br>
    Model: Grey Wolf-Optimized XGBoost &middot; Explainability: SHAP &amp; DiCE Counterfactuals<br>
    For research and clinical decision-support reference only &middot; Not a substitute for professional diagnosis
</div>
""", unsafe_allow_html=True)