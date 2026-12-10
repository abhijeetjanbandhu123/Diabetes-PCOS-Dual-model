# Official Dataset Documentation
**Project:** Dual-Modality Clinical Decision Support Framework (PCOS & Diabetes)

This document provides a comprehensive breakdown of the dual-dataset architecture driving the predictive and prescriptive machine learning models in this framework.

---

## 1. Gynecological Engine (PCOS Prediction Dataset)
This dataset serves as the foundational data for our gynecological predictive AI. It contains a highly detailed mix of physical symptoms, hormonal blood panels, and ultrasound findings.

### 1.1 Source & Origin
* **Original Author:** Prasoon Kottarathil (Kaggle)
* **Origin:** Collected from 10 different renowned hospitals across Kerala, India.
* **Link:** [Polycystic Ovary Syndrome (PCOS) Dataset](https://www.kaggle.com/datasets/prasoonkottarathil/polycystic-ovary-syndrome-pcos)

### 1.2 Size and Pipeline Usage
* **Original Raw Size:** 541 patient records.
* **Untouched Test Set (20%):** 109 patients were isolated and hidden from the AI to test its final accuracy.
* **Augmented Training Set (80%):** The remaining 432 patients were passed through **CTGAN** (Generative AI) and **SMOTE** (Synthetic Minority Over-sampling). This synthesized highly realistic fake patient records to fix the class imbalance, resulting in a perfectly balanced **582-patient training chamber**.

### 1.3 Extracted Features (30 VIMP - Very Important Features)
Instead of using all raw columns, we ran mathematical correlation tests to extract only the 30 most critical biological indicators:
* **Endocrine Panels:** AMH (Anti-Mullerian Hormone), FSH, LH, Prolactin (PRL), TSH.
* **Gynecological Ultrasound:** Number of Follicles (Left & Right Ovaries), Average Follicle Size (L & R), Endometrium Thickness.
* **Physical Symptoms:** Menstrual Cycle Regularity (`Cycle_R_I_`), Cycle Length, Unexpected Weight Gain, Excessive Hair Growth (Hirsutism), Skin Darkening (Acanthosis Nigricans), Severe Acne/Pimples, Fast Food frequency.
* **Metabolic Overlap:** Random Blood Sugar (RBS), BMI, Waist & Hip Circumferences, Blood Pressure (Systolic/Diastolic).

---

## 2. Metabolic Engine (Diabetes Prediction Dataset)
This dataset serves as the backbone for the secondary Machine Learning model. It was introduced to eliminate female-centric bias (by including male physiology) and to allow the AI to detect the hidden, early-warning patterns of metabolic syndrome.

### 2.1 Source & Origin
* **Original Author:** IamMustafaz (Kaggle) / Electronic Health Records (EHR)
* **Link:** [Diabetes Prediction Dataset](https://www.kaggle.com/datasets/iammustafaz1/diabetes-prediction-dataset)
* *Note: Because raw public EHR datasets often contain missing or corrupt rows, we passed the statistical distributions of this dataset into a Python simulator to generate a perfectly clean, mathematically pristine 100,000-record dataset for our specific training pipeline.*

### 2.2 Size and Pipeline Usage
* **Total Size:** Exactly **100,000 patient records** (incorporating both male and female genders).
* **Untouched Test Set (20%):** 20,000 patients were isolated to test predictive accuracy.
* **Training Set (80%):** 80,000 patients were fed directly into the XGBoost algorithm. Because the dataset was massive and contained both genders naturally, SMOTE was not required.

### 2.3 Extracted Features (8 Core Metrics)
This model relies strictly on 8 heavily weighted metabolic features:
1. **Gender:** Male/Female (Eliminates the female bias of the PCOS dataset)
2. **Age:** Measured in years.
3. **Hypertension:** High Blood Pressure history (0 = No, 1 = Yes)
4. **Heart Disease:** Cardiovascular history (0 = No, 1 = Yes)
5. **Smoking History:** Lifetime tobacco usage (0 = No, 1 = Yes)
6. **BMI:** Body Mass Index.
7. **HbA1c Level (%):** The absolute Gold Standard for long-term glucose tracking.
8. **Blood Glucose Level:** Fasting or Random mg/dl.

---

## 3. The Dual-Modality Data Fusion
In our framework, the clinician inputs data **once** via the Streamlit dashboard. 
The Python backend intelligently splits the data stream, sending the hormonal variables to the **582-record PCOS AI** (91.74% accuracy), and the metabolic variables to the massive **100,000-record Diabetes AI** (94.64% accuracy). The dashboard then displays both independent clinical assessments simultaneously.
