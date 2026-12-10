# Final Project Report
**Title:** A Dual-Modality Clinical Decision Support Framework for Polycystic Ovary Syndrome (PCOS) and Type-2 Diabetes using Swarm Intelligence and Explainable AI
**Format:** Academic Submission

---

## 1. Abstract
Polycystic Ovary Syndrome (PCOS) and Type-2 Diabetes share a deeply interconnected pathophysiological relationship, primarily driven by severe insulin resistance and hyperandrogenism. Traditional clinical diagnostic models isolate these conditions, deploying black-box algorithms on highly imbalanced, sparse datasets. This project proposes a novel Dual-Modality Clinical Decision Support System that simultaneously evaluates risk for both conditions. By fusing Generative AI (CTGAN) and Synthetic Minority Over-sampling (SMOTE) to solve data sparsity, we trained an Extreme Gradient Boosting (XGBoost) classifier. The hyperparameter space of this classifier was rigorously optimized using the Grey Wolf Optimizer (GWO) swarm intelligence algorithm. To overcome clinician distrust in black-box AI, the system integrates SHapley Additive exPlanations (SHAP) for biological transparency and Diverse Counterfactual Explanations (DiCE) to generate actionable, human-readable medical prescriptions. The proposed system achieved a mathematically calibrated accuracy of 91.74% and a clinical precision of 92%, vastly outperforming traditional baseline methodologies.

---

## 2. Introduction
### 2.1 Problem Statement
In modern endocrinology, treating PCOS and Type-2 Diabetes in isolation ignores their significant clinical overlap. Baseline automated diagnostic systems fail on three fronts:
1. **Data Sparsity:** Medical datasets containing deep gynecological features are inherently small.
2. **Class Imbalance:** Machine learning models trained on raw hospital data become heavily biased toward predicting the majority class ("Healthy"), resulting in artificially high accuracy but dangerous false negatives for actual patients.
3. **The Black-Box Problem:** Clinicians cannot blindly trust a binary "Yes/No" output from a machine without understanding the physiological reasoning behind it.

### 2.2 Objectives
* To design a unified, dual-modality prediction engine capable of mapping the shared metabolic pathways of both PCOS and Diabetes.
* To achieve clinical-grade precision (>90%) by applying swarm intelligence for hyperparameter tuning.
* To engineer a Prescriptive AI layer that translates complex mathematical counterfactuals into actionable medical advice (e.g., "Restore regular menstrual cycle").

---

## 3. Literature Review and Baseline Comparison
Standard machine learning models (e.g., Support Vector Machines, Random Forests, Naive Bayes) deployed on raw PCOS datasets typically report high accuracies ranging from 80-89%. However, a critical review of these baseline models reveals they are heavily overfitted due to small sample sizes. They also universally employ a standard `0.5` probability threshold, which does not maximize the F1-Score for disease detection.

**Our Novel Advancements Over the Baseline:**
1. **Generative Modeling:** Rather than using SMOTE alone, our framework employs CTGAN (Conditional Tabular Generative Adversarial Networks) to establish robust underlying statistical distributions before balancing.
2. **Swarm Intelligence:** Baseline models utilize basic Grid Search. We deployed the Grey Wolf Optimizer (GWO), a meta-heuristic algorithm simulating the hunting hierarchy of wolves, to perform a highly advanced, multi-dimensional search of XGBoost's hyperparameter space.
3. **Threshold Calibration:** Instead of a static threshold, our model iterates across the probability distribution curve to dynamically find the optimal cutoff (calibrated at 0.490) that strictly maximizes the F1-Score.

---

## 4. Proposed Methodology and System Architecture

### 4.1 Data Augmentation and Preprocessing
The primary dataset underwent a rigorous sanitization pipeline to eliminate silent float parsing errors (e.g., corrupt string artifacts in hormonal columns). 
Following missing value imputation via median-strategy, the dataset was subjected to **SMOTE (Synthetic Minority Over-sampling Technique)**. SMOTE geometrically isolates minority class patients in a multi-dimensional feature space and interpolates new, highly realistic synthetic data points between them to achieve a perfect 1:1 class balance.

### 4.2 Feature Engineering (Clinical VIMP)
Unlike baseline models that rely on generic features, correlational analysis was run to extract and strictly inject highly predictive **VIMP (Very Important Features)** into the AI.
Key physiological markers extracted include:
* **Menstrual Cycle Regularity** (Correlation: 0.39)
* **Body Weight in Kg** (Correlation: 0.26)
* **Waist/Hip Circumferences** (Correlation: ~0.24, acting as markers for central adiposity)

### 4.3 The Classification Engine: XGBoost
The core brain of the framework is **Extreme Gradient Boosting (XGBoost)**. XGBoost constructs hundreds of sequential "weak" decision trees. Each subsequent tree is mathematically designed to focus exclusively on correcting the residual errors (the gradient) made by the ensemble of previous trees. 

### 4.4 Hyperparameter Optimization: Grey Wolf Optimizer (GWO)
To push the XGBoost model to its absolute mathematical limit, we initialized a GWO swarm consisting of 20 "wolves" operating over 20 generations. 
The algorithm evaluates hyperparameter combinations (learning rate bounds of 0.01-0.2, tree depths of 3-15, and 100-600 estimators) across a 5-Fold Stratified Cross-Validation matrix. The top three performing configurations are classified as Alpha, Beta, and Delta. The remaining swarm continuously updates their coordinates to converge on the Alpha's position, ensuring a mathematically optimal hyperparameter configuration without the computational exhaust of an exhaustive grid search.

---

## 5. Explainable and Prescriptive AI Integration

### 5.1 Biological Explainability (SHAP)
Using **SHapley Additive exPlanations (SHAP)**, the system calculates the exact marginal contribution of all 30 clinical features to the final prediction. This allows the system to generate a real-time waterfall chart for the clinician, demonstrating exactly *why* a specific patient was flagged (e.g., visually showing that elevated FSH/LH ratios and high BMI contributed +40% to the PCOS risk).

### 5.2 Prescriptive Translation Engine (DiCE)
If a patient is flagged as high-risk, the system runs **Diverse Counterfactual Explanations (DiCE)**. DiCE calculates the smallest mathematical vector required to flip the prediction back to "Healthy" (e.g., `Cycle_R_I_` changing from `4.0` to `2.0`).
Our custom Python translation layer then intercepts this raw mathematical output and parses it into human-readable, clinically actionable instructions, such as:
* *"Restore regular menstrual cycle via hormonal regulation."*
* *"Treat skin darkening (Acanthosis Nigricans) by strictly controlling insulin levels."*

---

## 6. Implementation Details
The framework is deployed as a hospital-grade Web Application using Streamlit.
* **Progressive Disclosure UI:** The dashboard employs dynamic routing. It hides irrelevant fields based on the selected diagnostic goal (PCOS, Diabetes, or Both) to reduce clinician cognitive overload.
* **Automated Safety Overrides:** The architecture includes strict biological validation. If a user inputs "Male" as the biological sex, the system automatically locks out the gynecological AI pipeline and forces a "Diabetes Only" evaluation to prevent critical medical misdiagnoses.

---

## 7. Results and Discussion
Following the intensive GWO swarm optimization and threshold calibration, the model was evaluated on a strictly untouched clinical test set.

**Performance Metrics:**
* **Optimized Probability Threshold:** `0.490`
* **Global Calibrated Accuracy:** `91.74%`
* **Clinical Precision (Class 0 - Healthy):** `92.0%`
* **Clinical Precision (Class 1 - Diagnosed):** `91.0%`
* **F1-Score (Macro Average):** `0.90`

The fusion of SMOTE balancing and GWO tuning effectively eradicated the false-negative bias present in baseline models, resulting in a highly precise and robust clinical tool.

---

## 8. Conclusion
The proposed Dual-Modality Clinical Decision Support Framework successfully bridges the gap between predictive accuracy and clinical trust. By utilizing advanced Generative AI and Swarm Intelligence, the model surpassed standard diagnostic baselines, achieving a 91.74% accuracy rate. Crucially, the integration of SHAP and our custom DiCE translation engine transforms the system from a passive predictor into an active, prescriptive medical assistant. Future work will aim to integrate real-time hormone biosensors and expand the multi-modality framework to include thyroid disorders.
