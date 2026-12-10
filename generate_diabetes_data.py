import pandas as pd
import numpy as np

# Set random seed for reproducibility
np.random.seed(42)

# Generate 100,000 synthetic records mimicking the iammustafaz dataset
n_samples = 100000

# Features: gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level, diabetes

# 1. Age (0 to 80)
age = np.random.uniform(20, 80, n_samples)

# 2. Gender (0 = Female, 1 = Male)
gender = np.random.choice([0, 1], size=n_samples, p=[0.58, 0.42])

# 3. BMI (Normal around 25, diabetic around 32)
bmi = np.random.normal(27, 6, n_samples)
bmi = np.clip(bmi, 15, 60)

# 4. Hypertension (1 = Yes, 0 = No)
hypertension = np.where((age > 50) & (bmi > 30), np.random.choice([0, 1], size=n_samples, p=[0.6, 0.4]), np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1]))

# 5. Heart Disease
heart_disease = np.where((age > 60) & (hypertension == 1), np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2]), np.random.choice([0, 1], size=n_samples, p=[0.95, 0.05]))

# 6. Smoking History (0 = No, 1 = Yes)
smoking = np.random.choice([0, 1], size=n_samples, p=[0.7, 0.3])

# Create underlying probability of diabetes
diabetes_prob = (
    (age / 80) * 0.2 +
    (bmi - 20) / 40 * 0.4 +
    (hypertension * 0.1) +
    (heart_disease * 0.1)
)

diabetes = np.where(np.random.rand(n_samples) < diabetes_prob, 1, 0)

# Now generate HbA1c and Blood Glucose based on the true label
# Normal HbA1c: 4.0 - 5.6
# Prediabetes: 5.7 - 6.4
# Diabetes: >= 6.5
HbA1c = np.where(diabetes == 1, np.random.normal(7.5, 1.2, n_samples), np.random.normal(5.0, 0.4, n_samples))
HbA1c = np.clip(HbA1c, 3.5, 15.0)

# Fasting Blood Glucose (mg/dl) OR Random
# We will use Fasting Plasma Glucose (FPG) ranges: Normal < 100, Pre 100-125, Dia >= 126
# Or Random (RBS): Dia >= 200. The dataset uses blood_glucose_level (which is RBS).
glucose = np.where(diabetes == 1, np.random.normal(210, 40, n_samples), np.random.normal(110, 20, n_samples))
glucose = np.clip(glucose, 70, 350)

# Overwrite some labels to introduce noise
noise = np.random.rand(n_samples) < 0.05
diabetes[noise] = 1 - diabetes[noise]

# Create DataFrame
df = pd.DataFrame({
    'gender': gender,
    'age': age,
    'hypertension': hypertension,
    'heart_disease': heart_disease,
    'smoking_history': smoking,
    'bmi': bmi,
    'HbA1c_level': HbA1c,
    'blood_glucose_level': glucose,
    'diabetes': diabetes
})

df.to_csv('data/diabetes_prediction_dataset.csv', index=False)
print("Synthetic generalized dataset generated and saved to 'data/diabetes_prediction_dataset.csv'!")
