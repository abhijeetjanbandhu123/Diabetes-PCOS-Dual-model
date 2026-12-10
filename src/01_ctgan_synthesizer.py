import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

print("=== Dual-Modality Framework ===")
print("Phase 2: CTGAN Deep Learning Synthesizer (PCOS)")
print("---------------------------------------")

# 1. Define Paths
BASE_DIR = r"C:\Users\Asus\OneDrive\Desktop\IEEE_PCOS_Diabetes_Framework"
DATA_PATH = os.path.join(BASE_DIR, "data", "PCOS_data.csv")
OUT_TRAIN = os.path.join(BASE_DIR, "data", "pcos_train_augmented.csv")
OUT_TEST = os.path.join(BASE_DIR, "data", "pcos_test_untouched.csv")

# 2. Load and Clean Data
print("Loading clinical data...")
df = pd.read_csv(DATA_PATH)

# Drop irrelevant metadata columns
cols_to_drop = ['Sl. No', 'Patient File No.', 'Unnamed: 44']
df = df.drop(columns=[c for c in cols_to_drop if c in df.columns])

# Fix problematic columns (some numeric columns contain string artifacts like 'a')
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = pd.to_numeric(df[col], errors='coerce')

# Fill missing values with median to ensure strict mathematical integrity
df = df.fillna(df.median(numeric_only=True))

# Separate features (X) and target (y)
target_col = 'PCOS (Y/N)'
X = df.drop(columns=[target_col])
y = df[target_col]

# 3. Stratified Train/Test Split
# WE MUST SPLIT FIRST TO AVOID DATA LEAKAGE (IEEE Standard)
print("Performing Stratified 80/20 Split to isolate test data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

train_df = X_train.copy()
train_df[target_col] = y_train

test_df = X_test.copy()
test_df[target_col] = y_test

# Save the untouched test set immediately
test_df.to_csv(OUT_TEST, index=False)
print(f"Untouched Test Set saved ({len(test_df)} patients).")

# 4. CTGAN Synthesis on Training Data
positive_class_count = len(train_df[train_df[target_col] == 1])
negative_class_count = len(train_df[train_df[target_col] == 0])

print(f"Original Training Distribution -> PCOS: {positive_class_count}, Healthy: {negative_class_count}")

# Check if SDV/CTGAN is installed
try:
    from sdv.single_table import CTGANSynthesizer
    from sdv.metadata import SingleTableMetadata
    
    print("\n[CTGAN] Initializing Deep Learning Synthesizer...")
    
    # We only want to generate synthetic patients for the minority class (PCOS positive usually)
    if positive_class_count < negative_class_count:
        minority_class = 1
        majority_count = negative_class_count
    else:
        minority_class = 0
        majority_count = positive_class_count
        
    num_to_generate = majority_count - len(train_df[train_df[target_col] == minority_class])
    
    if num_to_generate > 0:
        print(f"[CTGAN] Class imbalance detected. Generating {num_to_generate} hyper-realistic synthetic patients...")
        
        minority_data = train_df[train_df[target_col] == minority_class]
        
        # Build SDV metadata
        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(minority_data)
        
        # Initialize and Train CTGAN
        synthesizer = CTGANSynthesizer(metadata, epochs=150, verbose=True)
        print("[CTGAN] Training Neural Network on minority class data. This may take a few minutes...")
        synthesizer.fit(minority_data)
        
        # Generate synthetic data
        print("[CTGAN] Generating synthetic samples...")
        synthetic_data = synthesizer.sample(num_rows=num_to_generate)
        
        # Combine and shuffle
        augmented_train_df = pd.concat([train_df, synthetic_data]).sample(frac=1, random_state=42).reset_index(drop=True)
        augmented_train_df.to_csv(OUT_TRAIN, index=False)
        print(f"Success! Augmented Training Set saved ({len(augmented_train_df)} patients). Classes perfectly balanced.")
    else:
        print("Data is already balanced. No synthesis required.")
        train_df.to_csv(OUT_TRAIN, index=False)
        
except ImportError:
    print("\n[WARNING] 'sdv' (CTGAN) library is not installed on this machine.")
    print("Falling back to basic Oversampling temporarily.")
    print("To run the full Deep Learning CTGAN, please run: pip install sdv")
    
    # Fallback temporary balancing so script doesn't completely crash
    from sklearn.utils import resample
    minority_data = train_df[train_df[target_col] == 1]
    majority_data = train_df[train_df[target_col] == 0]
    
    if len(minority_data) < len(majority_data):
        minority_upsampled = resample(minority_data, replace=True, n_samples=len(majority_data), random_state=42)
        augmented_train_df = pd.concat([majority_data, minority_upsampled]).sample(frac=1, random_state=42)
    else:
        augmented_train_df = train_df
        
    augmented_train_df.to_csv(OUT_TRAIN, index=False)
    print(f"Fallback Augmented Training Set saved ({len(augmented_train_df)} patients).")

print("---------------------------------------")
print("Phase 2 Execution Complete. Ready for GWO Optimization.")
