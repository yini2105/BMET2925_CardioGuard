# ─────────────────────────────────────────────────────────────────
# CardioGuard — Cleveland Heart Disease Validation
# Applies Framingham-trained RF model to Cleveland dataset
# to assess cross-population generalisation
#
# Dataset: UCI Cleveland Heart Disease
# Source: https://archive.ics.uci.edu/dataset/45/heart+disease
# Features used: age, sex, resting BP, cholesterol, 
#                fasting blood sugar, max heart rate
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.metrics import (
    roc_auc_score, f1_score, precision_score,
    recall_score, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, classification_report
)

os.makedirs('figures', exist_ok=True)

# ─────────────────────────────────────────────────────────────────
# 1. LOAD FRAMINGHAM PIPELINE
# ─────────────────────────────────────────────────────────────────

bundle = joblib.load('rf_pipeline.pkl')
scaler    = bundle['scaler']
model     = bundle['model']
threshold = bundle['threshold']
features  = bundle['features']

print("Loaded Framingham pipeline")
print(f"Features: {features}")
print(f"Threshold: {threshold:.3f}")


# ─────────────────────────────────────────────────────────────────
# 2. LOAD AND PREPARE CLEVELAND DATA
# ─────────────────────────────────────────────────────────────────

# Cleveland has no header row — assign column names manually
col_names = [
    'age', 'sex', 'cp', 'trestbps', 'chol',
    'fbs', 'restecg', 'thalach', 'exang',
    'oldpeak', 'slope', 'ca', 'thal', 'target'
]

cleveland = pd.read_csv('cleveland.csv', names=col_names, na_values='?')

print(f"\nCleveland dataset shape: {cleveland.shape}")
print(f"Missing values:\n{cleveland.isnull().sum()}")

# Drop rows with missing values (only 6 rows affected)
cleveland = cleveland.dropna()
print(f"After dropna: {cleveland.shape}")

# Binarise target — Cleveland target is 0-4, we want 0 vs 1+
cleveland['target'] = (cleveland['target'] > 0).astype(int)
print(f"\nCleveland CVD rate: {cleveland['target'].mean()*100:.1f}%")
print(f"Class balance — 0: {(cleveland['target']==0).sum()} | 1: {(cleveland['target']==1).sum()}")


# ─────────────────────────────────────────────────────────────────
# 3. MAP CLEVELAND FEATURES TO FRAMINGHAM FEATURES
#
# Framingham features:
# AGE, SEX, TOTCHOL, SYSBP, DIABP, CURSMOKE, BMI,
# DIABETES, BPMEDS, HEARTRTE, GLUCOSE, PREVHYP
#
# Cleveland features available:
# age       → AGE (direct)
# sex       → SEX (direct, but Cleveland: 1=Male,0=Female
#                         Framingham: 1=Male, 2=Female — recode)
# trestbps  → SYSBP (resting BP ≈ systolic BP)
# chol      → TOTCHOL (serum cholesterol, same units mg/dL)
# thalach   → HEARTRTE (maximum heart rate ≈ resting heart rate proxy)
# fbs       → DIABETES proxy (fasting blood sugar > 120mg/dL = 1)
#
# NOT available in Cleveland:
# DIABP, CURSMOKE, BMI, BPMEDS, GLUCOSE, PREVHYP
# → impute with training set medians
# ─────────────────────────────────────────────────────────────────

# Load Framingham clean data to get training medians for imputation
framingham = pd.read_csv('frmgham2.csv')
baseline = framingham[
    (framingham['PERIOD'] == 1) &
    (framingham['PREVCHD'] == 0) &
    (framingham['PREVSTRK'] == 0)
].copy()

# Compute medians from Framingham training set for missing features
medians = {
    'DIABP':    baseline['DIABP'].median(),
    'CURSMOKE': baseline['CURSMOKE'].median(),
    'BMI':      baseline['BMI'].median(),
    'BPMEDS':   baseline['BPMEDS'].median(),
    'GLUCOSE':  baseline['GLUCOSE'].median(),
    'PREVHYP':  baseline['PREVHYP'].median(),
}

print(f"\nFramingham medians used for imputation:")
for k, v in medians.items():
    print(f"  {k}: {v}")

# Build the mapped feature dataframe
cleveland_mapped = pd.DataFrame()

cleveland_mapped['AGE']      = cleveland['age']
# Recode sex: Cleveland 1=Male → Framingham 1=Male; Cleveland 0=Female → Framingham 2=Female
cleveland_mapped['SEX']      = cleveland['sex'].map({1: 1, 0: 2})
cleveland_mapped['TOTCHOL']  = cleveland['chol']
cleveland_mapped['SYSBP']    = cleveland['trestbps']
cleveland_mapped['DIABP']    = medians['DIABP']
cleveland_mapped['CURSMOKE'] = medians['CURSMOKE']
cleveland_mapped['BMI']      = medians['BMI']
cleveland_mapped['DIABETES'] = cleveland['fbs']  # fbs>120 = likely diabetic
cleveland_mapped['BPMEDS']   = medians['BPMEDS']
cleveland_mapped['HEARTRTE'] = cleveland['thalach']
cleveland_mapped['GLUCOSE']  = medians['GLUCOSE']
cleveland_mapped['PREVHYP']  = medians['PREVHYP']

# Ensure column order matches Framingham training
cleveland_mapped = cleveland_mapped[features]

print(f"\nMapped Cleveland shape: {cleveland_mapped.shape}")
print(f"Missing values: {cleveland_mapped.isnull().sum().sum()}")


# ─────────────────────────────────────────────────────────────────
# 4. APPLY FRAMINGHAM SCALER AND MODEL
# ─────────────────────────────────────────────────────────────────

X_cleveland = scaler.transform(cleveland_mapped)
y_cleveland = cleveland['target'].values

# Get probabilities and apply Framingham threshold
cleveland_prob = model.predict_proba(X_cleveland)[:, 1]
cleveland_pred = (cleveland_prob >= threshold).astype(int)


# ─────────────────────────────────────────────────────────────────
# 5. EVALUATE
# ─────────────────────────────────────────────────────────────────

auc   = roc_auc_score(y_cleveland, cleveland_prob)
f1    = f1_score(y_cleveland, cleveland_pred)
prec  = precision_score(y_cleveland, cleveland_pred)
rec   = recall_score(y_cleveland, cleveland_pred)

print(f"\n── Cleveland Validation Results ──")
print(f"AUC-ROC:   {auc:.3f}")
print(f"F1:        {f1:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall:    {rec:.3f}")

print(f"\nClassification Report:")
print(classification_report(y_cleveland, cleveland_pred, target_names=['No CVD', 'CVD']))

# ─────────────────────────────────────────────────────────────────
# 6. COMPARE FRAMINGHAM VS CLEVELAND AUC
# ─────────────────────────────────────────────────────────────────

framingham_auc = 0.736  # from model.py results

print(f"\n── AUC Comparison ──")
print(f"Framingham test set AUC: {framingham_auc:.3f}")
print(f"Cleveland external AUC:  {auc:.3f}")
print(f"Drop:                    {framingham_auc - auc:.3f}")

if framingham_auc - auc < 0.05:
    print("Interpretation: Minimal performance drop — model generalises well across populations")
elif framingham_auc - auc < 0.10:
    print("Interpretation: Moderate drop — expected given population and feature differences")
else:
    print("Interpretation: Significant drop — model overfits to Framingham population characteristics")

# ─────────────────────────────────────────────────────────────────
# 7. FIGURES
# ─────────────────────────────────────────────────────────────────

# ── ROC Comparison ───────────────────────────────────────────────
framingham_test = pd.read_csv('frmgham2.csv')
baseline_test = framingham_test[
    (framingham_test['PERIOD'] == 1) &
    (framingham_test['PREVCHD'] == 0) &
    (framingham_test['PREVSTRK'] == 0)
].copy()

# Quick rebuild of test set for ROC plot
from sklearn.model_selection import train_test_split

for col in ['TOTCHOL', 'BMI', 'BPMEDS', 'HEARTRTE']:
    baseline_test[col] = baseline_test.groupby('SEX')[col].transform(
        lambda x: x.fillna(x.median())
    )
baseline_test['GLUCOSE'] = baseline_test.groupby('DIABETES')['GLUCOSE'].transform(
    lambda x: x.fillna(x.median())
)
baseline_test = baseline_test.dropna(subset=features + ['CVD', 'RANDID'])

unique_patients = baseline_test[['RANDID', 'CVD']].drop_duplicates('RANDID')
_, test_ids = train_test_split(
    unique_patients['RANDID'],
    test_size=0.2,
    random_state=42,
    stratify=unique_patients['CVD']
)
test_df = baseline_test[baseline_test['RANDID'].isin(test_ids)]
X_test_fr = scaler.transform(test_df[features])
y_test_fr  = test_df['CVD'].values
fr_prob    = model.predict_proba(X_test_fr)[:, 1]

plt.figure(figsize=(8, 6))
fpr_fr, tpr_fr, _ = roc_curve(y_test_fr, fr_prob)
fpr_cl, tpr_cl, _ = roc_curve(y_cleveland, cleveland_prob)

plt.plot(fpr_fr, tpr_fr, color='steelblue',
         label=f'Framingham test set (AUC={framingham_auc:.3f})')
plt.plot(fpr_cl, tpr_cl, color='coral',
         label=f'Cleveland external (AUC={auc:.3f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve — Framingham vs Cleveland Validation')
plt.legend()
plt.tight_layout()
plt.savefig('figures/validation_roc.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Confusion Matrix — Cleveland ─────────────────────────────────
cm = confusion_matrix(y_cleveland, cleveland_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No CVD', 'CVD'])
disp.plot(cmap='Oranges')
plt.title(f'Confusion Matrix — Cleveland Validation (threshold={threshold:.2f})')
plt.tight_layout()
plt.savefig('figures/validation_confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nValidation figures saved to /figures folder")
print("\nDone.")
