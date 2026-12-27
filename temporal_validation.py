import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.metrics import roc_auc_score, roc_curve

os.makedirs('figures', exist_ok=True)

# Load pipeline
bundle    = joblib.load('rf_pipeline.pkl')
scaler    = bundle['scaler']
model     = bundle['model']
features  = bundle['features']

df = pd.read_csv('frmgham2.csv')

# Period 2 — same patients, 6 years later
period2 = df[
    (df['PERIOD'] == 2) &
    (df['PREVCHD'] == 0) &
    (df['PREVSTRK'] == 0)
].copy()

for col in ['TOTCHOL', 'BMI', 'BPMEDS', 'HEARTRTE']:
    period2[col] = period2.groupby('SEX')[col].transform(lambda x: x.fillna(x.median()))
period2['GLUCOSE'] = period2.groupby('DIABETES')['GLUCOSE'].transform(lambda x: x.fillna(x.median()))
period2 = period2.dropna(subset=features + ['CVD'])

X_p2    = scaler.transform(period2[features])
y_p2    = period2['CVD']
p2_prob = model.predict_proba(X_p2)[:, 1]
p2_auc  = roc_auc_score(y_p2, p2_prob)

print(f"\n── Temporal Validation Results ──")
print(f"Period 1 AUC (internal test set): 0.736")
print(f"Period 2 AUC (same patients, 6yr later): {p2_auc:.3f}")
print(f"Drop: {0.736 - p2_auc:.3f}")
print(f"Period 2 CVD rate: {y_p2.mean()*100:.1f}%")
print(f"Period 2 patients: {len(y_p2)}")

if 0.736 - p2_auc < 0.05:
    print("Interpretation: Minimal drift — model remains stable as patients age 6 years")
elif 0.736 - p2_auc < 0.10:
    print("Interpretation: Moderate drift — some population shift as patients age")
else:
    print("Interpretation: Significant drift — model requires recalibration for older patients")

# ROC comparison
fpr1, tpr1, _ = roc_curve(y_p2, p2_prob)

plt.figure(figsize=(7, 6))
plt.plot([0,1], [0,1], 'k--')
plt.plot(fpr1, tpr1, color='coral', label=f'Period 2 (AUC={p2_auc:.3f})')
plt.axhline(y=0.736, color='steelblue', linestyle='--', alpha=0.5, label='Period 1 AUC = 0.736')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Temporal Validation - Period 1 vs Period 2')
plt.legend()
plt.tight_layout()
plt.savefig('figures/temporal_validation_roc.png', dpi=150, bbox_inches='tight')
plt.show()

print("\nTemporal validation complete.")
