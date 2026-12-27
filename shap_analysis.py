import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
import joblib
import os
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

os.makedirs('figures', exist_ok=True)

# Load pipeline
bundle = joblib.load('rf_pipeline.pkl')
scaler    = bundle['scaler']
model     = bundle['model']
threshold = bundle['threshold']
features  = bundle['features']

# Rebuild test set
df = pd.read_csv('frmgham2.csv')
baseline = df[
    (df['PERIOD'] == 1) &
    (df['PREVCHD'] == 0) &
    (df['PREVSTRK'] == 0)
].copy()

model_df = baseline[features + ['CVD', 'RANDID']].copy()

for col in ['TOTCHOL', 'BMI', 'BPMEDS', 'HEARTRTE']:
    model_df[col] = model_df.groupby('SEX')[col].transform(lambda x: x.fillna(x.median()))
model_df['GLUCOSE'] = model_df.groupby('DIABETES')['GLUCOSE'].transform(lambda x: x.fillna(x.median()))
model_df = model_df.dropna()

unique_patients = model_df[['RANDID', 'CVD']].drop_duplicates('RANDID')
_, test_ids = train_test_split(
    unique_patients['RANDID'],
    test_size=0.2,
    random_state=42,
    stratify=unique_patients['CVD']
)
test_df = model_df[model_df['RANDID'].isin(test_ids)]
X_test = test_df[features]
X_test_scaled = scaler.transform(X_test)

# SHAP
print("Computing SHAP values...")
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)
cvd_shap = shap_values[:, :, 1]
preds = model.predict_proba(X_test_scaled)[:, 1]

# Beeswarm
shap.summary_plot(cvd_shap, X_test_scaled, feature_names=features, plot_type='dot', show=False)
plt.title('SHAP Beeswarm Plot')
plt.tight_layout()
plt.savefig('figures/shap_beeswarm.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved shap_beeswarm.png")

# Bar summary
shap.summary_plot(cvd_shap, X_test_scaled, feature_names=features, plot_type='bar', show=False)
plt.title('SHAP Bar Summary')
plt.tight_layout()
plt.savefig('figures/shap_bar_summary.png', dpi=150, bbox_inches='tight')
plt.close()
print("Saved shap_bar_summary.png")

# Waterfall charts
base_val = explainer.expected_value[1]
patients = [
    ('low_risk',      np.where(preds < 0.20)[0][0]),
    ('moderate_risk', np.where((preds >= 0.40) & (preds < 0.60))[0][0]),
    ('high_risk',     np.where(preds >= 0.75)[0][0])
]

for name, i in patients:
    exp = shap.Explanation(
        values=cvd_shap[i],
        base_values=base_val,
        data=X_test_scaled[i],
        feature_names=features
    )
    shap.waterfall_plot(exp, show=False)
    plt.title(f'{name} — predicted prob: {preds[i]:.3f}')
    plt.tight_layout()
    plt.savefig(f'figures/shap_waterfall_{name}.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved shap_waterfall_{name}.png")

print("\nSHAP analysis complete.")
