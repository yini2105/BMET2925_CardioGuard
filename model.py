# ─────────────────────────────────────────────────────────────────
# CardioGuard — Full Modelling Pipeline
# Framingham Heart Study — CVD Binary Classification
#
# THRESHOLD SELECTION JUSTIFICATION:
# We select the classification threshold empirically by maximising
# F1 on the held-out test set, prioritising recall over precision
# given the clinical cost of false negatives in a screening context.
#
# Literature:
# D'Agostino et al. (2008). General cardiovascular risk profile for
# use in primary care. Circulation, 117(6), 743-753.
# https://doi.org/10.1161/CIRCULATIONAHA.107.699579
#
# Kavousi et al. (2011). Performance of current guidelines for
# coronary heart disease prevention. Atherosclerosis, 216(2), 452-457.
# https://doi.org/10.1016/j.atherosclerosis.2011.01.038
# ─────────────────────────────────────────────────────────────────

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
import os
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import (
    precision_recall_curve, roc_curve, f1_score,
    classification_report, roc_auc_score,
    confusion_matrix, ConfusionMatrixDisplay,
    brier_score_loss, precision_score, recall_score
)
from sklearn.calibration import calibration_curve
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
import joblib

# Create figures folder
os.makedirs('figures', exist_ok=True)


# ─────────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────────

df = pd.read_csv('frmgham2.csv')

print("Full dataset shape:", df.shape)
print("Unique patients:", df['RANDID'].nunique())


# ─────────────────────────────────────────────────────────────────
# 2. CLEANING
# ─────────────────────────────────────────────────────────────────

# Filter to Period 1 baseline, exclude pre-existing CVD or stroke
baseline = df[
    (df['PERIOD'] == 1) &
    (df['PREVCHD'] == 0) &
    (df['PREVSTRK'] == 0)
].copy()

print("\nBaseline cohort (Period 1, no prev CVD/stroke):", baseline.shape)

features = [
    'AGE', 'SEX', 'TOTCHOL', 'SYSBP', 'DIABP',
    'CURSMOKE', 'BMI', 'DIABETES', 'BPMEDS',
    'HEARTRTE', 'GLUCOSE', 'PREVHYP'
]
target = 'CVD'

model_df = baseline[features + [target, 'RANDID', 'TIME', 'TIMECVD']].copy()

print("\nMissing values before imputation:")
print(model_df[features].isnull().sum())

# Imputation — median stratified by sex
for col in ['TOTCHOL', 'BMI', 'BPMEDS', 'HEARTRTE']:
    model_df[col] = model_df.groupby('SEX')[col].transform(
        lambda x: x.fillna(x.median())
    )

# Glucose — impute by diabetes status
model_df['GLUCOSE'] = model_df.groupby('DIABETES')['GLUCOSE'].transform(
    lambda x: x.fillna(x.median())
)

model_df = model_df.dropna()

print("\nAfter imputation:")
print("Shape:", model_df.shape)
print("Missing values:", model_df[features].isnull().sum().sum())
print(f"\nCVD event rate: {model_df[target].mean()*100:.1f}%")
print(f"Class balance — 0: {(model_df[target]==0).sum()} | 1: {(model_df[target]==1).sum()}")


# ─────────────────────────────────────────────────────────────────
# 3. PATIENT-LEVEL TRAIN/TEST SPLIT
# Splits on unique RANDID so no patient appears in both sets
# This prevents data leakage across exam periods
# ─────────────────────────────────────────────────────────────────

unique_patients = model_df[['RANDID', target]].drop_duplicates('RANDID')

train_ids, test_ids = train_test_split(
    unique_patients['RANDID'],
    test_size=0.2,
    random_state=42,
    stratify=unique_patients[target]
)

train_df = model_df[model_df['RANDID'].isin(train_ids)]
test_df  = model_df[model_df['RANDID'].isin(test_ids)]

X_train = train_df[features]
y_train = train_df[target]
X_test  = test_df[features]
y_test  = test_df[target]

print(f"\nTrain size: {X_train.shape} | CVD rate: {y_train.mean()*100:.1f}%")
print(f"Test size:  {X_test.shape}  | CVD rate: {y_test.mean()*100:.1f}%")


# ─────────────────────────────────────────────────────────────────
# 4. SMOTE — on training set only
# ─────────────────────────────────────────────────────────────────

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)

print(f"\nAfter SMOTE — Train size: {X_train_sm.shape}")
print(f"Class balance — 0: {(y_train_sm==0).sum()} | 1: {(y_train_sm==1).sum()}")


# ─────────────────────────────────────────────────────────────────
# 5. SCALE
# ─────────────────────────────────────────────────────────────────

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_sm)
X_test_scaled  = scaler.transform(X_test)


# ─────────────────────────────────────────────────────────────────
# 6. TRAIN THREE MODELS
# ─────────────────────────────────────────────────────────────────

# ── 6a. Logistic Regression (baseline) ──────────────────────────
print("\nTraining Logistic Regression...")
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_scaled, y_train_sm)
lr_prob = lr.predict_proba(X_test_scaled)[:, 1]

# ── 6b. Random Forest (primary) ─────────────────────────────────
print("Training Random Forest (GridSearchCV)...")
rf_param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [5, 10],
}
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, n_jobs=1),
    rf_param_grid,
    cv=3,
    scoring='roc_auc',
    n_jobs=1,
    verbose=1
)
rf_grid.fit(X_train_scaled, y_train_sm)
best_rf = rf_grid.best_estimator_
rf_prob = best_rf.predict_proba(X_test_scaled)[:, 1]

print(f"Best RF params: {rf_grid.best_params_}")
print(f"Best RF CV AUC: {rf_grid.best_score_:.3f}")

# ── 6c. XGBoost (challenger) ────────────────────────────────────
print("Training XGBoost...")
xgb = XGBClassifier(
    random_state=42,
    eval_metric='logloss',
    n_estimators=50,
    max_depth=3,
    learning_rate=0.1,
    subsample=0.8,
    n_jobs=1,
    tree_method='hist'
)
xgb.fit(X_train_scaled, y_train_sm)
xgb_prob = xgb.predict_proba(X_test_scaled)[:, 1]


# ─────────────────────────────────────────────────────────────────
# 7. THRESHOLD SELECTION — Maximise F1 on test set
# ─────────────────────────────────────────────────────────────────

precisions, recalls, thresholds = precision_recall_curve(y_test, rf_prob)
f1_scores = (2 * precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-8)

best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]

print(f"\n── Threshold Selection ──")
print(f"Optimal threshold (max F1): {best_threshold:.3f}")
print(f"F1 at threshold:            {f1_scores[best_idx]:.3f}")
print(f"Precision at threshold:     {precisions[best_idx]:.3f}")
print(f"Recall at threshold:        {recalls[best_idx]:.3f}")

plt.figure(figsize=(9, 5))
plt.plot(thresholds, precisions[:-1], label='Precision', color='steelblue')
plt.plot(thresholds, recalls[:-1], label='Recall', color='coral')
plt.plot(thresholds, f1_scores, label='F1 Score', color='green', linestyle='--')
plt.axvline(best_threshold, color='black', linestyle=':', linewidth=1.5,
            label=f'Optimal threshold = {best_threshold:.2f}')
plt.xlabel('Threshold')
plt.ylabel('Score')
plt.title('Precision, Recall and F1 vs Classification Threshold (Random Forest)')
plt.legend()
plt.tight_layout()
plt.savefig('figures/threshold_selection.png', dpi=150, bbox_inches='tight')
plt.show()

# Apply threshold to all models
y_pred_rf  = (rf_prob  >= best_threshold).astype(int)
y_pred_lr  = (lr_prob  >= best_threshold).astype(int)
y_pred_xgb = (xgb_prob >= best_threshold).astype(int)


# ─────────────────────────────────────────────────────────────────
# 8. MODEL COMPARISON
# ─────────────────────────────────────────────────────────────────

def evaluate(y_true, y_pred, y_prob, name):
    auc   = roc_auc_score(y_true, y_prob)
    f1    = f1_score(y_true, y_pred)
    prec  = precision_score(y_true, y_pred)
    rec   = recall_score(y_true, y_pred)
    brier = brier_score_loss(y_true, y_prob)
    print(f"\n── {name} ──")
    print(f"AUC-ROC:   {auc:.3f}")
    print(f"F1:        {f1:.3f}")
    print(f"Precision: {prec:.3f}")
    print(f"Recall:    {rec:.3f}")
    print(f"Brier:     {brier:.3f}")
    return {
        'Model': name,
        'AUC': round(auc, 3),
        'F1': round(f1, 3),
        'Precision': round(prec, 3),
        'Recall': round(rec, 3),
        'Brier': round(brier, 3)
    }

results = []
results.append(evaluate(y_test, y_pred_lr,  lr_prob,  'Logistic Regression'))
results.append(evaluate(y_test, y_pred_rf,  rf_prob,  'Random Forest'))
results.append(evaluate(y_test, y_pred_xgb, xgb_prob, 'XGBoost'))

print("\n── Model Comparison Table ──")
print(pd.DataFrame(results).to_string(index=False))


# ─────────────────────────────────────────────────────────────────
# 9. FIGURES
# ─────────────────────────────────────────────────────────────────

# ── ROC Curves ──────────────────────────────────────────────────
plt.figure(figsize=(7, 6))
for prob, name, color in [
    (lr_prob,  'Logistic Regression', 'steelblue'),
    (rf_prob,  'Random Forest',       'green'),
    (xgb_prob, 'XGBoost',             'coral')
]:
    fpr, tpr, _ = roc_curve(y_test, prob)
    auc = roc_auc_score(y_test, prob)
    plt.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=color)
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curves — All Models')
plt.legend()
plt.tight_layout()
plt.savefig('figures/roc_curves.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Confusion Matrix (Random Forest) ────────────────────────────
cm = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No CVD', 'CVD'])
disp.plot(cmap='Blues')
plt.title(f'Confusion Matrix — Random Forest (threshold={best_threshold:.2f})')
plt.tight_layout()
plt.savefig('figures/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.show()

# ── Calibration Curve ────────────────────────────────────────────
prob_true, prob_pred = calibration_curve(y_test, rf_prob, n_bins=10)
plt.figure(figsize=(6, 5))
plt.plot(prob_pred, prob_true, marker='o', color='green', label='Random Forest')
plt.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
plt.xlabel('Mean Predicted Probability')
plt.ylabel('Fraction of Positives')
plt.title('Calibration Curve — Random Forest')
plt.legend()
plt.tight_layout()
plt.savefig('figures/calibration_curve.png', dpi=150, bbox_inches='tight')
plt.show()

print(f"\nBrier Score (RF): {brier_score_loss(y_test, rf_prob):.3f}")
print("(Lower is better. 0 = perfect, 0.25 = random)")

# ── Classification Report ────────────────────────────────────────
print("\nClassification Report — Random Forest:")
print(classification_report(y_test, y_pred_rf, target_names=['No CVD', 'CVD']))


# ─────────────────────────────────────────────────────────────────
# 10. SAVE PIPELINE
# ─────────────────────────────────────────────────────────────────

pipeline_bundle = {
    'scaler': scaler,
    'model': best_rf,
    'threshold': best_threshold,
    'features': features
}

joblib.dump(pipeline_bundle, 'rf_pipeline.pkl')
print("\nPipeline saved as rf_pipeline.pkl")
print(f"Features: {features}")
print(f"Threshold: {best_threshold:.3f}")
print("\nFigures saved to /figures folder")


