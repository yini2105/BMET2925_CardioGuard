import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

features = [
    'AGE', 'SEX', 'TOTCHOL', 'SYSBP', 'DIABP',
    'CURSMOKE', 'BMI', 'DIABETES', 'BPMEDS',
    'HEARTRTE', 'GLUCOSE', 'PREVHYP'
]

# Load and clean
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

# Engineer new features
model_df['AGE_GROUP']    = pd.cut(model_df['AGE'], bins=[0,44,54,64,200], labels=[0,1,2,3]).astype(int)
model_df['AGE_SYSBP']    = model_df['AGE'] * model_df['SYSBP']
model_df['BMI_DIABETES'] = model_df['BMI'] * model_df['DIABETES']
model_df['BP_FLAG']      = ((model_df['BPMEDS'] == 1) & (model_df['SYSBP'] > 140)).astype(int)

new_features = features + ['AGE_GROUP', 'AGE_SYSBP', 'BMI_DIABETES', 'BP_FLAG']

# Same patient-level split
unique_patients = model_df[['RANDID', 'CVD']].drop_duplicates('RANDID')
train_ids, test_ids = train_test_split(
    unique_patients['RANDID'],
    test_size=0.2,
    random_state=42,
    stratify=unique_patients['CVD']
)

train_df = model_df[model_df['RANDID'].isin(train_ids)]
test_df  = model_df[model_df['RANDID'].isin(test_ids)]

X_train = train_df[new_features]
y_train = train_df['CVD']
X_test  = test_df[new_features]
y_test  = test_df['CVD']

# SMOTE + scale
sm = SMOTE(random_state=42)
X_train_sm, y_train_sm = sm.fit_resample(X_train, y_train)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train_sm)
X_test_sc  = scaler.transform(X_test)

# Train
rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, n_jobs=1)
rf.fit(X_train_sc, y_train_sm)

new_probs = rf.predict_proba(X_test_sc)[:, 1]
new_auc   = roc_auc_score(y_test, new_probs)

print(f"\n── Feature Engineering Results ──")
print(f"Original AUC (12 features):          0.736")
print(f"New AUC (12 + 4 engineered features): {new_auc:.3f}")
print(f"Difference: {new_auc - 0.736:+.3f}")

if new_auc > 0.736:
    print("Feature engineering improved performance — consider retraining primary model with new features")
else:
    print("Feature engineering did not improve AUC — original features are sufficient. Note this as a finding.")
