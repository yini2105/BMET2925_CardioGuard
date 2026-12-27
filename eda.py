import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from lifelines import KaplanMeierFitter
import warnings
import os
warnings.filterwarnings('ignore')

os.makedirs('eda_figures', exist_ok=True)

features = [
    'AGE', 'SEX', 'TOTCHOL', 'SYSBP', 'DIABP',
    'CURSMOKE', 'BMI', 'DIABETES', 'BPMEDS',
    'HEARTRTE', 'GLUCOSE', 'PREVHYP'
]

df = pd.read_csv('frmgham2.csv')
baseline = df[
    (df['PERIOD'] == 1) &
    (df['PREVCHD'] == 0) &
    (df['PREVSTRK'] == 0)
].copy()

model_df = baseline[features + ['CVD', 'RANDID', 'TIMECVD']].copy()
for col in ['TOTCHOL', 'BMI', 'BPMEDS', 'HEARTRTE']:
    model_df[col] = model_df.groupby('SEX')[col].transform(lambda x: x.fillna(x.median()))
model_df['GLUCOSE'] = model_df.groupby('DIABETES')['GLUCOSE'].transform(lambda x: x.fillna(x.median()))
model_df = model_df.dropna()

# ── Clinical range validation ────────────────────────────────────
clinical_ranges = {
    'SYSBP':   (83, 295),
    'BMI':     (14, 57),
    'GLUCOSE': (39, 478)
}
print("===== CLINICAL RANGE VALIDATION =====")
for feature, (low, high) in clinical_ranges.items():
    outside = model_df[(model_df[feature] < low) | (model_df[feature] > high)]
    print(f"\n{feature} | Expected: {low}–{high} | Outside range: {len(outside)}")

# ── IQR outlier analysis ─────────────────────────────────────────
print("\n===== IQR OUTLIER ANALYSIS =====")
outlier_summary = []
for col in features:
    Q1, Q3 = model_df[col].quantile(0.25), model_df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = model_df[(model_df[col] < Q1 - 1.5*IQR) | (model_df[col] > Q3 + 1.5*IQR)]
    outlier_summary.append([col, len(outliers), round(len(outliers)/len(model_df)*100, 2)])
print(pd.DataFrame(outlier_summary, columns=['Feature', 'Outlier Count', 'Percent']))

# ── Distribution plots ───────────────────────────────────────────
print("\nGenerating distribution plots...")
for feature in features:
    plt.figure(figsize=(7, 4))
    sns.histplot(data=model_df, x=feature, hue=model_df['CVD'].map({0:'No CVD', 1:'CVD'}), bins=30, kde=True,
                 stat='density', common_norm=False)
    plt.title(f'{feature} Distribution by CVD Outcome')
    plt.tight_layout()
    plt.savefig(f'eda_figures/{feature}_distribution.png', dpi=150)
    plt.close()
print("Distribution plots saved.")

# ── Correlation heatmap ──────────────────────────────────────────
plt.figure(figsize=(10, 8))
corr = model_df[features + ['CVD']].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.2f')
plt.title('Feature Correlation Matrix')
plt.tight_layout()
plt.savefig('eda_figures/correlation_heatmap.png', dpi=150)
plt.close()
print("Correlation heatmap saved.")

# ── CVD event rate by age group and sex ─────────────────────────
model_df['AGE_BAND'] = pd.cut(model_df['AGE'], bins=[30,40,50,60,70],
                               labels=['30-39','40-49','50-59','60-69'])
event_rates = model_df.groupby(['AGE_BAND','SEX'])['CVD'].mean().reset_index()
event_rates['CVD_RATE'] = event_rates['CVD'] * 100
print("\nCVD Event Rate by Age Group and Sex:")
print(event_rates)

event_rates['SEX'] = event_rates['SEX'].map({
    1: 'Male',
    2: 'Female'
})
plt.figure(figsize=(8, 5))
sns.barplot(data=event_rates, x='AGE_BAND', y='CVD_RATE', hue='SEX', palette='pastel')
plt.ylabel('CVD Event Rate (%)')
plt.xlabel('Age Group')
plt.title('CVD Event Rate by Age Group and Sex')
plt.tight_layout()
plt.savefig('eda_figures/cvd_rate_age_sex.png', dpi=150)
plt.close()
print("CVD rate chart saved.")

# ── Kaplan-Meier by age quartile ─────────────────────────────────
model_df['AGE_QUARTILE'] = pd.qcut(model_df['AGE'], 4,
                                    labels=['Q1 Youngest','Q2','Q3','Q4 Oldest'])
kmf = KaplanMeierFitter()
plt.figure(figsize=(8, 6))
for group in ['Q1 Youngest','Q2','Q3','Q4 Oldest']:
    subset = model_df[model_df['AGE_QUARTILE'] == group]
    kmf.fit(durations=subset['TIMECVD'], event_observed=subset['CVD'], label=str(group))
    kmf.plot_survival_function()
plt.title('Kaplan-Meier Survival Curves by Age Quartile')
plt.xlabel('Follow-up Time (days)')
plt.ylabel('CVD-Free Survival Probability')
plt.tight_layout()
plt.savefig('eda_figures/km_age_quartile.png', dpi=150)
plt.close()
print("KM age quartile saved.")

# ── Kaplan-Meier by smoking status ───────────────────────────────
plt.figure(figsize=(8, 6))
for smoke, label in [(0,'Non-Smoker'), (1,'Smoker')]:
    subset = model_df[model_df['CURSMOKE'] == smoke]
    kmf.fit(durations=subset['TIMECVD'], event_observed=subset['CVD'], label=label)
    kmf.plot_survival_function()
plt.title('Kaplan-Meier Survival Curves by Smoking Status')
plt.xlabel('Follow-up Time (days)')
plt.ylabel('CVD-Free Survival Probability')
plt.tight_layout()
plt.savefig('eda_figures/km_smoking.png', dpi=150)
plt.close()
print("KM smoking saved.")

print("\nEDA complete. All figures saved to eda_figures/")
