import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# ── App setup ──────────────────────────────────────────────────────────
st.set_page_config(page_title="CardioGuard", layout="wide")

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stButton>button {
        background-color: #1F4E79;
        color: white;
        border-radius: 8px;
        padding: 0.5em 1.5em;
        font-weight: bold;
    }
    .stButton>button:hover { background-color: #2E86C1; }
    .metric-box {
        background-color: white;
        border-radius: 10px;
        padding: 1rem;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
""", unsafe_allow_html=True)

st.title("🫀 CardioGuard")
st.subheader("Cardiovascular Disease Prediction Tool for General Practitioners")
st.caption("Enter patient measurements to receive a CVD classification and personalised explanation of key risk factors.")
st.divider()


# ── Cached loading ─────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    return joblib.load("rf_pipeline.pkl")

@st.cache_data
def load_framingham_data():
    return pd.read_csv("frmgham2.csv")

@st.cache_resource
def load_shap_explainer(_model):
    import shap
    return shap.TreeExplainer(_model)


# ── Load pipeline ──────────────────────────────────────────────────────
pipeline_bundle = load_pipeline()
scaler    = pipeline_bundle["scaler"]
model     = pipeline_bundle["model"]
threshold = pipeline_bundle["threshold"]
features  = list(pipeline_bundle["features"])

framingham_df = load_framingham_data()
median_totchol  = framingham_df["TOTCHOL"].median()
median_diabp    = framingham_df["DIABP"].median()
median_heartrate = framingham_df["HEARTRTE"].median()
median_glucose  = framingham_df["GLUCOSE"].median()
median_bpmeds   = 0
median_prevhyp  = 0


# ── Sidebar inputs ─────────────────────────────────────────────────────
st.sidebar.image("https://img.icons8.com/color/96/heart-with-pulse.png", width=60)
st.sidebar.header("Patient Information")
st.sidebar.caption("Core inputs required. Advanced inputs optional.")

age         = st.sidebar.number_input("Age", 30, 90, 50, step=1)
sex         = st.sidebar.selectbox("Sex", ["Male", "Female"])
systolic_BP = st.sidebar.number_input("Systolic Blood Pressure (mmHg)", 80, 250, 120, step=1)
smoker      = st.sidebar.selectbox("Current Smoker", ["No", "Yes"])
bmi         = st.sidebar.number_input("BMI (kg/m²)", 10.0, 60.0, 25.0, step=0.1)
diabetes    = st.sidebar.selectbox("Diabetes", ["No", "Yes"])

with st.sidebar.expander("Advanced Inputs (Optional)"):
    st.caption("Population median values pre-filled. Update if available.")
    TOTCHOL  = st.number_input("Total Cholesterol (mg/dL)", 100.0, 400.0, float(median_totchol), step=1.0)
    DIABP    = st.number_input("Diastolic Blood Pressure (mmHg)", 40.0, 150.0, float(median_diabp), step=1.0)
    BPMEDS   = st.selectbox("On BP Medication", ["No", "Yes"])
    HEARTRTE = st.number_input("Resting Heart Rate (bpm)", 40.0, 150.0, float(median_heartrate), step=1.0)
    GLUCOSE  = st.number_input("Casual Glucose (mg/dL)", 39.0, 478.0, float(median_glucose), step=1.0)
    PREVHYP  = st.selectbox("History of Hypertension", ["No", "Yes"])


# ── Convert to model format ────────────────────────────────────────────
sex_value      = 1 if sex == "Male" else 2
smoker_value   = 1 if smoker == "Yes" else 0
diabetes_value = 1 if diabetes == "Yes" else 0
bpmeds_value   = 1 if BPMEDS == "Yes" else 0
prevhyp_value  = 1 if PREVHYP == "Yes" else 0

input_data = pd.DataFrame({
    "AGE": [age], "SEX": [sex_value], "TOTCHOL": [TOTCHOL],
    "SYSBP": [systolic_BP], "DIABP": [DIABP], "CURSMOKE": [smoker_value],
    "BMI": [bmi], "DIABETES": [diabetes_value], "BPMEDS": [bpmeds_value],
    "HEARTRTE": [HEARTRTE], "GLUCOSE": [GLUCOSE], "PREVHYP": [prevhyp_value]
})
input_data   = input_data[features]
scaled_input = scaler.transform(input_data)
probability  = model.predict_proba(scaled_input)[0][1]
prediction   = 1 if probability >= threshold else 0


# ── Patient summary bar ────────────────────────────────────────────────
st.markdown("### Patient Summary")
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Age", age)
c2.metric("Sex", sex)
c3.metric("Systolic BP", f"{systolic_BP} mmHg")
c4.metric("BMI", f"{bmi:.1f}")
c5.metric("Smoker", smoker)
c6.metric("Diabetes", diabetes)
st.divider()


# ── Prediction result ──────────────────────────────────────────────────
st.markdown("### Prediction Result")

col_result, col_info = st.columns([1, 2])

with col_result:
    if prediction == 1:
        st.error("## ⚠️ CVD DETECTED")
        st.markdown("The model predicts this patient is likely to develop cardiovascular disease based on their current clinical profile.")
    else:
        st.success("## ✅ NO CVD DETECTED")
        st.markdown("The model predicts this patient is unlikely to develop cardiovascular disease based on their current clinical profile.")

with col_info:
    st.info(
        "**How this works:** The Random Forest model analyses 12 clinical measurements and applies "
        "a clinically optimised classification threshold (0.38) to produce a binary outcome. "
        "The threshold was set below the default 0.5 to prioritise sensitivity — "
        "minimising the risk of missing true CVD cases. "
        "Use the explanation below to identify which factors are driving this patient's result."
    )

st.divider()


# ── SHAP Explanation ───────────────────────────────────────────────────
st.markdown("### Patient-Level Explanation")
st.caption(
    "Click below to see which factors are driving this patient's result. "
    "Factors shown in red increase CVD risk. Factors in blue reduce it."
)

feature_display_names = {
    'AGE': 'Age', 'SEX': 'Sex', 'TOTCHOL': 'Total Cholesterol',
    'SYSBP': 'Systolic Blood Pressure', 'DIABP': 'Diastolic Blood Pressure',
    'CURSMOKE': 'Smoking Status', 'BMI': 'BMI', 'DIABETES': 'Diabetes',
    'BPMEDS': 'BP Medication', 'HEARTRTE': 'Heart Rate',
    'GLUCOSE': 'Glucose', 'PREVHYP': 'Hypertension History'
}

if st.button("Generate Explanation"):
    import shap
    with st.spinner("Analysing patient factors..."):
        try:
            explainer = load_shap_explainer(model)
            shap_values = explainer.shap_values(scaled_input)
            shap_array  = np.array(shap_values)

            if isinstance(shap_values, list):
                patient_shap = shap_values[1][0]
                expected_val = explainer.expected_value[1]
            elif shap_array.ndim == 3:
                patient_shap = shap_array[0, :, 1]
                expected_val = explainer.expected_value[1]
            elif shap_array.ndim == 2 and shap_array.shape[1] == 2:
                patient_shap = shap_array[:, 1]
                expected_val = explainer.expected_value[1]
            else:
                patient_shap = shap_array[0]
                expected_val = explainer.expected_value

            feature_names = input_data.columns.tolist()

            # ── Plain language top factors ─────────────────────────────
            shap_df = pd.DataFrame({
                'Feature':    feature_names,
                'SHAP':       patient_shap,
                'Value':      input_data.iloc[0].values
            })
            shap_df['DisplayName'] = shap_df['Feature'].map(feature_display_names)
            shap_df['Direction']   = shap_df['SHAP'].apply(
                lambda x: 'Increases CVD risk' if x > 0 else 'Reduces CVD risk'
            )
            shap_df['Magnitude'] = shap_df['SHAP'].abs()
            shap_df = shap_df.sort_values('Magnitude', ascending=False)

            st.markdown("**Top factors driving this prediction:**")

            top6 = shap_df.head(6)
            col_a, col_b = st.columns(2)

            for idx, (_, row) in enumerate(top6.iterrows()):
                icon   = "🔴" if row['Direction'] == 'Increases CVD risk' else "🟢"
                effect = row['Direction']
                col    = col_a if idx % 2 == 0 else col_b
                col.markdown(
                    f"""<div style='background:white; border-radius:8px; padding:10px; 
                    margin-bottom:8px; box-shadow:0 1px 3px rgba(0,0,0,0.1);'>
                    {icon} <b>{row['DisplayName']}</b><br>
                    <span style='color:#666; font-size:0.85em;'>{effect}</span>
                    </div>""",
                    unsafe_allow_html=True
                )

            # ── Waterfall chart ────────────────────────────────────────
            st.markdown("---")
            st.caption("Detailed factor breakdown — each bar shows how much that factor shifted the prediction:")

            shap_explanation = shap.Explanation(
                values=np.array(patient_shap),
                base_values=expected_val,
                data=input_data.iloc[0].values,
                feature_names=[feature_display_names.get(f, f) for f in feature_names]
            )

            fig = plt.figure(figsize=(10, 6))
            shap.plots.waterfall(shap_explanation, show=False)
            st.pyplot(fig)
            plt.close(fig)

        except Exception as e:
            st.warning("Explanation could not be generated.")
            st.exception(e)

st.divider()


# ── What-If Simulation ─────────────────────────────────────────────────
st.markdown("### What-If Simulation")
st.caption(
    "Adjust a single risk factor to see how it changes the prediction. "
    "Useful for exploring which interventions would have the greatest impact for this patient."
)

sim_feature = st.selectbox("Select factor to adjust:", [
    "Systolic Blood Pressure", "BMI", "Total Cholesterol",
    "Heart Rate", "Age", "Smoking Status", "Diabetes"
])

feature_map = {
    "Systolic Blood Pressure": ("SYSBP",   80.0,  250.0, float(systolic_BP)),
    "BMI":                     ("BMI",     10.0,   60.0, float(bmi)),
    "Total Cholesterol":       ("TOTCHOL", 100.0,  400.0, float(TOTCHOL)),
    "Heart Rate":              ("HEARTRTE", 40.0,  150.0, float(HEARTRTE)),
    "Age":                     ("AGE",      30.0,   90.0, float(age)),
    "Smoking Status":          ("CURSMOKE",  0,      1,   int(smoker_value)),
    "Diabetes":                ("DIABETES",  0,      1,   int(diabetes_value)),
}

col_key, min_val, max_val, default_val = feature_map[sim_feature]

if col_key in ("CURSMOKE", "DIABETES"):
    label_map   = {"CURSMOKE": ("Non-smoker", "Smoker"), "DIABETES": ("No", "Yes")}
    opt0, opt1  = label_map[col_key]
    sim_choice  = st.radio(f"{sim_feature}", [opt0, opt1], index=int(default_val))
    sim_num     = 1.0 if sim_choice == opt1 else 0.0
else:
    sim_num = st.slider(
        f"Adjust {sim_feature}",
        min_value=float(min_val),
        max_value=float(max_val),
        value=float(default_val),
        step=1.0
    )

sim_input         = input_data.copy()
sim_input[col_key] = sim_num
sim_scaled        = scaler.transform(sim_input)
sim_prob          = model.predict_proba(sim_scaled)[0][1]
sim_pred          = 1 if sim_prob >= threshold else 0

col1, col2 = st.columns(2)

with col1:
    st.markdown("**Current patient**")
    if prediction == 1:
        st.error("⚠️ CVD DETECTED")
    else:
        st.success("✅ NO CVD DETECTED")

with col2:
    st.markdown(f"**If {sim_feature} = {sim_num:.0f}**")
    if sim_pred == 1:
        st.error("⚠️ CVD DETECTED")
    else:
        st.success("✅ NO CVD DETECTED")

if sim_pred != prediction:
    if prediction == 1 and sim_pred == 0:
        st.success(
            f"Adjusting **{sim_feature}** to **{sim_num:.0f}** changes the prediction "
            f"from CVD Detected to No CVD Detected. This suggests {sim_feature} "
            f"is a high-leverage intervention point for this patient."
        )
    else:
        st.warning(
            f"Adjusting **{sim_feature}** to **{sim_num:.0f}** changes the prediction "
            f"from No CVD Detected to CVD Detected."
        )
else:
    st.info(f"Adjusting **{sim_feature}** to **{sim_num:.0f}** does not change the prediction for this patient.")

st.divider()


# ── Australian Population Context ──────────────────────────────────────
st.markdown("### Australian Population Context")
st.caption("CVD prevalence rates in Australia by age group (AIHW 2023). Helps contextualise this patient's profile against the broader population.")

aihw_data = {
    "Age Group":       ["18–44", "45–54", "55–64", "65–74", "75+"],
    "Men (%)":         [1.5,      6.2,     14.8,    24.1,    38.2],
    "Women (%)":       [0.8,      3.9,     10.1,    17.4,    30.6],
}

aihw_df = pd.DataFrame(aihw_data).set_index("Age Group")

fig, ax = plt.subplots(figsize=(8, 4))
x     = np.arange(len(aihw_df))
width = 0.35
ax.bar(x - width/2, aihw_df["Men (%)"],   width, label="Men",   color="#1F4E79", alpha=0.85)
ax.bar(x + width/2, aihw_df["Women (%)"], width, label="Women", color="#2E86C1", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(aihw_df.index)
ax.set_ylabel("CVD Prevalence (%)")
ax.set_title("Australian CVD Prevalence by Age Group and Sex (AIHW 2023)")
ax.legend()

# Highlight patient's age group
age_bins   = [0, 44, 54, 64, 74, 200]
age_labels = ["18–44", "45–54", "55–64", "65–74", "75+"]
for i, (lo, hi) in enumerate(zip(age_bins, age_bins[1:])):
    if lo < age <= hi:
        ax.axvspan(i - 0.5, i + 0.5, alpha=0.15, color="orange", label="Patient's age group")
        ax.legend()
        break

st.pyplot(fig)
plt.close(fig)

pop_rate = aihw_df["Men (%)"] if sex == "Male" else aihw_df["Women (%)"]
for i, (lo, hi) in enumerate(zip(age_bins, age_bins[1:])):
    if lo < age <= hi and i < len(age_labels):
        rate = list(pop_rate)[i]
        st.info(
            f"In Australia, **{rate}%** of {sex.lower()}s aged **{age_labels[i]}** "
            f"currently have heart, stroke or vascular disease (AIHW 2023)."
        )
        break

st.divider()
st.caption(
    "CardioGuard is a prototype for educational purposes only. "
    "It is not a validated clinical instrument and should not be used to make clinical decisions. "
    "Model trained on the Framingham Heart Study (1956–1968). "
    "Threshold selected to maximise F1 on held-out test set (D'Agostino et al., 2008; Kavousi et al., 2011)."
)
