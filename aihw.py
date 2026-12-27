
import pandas as pd
import json
from pathlib import Path


def main(input_xlsx):
    input_xlsx = Path(input_xlsx)
    outdir = input_xlsx.parent / "cardio_guard_aihw_clean"
    outdir.mkdir(exist_ok=True)

    # Read sheets
    all_cvd = pd.read_excel(input_xlsx, sheet_name="All CVD", header=None)
    risk = pd.read_excel(input_xlsx, sheet_name="Risk factors", header=None)
    impact = pd.read_excel(input_xlsx, sheet_name="Impact", header=None)

    # 1. CVD prevalence by age and sex
    prevalence_rows = []
    sex_specs = [
        ("Men", 1, 5, 6),
        ("Women", 2, 7, 8),
        ("Persons", 3, 9, 10),
    ]

    for excel_row in range(10, 17):
        r = all_cvd.iloc[excel_row - 1]
        age_group = r[0]

        for sex, number_col, pct_col, ci_col in sex_specs:
            prevalence_rows.append({
                "age_group": age_group,
                "sex": sex,
                "estimated_people": r[number_col],
                "prevalence_percent": r[pct_col],
                "ci_95": r[ci_col],
            })

    prevalence_df = pd.DataFrame(prevalence_rows)
    prevalence_df.to_csv(outdir / "aihw_cvd_prevalence_by_age_sex.csv", index=False)

    # 2. Risk factors: with vs without CVD
    risk_rows = []
    current_category = None

    for excel_row in range(206, 214):
        r = risk.iloc[excel_row - 1]
        label = r[0]

        if pd.isna(label):
            continue

        if label in ["Behavioural risk factors", "Biomedical risk factors"]:
            current_category = label
            continue

        specs = [
            ("With CVD", "Men", 1, 2),
            ("With CVD", "Women", 3, 4),
            ("With CVD", "Persons", 5, 6),
            ("Without CVD", "Men", 8, 9),
            ("Without CVD", "Women", 10, 11),
            ("Without CVD", "Persons", 12, 13),
        ]

        for status, sex, pct_col, ci_col in specs:
            risk_rows.append({
                "risk_factor_category": current_category,
                "risk_factor": label,
                "cvd_status": status,
                "sex": sex,
                "percent": r[pct_col],
                "ci_95": r[ci_col],
            })

    risk_df = pd.DataFrame(risk_rows)
    risk_df.to_csv(outdir / "aihw_cvd_risk_factors_with_without_cvd.csv", index=False)

    # 3. Expenditure by condition
    expenditure_rows = []

    for excel_row in range(111, 123):
        r = impact.iloc[excel_row - 1]

        expenditure_rows.append({
            "condition": r[0],
            "public_hospital_admitted_patient_aud": r[1],
            "private_hospital_services_aud": r[2],
            "public_hospital_outpatient_aud": r[3],
            "public_hospital_emergency_department_aud": r[4],
            "general_practitioner_services_aud": r[5],
            "specialist_services_aud": r[6],
            "medical_imaging_aud": r[7],
            "pathology_aud": r[8],
            "allied_health_and_other_services_aud": r[9],
            "pharmaceutical_benefits_scheme_aud": r[10],
            "dental_expenditure_aud": r[11],
            "all_areas_aud": r[12],
        })

    expenditure_df = pd.DataFrame(expenditure_rows)
    expenditure_df.to_csv(outdir / "aihw_cvd_expenditure_by_condition.csv", index=False)

    # 4. Expenditure by age and sex
    age_headers = impact.iloc[132, 1:].tolist()
    age_expenditure_rows = []

    for excel_row in range(134, 137):
        r = impact.iloc[excel_row - 1]
        sex = r[0]

        for idx, age_group in enumerate(age_headers, start=1):
            age_expenditure_rows.append({
                "sex": sex,
                "age_group": age_group,
                "expenditure_aud": r[idx],
            })

    age_expenditure_df = pd.DataFrame(age_expenditure_rows)
    age_expenditure_df.to_csv(outdir / "aihw_cvd_expenditure_by_age_sex.csv", index=False)

    # 5. Summary numbers for slides
    summary = {
        "australians_18_plus_with_self_reported_hsvd_estimated_people": 1150200,
        "total_18_plus_hsvd_prevalence_percent": 6.2,
        "all_cardiovascular_conditions_health_expenditure_aud_2018_19": 11833999163,
        "all_cardiovascular_conditions_health_expenditure_aud_rounded_billions": 11.8,
    }

    with open(outdir / "aihw_cvd_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Done. Clean files saved to: {outdir}")


if __name__ == "__main__":
    main("AIHW-CVD-92-HSVD-facts-data-tables-09022023.xlsx")
