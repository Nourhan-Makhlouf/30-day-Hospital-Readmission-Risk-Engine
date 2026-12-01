"""Clinician-facing 30-day readmission risk calculator (decision support demo)."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb

from features import build_patient_row, group_contributions

ART = Path(__file__).resolve().parent.parent / "artifacts"

st.set_page_config(page_title="30-Day Readmission Risk Calculator", page_icon="🏥", layout="wide")


# ----------------------------------------------------------------------------
# Load the trained artifacts once (cached between interactions)
# ----------------------------------------------------------------------------
@st.cache_resource
def load_artifacts():
    meta = json.loads((ART / "metadata.json").read_text())
    prep = joblib.load(ART / "preprocessor.joblib")
    booster = xgb.Booster()
    booster.load_model(str(ART / "xgb_model.json"))
    platt = joblib.load(ART / "platt_calibrator.joblib")
    return meta, prep, booster, platt


def to_logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


meta, prep, booster, platt = load_artifacts()
opts = meta["cat_options"]
dflt = meta["defaults"]


def idx(options, value):
    """Index of `value` in `options` (0 if missing) for selectbox defaults."""
    return options.index(value) if value in options else 0


# Friendly labels for coded fields (codes come from IDS_mapping.csv).
# Death / hospice destinations are intentionally absent: those patients were excluded from training.
DISCHARGE = {
    "Home": "1",
    "Home with home health service": "6",
    "Skilled nursing facility (SNF)": "3",
    "Another short-term hospital": "2",
    "Rehabilitation facility / unit": "22",
    "Another inpatient care institution": "5",
    "Intermediate care facility": "4",
    "Long-term care hospital": "23",
    "Left against medical advice": "7",
}
ADM_TYPE = {"Emergency": "1", "Urgent": "2", "Elective": "3"}
ADM_SOURCE = {
    "Emergency room": "7",
    "Physician referral": "1",
    "Clinic referral": "2",
    "Transfer from a hospital": "4",
    "Transfer from another health care facility": "6",
}
PRETTY = {
    "number_inpatient": "Inpatient visits, past year",
    "number_emergency": "Emergency visits, past year",
    "number_outpatient": "Outpatient visits, past year",
    "total_prior_visits": "Total prior visits",
    "discharge_disposition_id": "Discharge destination (code)",
    "discharge_home": "Discharged home",
    "diag_1_group": "Primary diagnosis group",
    "diag_2_group": "Secondary diagnosis group",
    "diag_3_group": "Third diagnosis group",
    "number_diagnoses": "Number of diagnoses",
    "time_in_hospital": "Length of stay (days)",
    "num_medications": "Number of medications",
    "num_lab_procedures": "Lab procedures",
    "num_procedures": "Procedures",
    "age_num": "Age (band midpoint)",
    "num_meds_active": "Diabetes drugs prescribed",
    "num_meds_changed": "Diabetes drugs with dose change",
    "A1Cresult": "HbA1c result",
    "admission_source_id": "Admission source (code)",
    "admission_type_id": "Admission type (code)",
}

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🏥 30-Day Readmission Risk Calculator")
st.caption(
    "Adults with diabetes · Decision-support **demo** built on the UCI Diabetes 130-US Hospitals "
    "dataset (1999-2008). Not validated for clinical use. It supports, and never replaces, clinical judgement."
)

# ----------------------------------------------------------------------------
# Input form
# ----------------------------------------------------------------------------
with st.form("patient_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        st.subheader("Patient & stay")
        age = st.slider("Age (years)", 0, 100, 65)
        gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
        time_in_hospital = st.slider("Length of stay (days)", 1, 14, int(dflt["time_in_hospital"]))
        adm_type = st.selectbox("Admission type", list(ADM_TYPE))
        adm_source = st.selectbox("Admission source", list(ADM_SOURCE))
        discharge = st.selectbox("Discharge destination", list(DISCHARGE))

    with c2:
        st.subheader("Utilisation & clinical load")
        number_inpatient = st.number_input("Inpatient visits, past year", 0, 100, 0)
        number_emergency = st.number_input("Emergency visits, past year", 0, 100, 0)
        number_outpatient = st.number_input("Outpatient visits, past year", 0, 100, 0)
        number_diagnoses = st.slider("Number of diagnoses", 1, 16, int(dflt["number_diagnoses"]))
        num_medications = st.slider("Number of medications", 1, 81, int(dflt["num_medications"]))
        num_lab_procedures = st.slider("Lab procedures", 1, 132, int(dflt["num_lab_procedures"]))
        num_procedures = st.slider("Procedures (non-lab)", 0, 6, int(dflt["num_procedures"]))

    with c3:
        st.subheader("Diagnoses, labs & diabetes drugs")
        d1_opts = opts["diag_1_group"]
        diag_1 = st.selectbox("Primary diagnosis group", d1_opts, index=idx(d1_opts, "Circulatory"))
        a1c = st.selectbox("HbA1c result", ["Not_tested", "Norm", ">7", ">8"])
        glu = st.selectbox("Max glucose serum", ["Not_tested", "Norm", ">200", ">300"])
        insulin = st.radio("Insulin", ["No", "Steady", "Up", "Down"], horizontal=True)
        metformin = st.radio("Metformin", ["No", "Steady", "Up", "Down"], horizontal=True)
        other_options = [d for d in meta["med_cols"] if d not in ("insulin", "metformin")]
        other_drugs = st.multiselect("Other diabetes drugs prescribed", other_options)
        med_changed = st.checkbox("Diabetes medication changed during stay (added, stopped, or dose)")

    with st.expander("Advanced inputs (default = most common value in training data)"):
        a1, a2 = st.columns(2)
        d2_opts, d3_opts = opts["diag_2_group"], opts["diag_3_group"]
        diag_2 = a1.selectbox("Secondary diagnosis group", d2_opts, index=idx(d2_opts, dflt["diag_2_group"]))
        diag_3 = a2.selectbox("Third diagnosis group", d3_opts, index=idx(d3_opts, dflt["diag_3_group"]))
        st.caption("Not shown: medical specialty and payer code (set to their training defaults).")

    st.form_submit_button("Calculate risk", type="primary")

# ----------------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------------
form = {
    "age": age, "gender": gender, "time_in_hospital": time_in_hospital,
    "num_lab_procedures": num_lab_procedures, "num_procedures": num_procedures,
    "num_medications": num_medications, "number_diagnoses": number_diagnoses,
    "number_outpatient": number_outpatient, "number_emergency": number_emergency,
    "number_inpatient": number_inpatient,
    "admission_type_id": ADM_TYPE[adm_type],
    "discharge_disposition_id": DISCHARGE[discharge],
    "admission_source_id": ADM_SOURCE[adm_source],
    "diag_1_group": diag_1, "diag_2_group": diag_2, "diag_3_group": diag_3,
    "A1Cresult": a1c, "max_glu_serum": glu,
    "insulin": insulin, "metformin": metformin,
    "other_drugs": other_drugs, "med_changed": med_changed,
}

row = build_patient_row(meta, form)
X_row = prep.transform(row)
dmat = xgb.DMatrix(X_row)

raw_score = float(booster.predict(dmat)[0])                                   # model probability
risk = float(platt.predict_proba(to_logit(np.array([raw_score])))[0, 1])     # calibrated risk
contribs = booster.predict(dmat, pred_contribs=True)[0][:-1]                  # SHAP values (log-odds)

base_rate = meta["base_rate"]
threshold = meta["threshold"]

# ----------------------------------------------------------------------------
# Results
# ----------------------------------------------------------------------------
st.divider()
left, right = st.columns([1, 2])

with left:
    st.subheader("Result")
    st.metric(
        "Predicted 30-day readmission risk",
        f"{risk:.1%}",
        delta=f"{(risk - base_rate) * 100:+.1f} points vs. average ({base_rate:.1%})",
        delta_color="inverse",
    )
    if risk >= threshold:
        st.warning(
            f"**Above the follow-up threshold ({threshold:.1%}).** "
            "This discharge is in the highest-risk ~10% of the validation data."
        )
    else:
        st.success(f"Below the follow-up threshold ({threshold:.1%}).")
    st.caption(
        "Risk is a calibrated probability: among similar patients, about this share were "
        "readmitted within 30 days."
    )

with right:
    st.subheader("Why this score?")
    grouped = group_contributions(meta, contribs)
    top_up = grouped[grouped > 0].sort_values(ascending=False).head(5)
    top_down = grouped[grouped < 0].sort_values().head(5)

    def explain_table(series):
        return pd.DataFrame({
            "Factor": [PRETTY.get(k, k) for k in series.index],
            "Patient value": [str(row[k].iloc[0]) for k in series.index],
            "Effect (log-odds)": series.round(3).values,
        })

    e1, e2 = st.columns(2)
    with e1:
        st.markdown("**⬆ Factors raising risk**")
        st.dataframe(explain_table(top_up), hide_index=True)
    with e2:
        st.markdown("**⬇ Factors lowering risk**")
        st.dataframe(explain_table(top_down), hide_index=True)
    st.caption(
        "Effects are SHAP values in log-odds from the underlying XGBoost model. They explain what the "
        "**model** uses, not what causes readmission."
    )

# ----------------------------------------------------------------------------
# Footer: model facts
# ----------------------------------------------------------------------------
with st.expander("About this model"):
    tm = meta["test_metrics"]
    st.markdown(
        f"""
- **Model:** XGBoost + Platt calibration, version {meta['model_version']}
- **Data:** {meta['trained_on']}
- **Held-out test performance:** ROC-AUC {tm['roc_auc']:.3f}, PR-AUC {tm['pr_auc']:.3f}, Brier {tm['brier']:.3f}
- **Follow-up threshold:** {threshold:.1%} calibrated risk (top ~10% on validation data)
- **Race is not a model input**; fairness was audited across race and age groups (see the notebook).
- **Known limits:** 1999-2008 US hospital data; ranking performance is modest and weaker in the oldest patients;
  some inputs are set to training defaults.
"""
    )