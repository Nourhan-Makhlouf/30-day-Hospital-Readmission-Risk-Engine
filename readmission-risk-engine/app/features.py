"""Pure-Python helpers used by the Streamlit app (no Streamlit / XGBoost imports,
so they are easy to test)."""

import numpy as np
import pandas as pd

# Direct numeric / categorical fields collected from the clinician form
DIRECT_FIELDS = [
    "gender", "time_in_hospital", "num_lab_procedures", "num_procedures",
    "num_medications", "number_diagnoses", "number_outpatient",
    "number_emergency", "number_inpatient", "admission_type_id",
    "discharge_disposition_id", "admission_source_id", "diag_1_group",
    "diag_2_group", "diag_3_group", "A1Cresult", "max_glu_serum",
]


def age_to_num(age_years):
    """Same encoding as training: midpoint of the 10-year band (e.g. 67 -> 65)."""
    band = min(int(age_years) // 10, 9)
    return band * 10 + 5


def build_patient_row(meta, form):
    """Turn the clinician's inputs into one row with exactly the training columns."""
    # Start from training-set defaults (median / most frequent value)
    row = dict(meta["defaults"])

    # Fields entered directly
    for key in DIRECT_FIELDS:
        row[key] = form[key]
    row["age_num"] = age_to_num(form["age"])

    # Diabetes drugs: all "No" unless selected
    for drug in meta["med_cols"]:
        row[drug] = "No"
    row["insulin"] = form["insulin"]
    row["metformin"] = form["metformin"]
    for drug in form["other_drugs"]:
        row[drug] = "Steady"

    # Derived features (same definitions as in the notebook)
    meds = [row[d] for d in meta["med_cols"]]
    row["num_meds_active"] = sum(v != "No" for v in meds)
    row["num_meds_changed"] = sum(v in ("Up", "Down") for v in meds)
    row["diabetesMed"] = "Yes" if row["num_meds_active"] > 0 else "No"
    row["change"] = "Ch" if (form["med_changed"] or row["num_meds_changed"] > 0) else "No"
    row["total_prior_visits"] = (
        form["number_outpatient"] + form["number_emergency"] + form["number_inpatient"]
    )
    row["discharge_home"] = int(str(form["discharge_disposition_id"]) == "1")

    # One-row table in the exact column order used for training
    df = pd.DataFrame([row])[meta["input_columns"]]
    df[meta["num_cols"]] = df[meta["num_cols"]].astype(float)
    df[meta["cat_cols"]] = df[meta["cat_cols"]].astype(str)
    return df


def original_name(feature, cat_cols):
    """'cat__diag_1_group_Diabetes' -> 'diag_1_group'; 'num__age_num' -> 'age_num'."""
    if feature.startswith("num__"):
        return feature[len("num__"):]
    name = feature[len("cat__"):]
    for c in sorted(cat_cols, key=len, reverse=True):
        if name.startswith(c + "_"):
            return c
    return name


def group_contributions(meta, contribs):
    """Sum per-column contributions (log-odds) into one value per original feature."""
    names = [original_name(f, meta["cat_cols"]) for f in meta["feature_names"]]
    s = pd.Series(np.asarray(contribs, dtype=float), index=names)
    return s.groupby(level=0).sum().sort_values()