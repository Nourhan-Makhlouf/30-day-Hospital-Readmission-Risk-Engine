# 30-Day Hospital Readmission Risk Engine & Fairness Audit

An end-to-end data science project: predicting 30-day readmission for diabetic inpatients, calibrating the predicted risks, explaining individual predictions, **auditing the model for bias across race and age**, and deploying a clinician-facing risk calculator with Streamlit.

> **Disclaimer:** research and portfolio project. Not validated for clinical use.

![App result](docs/app_screenshot_1.png)
![App explanation](docs/app_screenshot_2.png)

## Why this project
Hospital readmissions within 30 days are costly and often preventable. A risk model can help a hospital direct limited follow-up resources to the patients who need them most, but only if its probabilities are trustworthy and it does not systematically serve some groups worse than others. This project addresses both points, not just predictive accuracy.

## Highlights
- **Patient-level data split** (`GroupShuffleSplit`) to avoid leakage: 101,766 encounters come from only ~71.5k patients
- **Clinical feature engineering:** ICD-9 grouping into 9 categories, medication-change counts, prior-utilisation totals, discharge destination
- **Careful cleaning:** removed patients who died or went to hospice (they cannot be readmitted) and the label-leaking `readmitted` column
- **Class imbalance handled honestly:** compared plain vs. re-weighted XGBoost; re-weighting did not improve ranking and distorted probabilities
- **Calibration:** Platt scaling vs. isotonic, evaluated on data not used to fit the calibrator (Brier, ECE, reliability diagrams)
- **Explainability:** SHAP global and per-patient explanations
- **Fairness audit (Fairlearn):** selection rate, TPR, FPR, precision, calibration and AUC by race and age band, with bootstrap confidence intervals
- **Deployment:** Streamlit app, with a Dockerfile

## Results (held-out test patients)
| Metric | Logistic regression | XGBoost + Platt |
|---|---|---|
| ROC-AUC | 0.670 | **0.681** |
| PR-AUC | 0.226 | **0.240** |
| Brier score | 0.0959 | **0.0951** |
| ECE (calibration error) | 0.0074 | **0.0052** |

Flagging the top 10% highest-risk discharges (threshold 19.7% calibrated risk, chosen on validation data):
- Readmission rate among flagged patients: **28.0%** (average: 11.3%)
- Share of all readmissions captured: **24.7%**
- Lift vs. random selection: **2.47x**

Discrimination is modest, which is typical for readmission models trained on hospital records alone. Predicted probabilities are well calibrated (mean predicted risk 11.3% vs. observed 11.3%).

## Fairness audit
Gaps are measured against the largest group in each category (Caucasian for race, ages 60-79 for age), with 95% bootstrap confidence intervals.

| Finding | Detail |
|---|---|
| Race, selection rate / FPR | African American patients were flagged 1.0 point more often than Caucasian patients (not significant), but received about 1.6 points more unnecessary flags (FPR gap, 95% CI 0.6 to 2.8, significant). "Other" had a lower FPR (-3.2 points). |
| Race, TPR (missed readmissions) | No significant TPR gap for African American, Hispanic or Other patients (wide intervals for the small groups). Patients with **unrecorded race** were flagged 4.6 points less often, and their readmissions were caught 15.9 points less often (CI -24.6 to -6.1), so the model works worse for them. |
| Age | Patients under 40 were flagged more often (+4.5 points) and had a much higher TPR (+22.3 points, wide CI) and a slightly higher FPR (+2.0 points) than patients aged 60-79. Ages 40-59 had slightly lower selection and FPR. No significant differences for 80+. |
| Calibration and ranking by group | Calibration is close in the large groups (African American: 10.8% observed vs. 11.4% predicted; Caucasian: 11.7% vs. 11.4%). The model over-predicts risk for patients with unrecorded race (7.2% observed vs. 9.8% predicted). By age, calibration is good from 40 upwards; patients under 40 are slightly under-predicted (12.2% vs. 11.1%). Ranking quality (ROC-AUC) is lowest for patients aged 80+ (0.605) and for unrecorded race (0.645). |

Race was **not** a model input (age enters only as a clinical variable). The decision threshold was fixed on validation data and the test set was used once. Small groups (e.g. Asian, ~100 test encounters) are reported but not interpreted. The summary Fairlearn gaps (equalized odds difference 0.295 for race, 0.257 for age) are driven mostly by small groups with wide confidence intervals, so the per-group intervals above are more informative. Full tables are in the notebook (Section 11).

## Repository structure
```
├── notebooks/readmission_risk_engine.ipynb   # full analysis
├── app/
│   ├── app.py                                # Streamlit app
│   └── features.py                           # input -> model-ready row
├── artifacts/                                # trained preprocessor, model, calibrator, metadata
├── docs/                                     # screenshots and figures
├── Dockerfile
├── requirements.txt
└── README.md
```

## Run the app
Requires Python 3.11 or newer.
```bash
pip install -r requirements.txt
streamlit run app/app.py
```
Open http://localhost:8501

Using Docker:
```bash
docker build -t readmission-risk-app .
docker run --rm -p 8501:8501 readmission-risk-app
```

## Reproduce the analysis
1. Download the dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (`diabetic_data.csv` and `IDS_mapping.csv`). The data is not included in this repository.
2. Open `notebooks/readmission_risk_engine.ipynb` in Google Colab, upload the zip, and run all cells. Random seeds are fixed (`random_state=42`).

## Model card
| | |
|---|---|
| **Model** | XGBoost classifier with Platt calibration, version 1.0 |
| **Intended use** | Demonstration of a decision-support tool that ranks diabetic discharges by 30-day readmission risk, to help prioritise follow-up |
| **Out of scope** | Autonomous clinical decisions; use on populations or periods different from the training data; denying care |
| **Training data** | UCI Diabetes 130-US Hospitals (1999-2008), 130 hospitals, 99,340 encounters after cleaning |
| **Target** | Readmission within 30 days (positive rate ~11%) |
| **Inputs** | Age, gender, admission and discharge information, prior utilisation, diagnosis groups, lab indicators, diabetes medications. Race is not an input. |
| **Evaluation** | Patient-level train/validation/test split; threshold and calibration fitted on validation; test used once |
| **Limitations** | Old data (ICD-9 era); modest discrimination; weaker ranking in the oldest patients and for patients with unrecorded race; some subgroups too small to audit; readmission is a proxy for need; not clinically validated |
| **Ethical considerations** | Scores should support, not replace, clinical judgement. Group differences found in the audit should be reviewed with clinicians and ethicists before any real-world use. |

## Tech stack
Python, pandas, scikit-learn, XGBoost, SHAP, Fairlearn, Streamlit, Docker

## Data citation
Strack, B., DeShazo, J. P., Gennings, C., et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.

## License
Code: MIT. The dataset is distributed by UCI under its own license; see the dataset page.