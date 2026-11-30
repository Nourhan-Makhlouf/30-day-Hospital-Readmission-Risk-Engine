# 30-Day Hospital Readmission Risk Engine & Fairness Audit

An end-to-end data science project: predicting 30-day readmission for diabetic inpatients, calibrating the predicted risks, explaining individual predictions, **auditing the model for bias across race and age**, and deploying a clinician-facing risk calculator with Streamlit and Docker.

> **Disclaimer:** research and portfolio project. Not validated for clinical use.

![Fairness audit](docs/fairness_tpr_fpr.png)

## Why this project
Hospital readmissions within 30 days are costly and often preventable. A risk model can help a hospital direct limited follow-up resources to the patients who need them most, but only if its probabilities are trustworthy and it does not systematically serve some groups worse than others. This project addresses both points, not just predictive accuracy.

## Highlights
- **Patient-level data split** (`GroupShuffleSplit`) to avoid leakage: 101,766 encounters come from only ~71.5k patients
- **Clinical feature engineering:** ICD-9 grouping into 9 categories, medication-change counts, prior-utilisation totals, discharge destination
- **Rigorous cleaning:** removed patients who died or went to hospice (they cannot be readmitted) and removed the label-leaking column
- **Class imbalance handled honestly:** compared plain vs. re-weighted XGBoost; re-weighting did not improve ranking and distorted probabilities
- **Calibration:** Platt scaling vs. isotonic, evaluated on data not used to fit the calibrator (Brier, ECE, reliability diagrams)
- **Explainability:** SHAP global and per-patient explanations
- **Fairness audit (Fairlearn):** selection rate, TPR, FPR, precision, calibration and AUC by race and age band, with bootstrap confidence intervals
- **Deployment:** Streamlit app in a Docker container

## Results (held-out test patients)
| Metric | Logistic regression | XGBoost + Platt |
|---|---|---|
| ROC-AUC | __LR_ROC__ | __ROC_AUC__ |
| PR-AUC | __LR_PR__ | __PR_AUC__ |
| Brier score | __LR_BRIER__ | __BRIER__ |

Flagging the top 10% highest-risk discharges (threshold chosen on validation data):
- Readmission rate among flagged patients: **__PRECISION__%** (average: __BASE_RATE__%)
- Share of all readmissions captured: **__RECALL__%**
- Lift vs. random selection: **__LIFT__x**

Discrimination is modest, which is typical for readmission models trained on hospital records alone.

![SHAP importance](docs/shap_importance.png)

## Fairness audit
| Finding | Detail |
|---|---|
| Race, selection rate / FPR | __FINDING_1__ |
| Race, TPR (missed readmissions) | __FINDING_2__ |
| Age | __FINDING_3__ |
| Calibration by group | __FINDING_4__ |

Race and age group were **not** used as inputs for the audit's purposes (age enters only as a clinical variable, `age_num`). The decision threshold was fixed on validation data, and the test set was used once. Small groups (e.g. Asian, ~100 test encounters) are reported but not interpreted. Full tables and confidence intervals are in the notebook (Section 11).

## Repository structure
```
├── notebooks/readmission_risk_engine.ipynb   # full analysis
├── app/
│   ├── app.py                                # Streamlit app
│   └── features.py                           # input -> model-ready row
├── artifacts/                                # trained preprocessor, model, calibrator, metadata
├── docs/                                     # figures used in this README
├── Dockerfile
├── requirements.txt
└── README.md
```

## Run the app
**With Docker**
```bash
docker build -t readmission-risk-app .
docker run --rm -p 8501:8501 readmission-risk-app
```
Open http://localhost:8501

**Without Docker**
```bash
pip install -r requirements.txt
streamlit run app/app.py
```

## Reproduce the analysis
1. Download the dataset from the [UCI repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008) (`diabetic_data.csv` and `IDS_mapping.csv`). The data is not included in this repository.
2. Open `notebooks/readmission_risk_engine.ipynb` in Google Colab, upload the zip, and run all cells. Random seeds are fixed (`random_state=42`).

## Model card
| | |
|---|---|
| **Model** | XGBoost classifier with Platt calibration, version 1.0 |
| **Intended use** | Demonstration of a decision-support tool that ranks adult diabetic discharges by 30-day readmission risk, to help prioritise follow-up |
| **Out-of-scope** | Autonomous clinical decisions; use on populations or periods different from the training data; use as a basis for denying care |
| **Training data** | UCI Diabetes 130-US Hospitals (1999-2008), 130 hospitals, 99,340 encounters after cleaning |
| **Target** | Readmission within 30 days (positive rate ~11%) |
| **Inputs** | Demographics (age, gender), admission and discharge information, prior utilisation, diagnosis groups, lab indicators, diabetes medications. Race is **not** an input. |
| **Evaluation** | Patient-level train/validation/test split; threshold and calibration fitted on validation; test used once |
| **Fairness** | Audited across race and age band (see above and notebook Section 11) |
| **Limitations** | Old data (ICD-9 era); modest discrimination; weaker ranking in the oldest patients; some subgroups too small to audit; readmission is a proxy for need; not clinically validated |
| **Ethical considerations** | Risk scores should support, not replace, clinical judgement. Group differences found in the audit should be reviewed with clinicians and ethicists before any real-world use. |

## Tech stack
Python, pandas, scikit-learn, XGBoost, SHAP, Fairlearn, Streamlit, Docker

## Data citation
Strack, B., DeShazo, J. P., Gennings, C., et al. (2014). *Impact of HbA1c Measurement on Hospital Readmission Rates: Analysis of 70,000 Clinical Database Patient Records.* BioMed Research International.

## License
Code: MIT. The dataset is distributed by UCI under its own license; see the dataset page.
