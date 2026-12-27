# Explainable Credit Risk & Underwriting Decision Engine (XAI for Lending)

An end-to-end **BFSI Credit Risk & Explainable AI (XAI)** underwriting platform built with **XGBoost**, **SHAP**, **Plotly**, and **Streamlit**. Designed for Banks and NBFCs to score loan applicants in real time, route applications into automated risk tiers, quantify Expected Loss, and generate human-readable reasons aligned with **RBI Fair Practices** and **ECOA** transparency guidelines.

---

## Business Problem & Impact

Traditional manual underwriting creates operational bottlenecks, while opaque black-box ML models fail regulatory auditability requirements. This engine solves both:

- **73.49% Instant Underwriting Automation:** Automatically routes **52.28%** of applications to **Auto-Approve** and **21.21%** to **Auto-Reject**, reserving credit officer bandwidth for the **26.51%** borderline **Manual Review** segment.
- **Portfolio Default Reduction:** Slashes the approved-portfolio default rate from a **21.87%** baseline down to **2.45%** on the 6,484-applicant holdout test set.
- **Audit-Ready Explainability:** Computes local SHAP attributions grouped into clean business drivers and exports structured **Credit Underwriting Memos (`.txt`)** for compliance review.
- **Hybrid Policy + ML Governance:** Combines calibrated risk ranking with deterministic banking knockout and leverage escalation rules.

---

## Model Performance (Holdout Test Set: 6,484 / 32,416 Clean Records)

| Model | ROC-AUC | Default Recall | Precision | F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| **XGBoost (Class Weight — Production)** | **0.9447** | **78.98%** | 81.45% | 0.8020 |
| XGBoost (SMOTE) | 0.9314 | 73.84% | **90.41%** | **0.8129** |
| Random Forest (SMOTE) | 0.9258 | 73.98% | 83.45% | 0.7843 |
| Logistic Regression (SMOTE) | 0.8395 | 65.30% | 55.85% | 0.6021 |

**Why `XGBoost (Class Weight)` outperformed SMOTE:** On a moderate 78:22 class imbalance (`78.13%` non-default vs. `21.87%` default), native `scale_pos_weight` (~3.57) preserves empirical feature distributions without synthetic SMOTE boundary noise—delivering superior risk ranking (**0.9447 ROC-AUC**, **78.98% Recall**) and monotonic tier separation. Where strict regulatory PD calibration is required, post-hoc calibration (Isotonic Regression or Platt Scaling) can be layered on top.

---

## 3-Tier Underwriting Policy & Portfolio Results

| Underwriting Tier | Default Probability (PD) | Routing Action | Test Share | Applicants | Actual Default Rate |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Auto-Approve** | `< 20%` | Straight-Through Digital Processing | 52.28% | 3,390 | **2.45%** (83 defaults) |
| **Manual Review** | `20% – 50%` | Credit Officer income & bank verification | 26.51% | 1,719 | **12.51%** (215 defaults) |
| **Auto-Reject** | `> 50%` | Declined — High NPA Risk | 21.21% | 1,375 | **81.45%** (1,120 / 1,418 defaults blocked) |

- **Illustrative NPA Exposure Protected:** `1,120` intercepted defaults × `$9,594` dataset mean loan amount × `60%` standard unsecured LGD ≈ **`$6.45M`** in estimated loss exposure avoided on the test set.
- **Deterministic Policy Rules:** Hard Knockouts override to `AUTO-REJECT` when (`cb_person_default_on_file == "Y"` and `loan_grade in [E, F, G]`) or `loan_percent_income > 60%`. Soft Policy Flags escalate `AUTO-APPROVE` cases to `MANUAL REVIEW` when `loan_percent_income > 45%` or (`loan_int_rate > 20%` and `loan_percent_income > 30%`).

---

## Feature Engineering & SHAP Explainability

The trained model (`xgb_credit_risk_engine.pkl`) consumes an exact **19-feature** schema:

- **Applicant & Credit Bureau Features (5):** `person_age`, `person_income`, `person_emp_length`, `cb_person_default_on_file` (`N: 0, Y: 1`), `cb_person_cred_hist_length`
- **Loan Terms (3):** `loan_amnt`, `loan_int_rate`, `loan_grade` (`A: 0` through `G: 6`)
- **Engineered Financial Ratios (3):**
  - `loan_percent_income = loan_amnt / person_income`
  - `interest_burden = (loan_amnt * (loan_int_rate / 100)) / person_income`
  - `cred_hist_to_age = cb_person_cred_hist_length / person_age`
- **One-Hot Encoded Categoricals (8, `drop_first=True`):** `person_home_ownership_{OTHER, OWN, RENT}` (baseline: `MORTGAGE`) and `loan_intent_{EDUCATION, HOMEIMPROVEMENT, MEDICAL, PERSONAL, VENTURE}` (baseline: `DEBTCONSOLIDATION`)

**SHAP Explainability (Local & Global):**
- **Global Drivers:** Evaluated across the test set in `Credit_Risk_Underwriting.ipynb` via `shap.TreeExplainer`.
- **Local Attribution Grouping:** In `app.py`, one-hot dummy SHAP values are mathematically summed back into unified **`Home Ownership`** and **`Loan Purpose`** drivers (13 clean business drivers total), powering the Top 8 Plotly impact chart, dynamic decision summary (`Approval Decision Summary` / `Manual Review Drivers` / `Adverse Action Reasons`), and downloadable `.txt` Credit Memo.

---

## Application Capabilities

1. **Tab 1 — Live Underwriting Simulator:** 3 one-click presentation presets (`Prime Low-Risk Applicant`, `Borderline Review Applicant`, `High-Risk Applicant`), safe age/tenure clamping, configurable LGD & cutoff sliders, Expected Loss (`PD × EAD × LGD`) calculation, risk gauge, grouped SHAP chart, and `.txt` memo export.
2. **Tab 2 — Batch Loan Scoring (CSV / Excel):** Downloadable 6-row sample CSV template, `.csv`/`.xlsx`/`.xls` upload with schema validation and median imputation, batch KPIs, total portfolio Expected Loss, decision tier chart, optional `loan_status` validation table, and scored CSV download.
3. **Tab 3 — Model Benchmarks & Business Impact:** Holdout KPI strip, model comparison chart & table, 3-tier portfolio share vs. `% Default` breakdown, and calibration rationale.

---

## Tech Stack

- **ML & XAI:** Python, XGBoost (`XGBClassifier`), SHAP (`TreeExplainer`), Scikit-learn, Joblib
- **Data & Visualization:** Pandas, NumPy, Plotly, OpenPyXL
- **Web App & Deployment:** Streamlit (`1.58.0`), `.streamlit/config.toml` (light banking theme)

---

## Local Setup & Run Instructions

```bash
git clone https://github.com/pythondeveloper09/explainable-credit-risk-engine.git
cd explainable-credit-risk-engine
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`).

### Streamlit Community Cloud Deployment
1. Push `app.py`, `requirements.txt`, `xgb_credit_risk_engine.pkl`, `.streamlit/config.toml`, `.gitignore`, and `README.md` to GitHub.
2. On [share.streamlit.io](https://share.streamlit.io), create a **New app**, select `pythondeveloper09/explainable-credit-risk-engine` (`main` branch), and set **Main file path** to `app.py`.
3. Click **Deploy**.
