from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

st.set_page_config(
    page_title="Explainable Credit Risk & Underwriting Decision Engine",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = "xgb_credit_risk_engine.pkl"

GRADE_MAP = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5, "G": 6}
INV_GRADE_MAP = {v: k for k, v in GRADE_MAP.items()}
DEFAULT_ON_FILE_MAP = {"N": 0, "Y": 1}

HOME_OWNERSHIP_OPTIONS = ["RENT", "MORTGAGE", "OWN", "OTHER"]
LOAN_INTENT_OPTIONS = [
    "PERSONAL",
    "EDUCATION",
    "MEDICAL",
    "VENTURE",
    "HOMEIMPROVEMENT",
    "DEBTCONSOLIDATION",
]

HOME_DUMMY_COLS = [
    "person_home_ownership_OTHER",
    "person_home_ownership_OWN",
    "person_home_ownership_RENT",
]
INTENT_DUMMY_COLS = [
    "loan_intent_EDUCATION",
    "loan_intent_HOMEIMPROVEMENT",
    "loan_intent_MEDICAL",
    "loan_intent_PERSONAL",
    "loan_intent_VENTURE",
]

FEATURE_COLUMNS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
    "interest_burden",
    "cred_hist_to_age",
    "person_home_ownership_OTHER",
    "person_home_ownership_OWN",
    "person_home_ownership_RENT",
    "loan_intent_EDUCATION",
    "loan_intent_HOMEIMPROVEMENT",
    "loan_intent_MEDICAL",
    "loan_intent_PERSONAL",
    "loan_intent_VENTURE",
]

REQUIRED_BATCH_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

GRADE_INT_RATE_MEDIANS = {
    "A": 7.49,
    "B": 10.99,
    "C": 13.48,
    "D": 15.31,
    "E": 16.82,
    "F": 18.54,
    "G": 20.16,
}
OVERALL_INT_RATE_MEDIAN = 10.99
NUMERIC_FALLBACK_MEDIANS = {
    "person_age": 26.0,
    "person_income": 55000.0,
    "person_emp_length": 4.0,
    "loan_amnt": 8000.0,
    "cb_person_cred_hist_length": 4.0,
}

DEMO_PRESETS = {
    "Prime Low-Risk Applicant": {
        "person_age": 36,
        "person_income": 105000,
        "person_emp_length": 9,
        "person_home_ownership": "MORTGAGE",
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 11,
        "loan_amnt": 10000,
        "loan_int_rate": 7.8,
        "loan_grade": "A",
        "loan_intent": "EDUCATION",
    },
    "Borderline Review Applicant": {
        "person_age": 29,
        "person_income": 55000,
        "person_emp_length": 4,
        "person_home_ownership": "RENT",
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 6,
        "loan_amnt": 14000,
        "loan_int_rate": 13.9,
        "loan_grade": "C",
        "loan_intent": "HOMEIMPROVEMENT",
    },
    "High-Risk Applicant": {
        "person_age": 25,
        "person_income": 38000,
        "person_emp_length": 2,
        "person_home_ownership": "RENT",
        "cb_person_default_on_file": "Y",
        "cb_person_cred_hist_length": 3,
        "loan_amnt": 12000,
        "loan_int_rate": 15.5,
        "loan_grade": "D",
        "loan_intent": "PERSONAL",
    },
}

HOME_LABELS = {
    "MORTGAGE": "Mortgage",
    "RENT": "Rent",
    "OWN": "Own",
    "OTHER": "Other",
}

INTENT_LABELS = {
    "PERSONAL": "Personal",
    "EDUCATION": "Education",
    "MEDICAL": "Medical",
    "VENTURE": "Venture",
    "HOMEIMPROVEMENT": "Home Improvement",
    "DEBTCONSOLIDATION": "Debt Consolidation",
}


def inject_styles() -> None:
    """Apply clean, executive light-theme banking CSS styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F4F7FB;
            color: #0F172A;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1260px;
        }
        .stApp label, .stApp label p {
            color: #0F172A !important;
            font-weight: 500 !important;
        }
        button[data-testid="stBaseButton-secondary"] {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            font-weight: 600 !important;
        }
        button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #EFF6FF !important;
            color: #1D4ED8 !important;
            border-color: #1D4ED8 !important;
        }
        button[data-testid="stBaseButton-primary"] {
            background-color: #1D4ED8 !important;
            color: #FFFFFF !important;
            border: 1px solid #1D4ED8 !important;
            font-weight: 600 !important;
        }
        button[data-testid="stBaseButton-primary"]:hover {
            background-color: #1E40AF !important;
            border-color: #1E40AF !important;
        }
        /* Executive Header */
        .exec-header {
            background: linear-gradient(135deg, #0B192C 0%, #142B4D 60%, #1D3B68 100%);
            border-radius: 14px;
            padding: 1.65rem 2rem;
            color: #FFFFFF;
            box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
            margin-bottom: 1.25rem;
            border: 1px solid rgba(255, 255, 255, 0.08);
        }
        .exec-eyebrow {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.1em;
            text-transform: uppercase;
            color: #93C5FD;
            background: rgba(147, 197, 253, 0.12);
            border: 1px solid rgba(147, 197, 253, 0.25);
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .exec-title {
            font-size: 1.85rem;
            font-weight: 750;
            line-height: 1.2;
            margin: 0 0 0.85rem 0;
            color: #FFFFFF;
            letter-spacing: -0.02em;
        }
        .purpose-card {
            background: rgba(255, 255, 255, 0.96);
            color: #1E293B;
            border-radius: 10px;
            padding: 0.95rem 1.2rem;
            border-left: 4px solid #2563EB;
            font-size: 0.92rem;
            line-height: 1.55;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
        }
        .purpose-card p {
            margin: 0.22rem 0;
            color: #1E293B;
        }
        .purpose-card strong {
            color: #0F172A;
        }
        /* Section Titles & Cards */
        .section-heading {
            font-size: 1.05rem;
            font-weight: 700;
            color: #0F172A;
            margin: 0.35rem 0 0.75rem 0;
            padding-bottom: 0.35rem;
            border-bottom: 1px solid #E2E8F0;
            letter-spacing: -0.01em;
        }
        /* KPI Metric Cards */
        .kpi-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #1E3A8A;
            border-radius: 10px;
            padding: 0.9rem 1.05rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.75rem;
        }
        .kpi-label {
            font-size: 0.75rem;
            font-weight: 650;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: #64748B;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.48rem;
            font-weight: 750;
            color: #0F172A;
            line-height: 1.15;
        }
        .kpi-sub {
            font-size: 0.78rem;
            color: #475569;
            margin-top: 0.22rem;
        }
        /* Decision Banner */
        .decision-banner {
            border-radius: 12px;
            padding: 1.15rem 1.4rem;
            margin: 0.9rem 0 1.1rem 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 1rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        }
        .decision-approve {
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            border-left: 6px solid #059669;
            color: #064E3B;
        }
        .decision-review {
            background: #FFFBEB;
            border: 1px solid #FDE68A;
            border-left: 6px solid #D97706;
            color: #78350F;
        }
        .decision-reject {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            border-left: 6px solid #DC2626;
            color: #7F1D1D;
        }
        .decision-tag {
            font-size: 0.74rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
            opacity: 0.9;
        }
        .decision-main {
            font-size: 1.45rem;
            font-weight: 800;
            letter-spacing: -0.01em;
            margin: 0;
        }
        .decision-action {
            font-size: 0.92rem;
            font-weight: 500;
            margin-top: 0.2rem;
        }
        .decision-policy-note {
            font-size: 0.83rem;
            margin-top: 0.35rem;
            font-weight: 600;
        }
        .decision-badges {
            display: flex;
            flex-direction: column;
            align-items: flex-end;
            gap: 0.4rem;
        }
        .decision-pill {
            font-size: 0.86rem;
            font-weight: 700;
            padding: 0.42rem 0.9rem;
            border-radius: 999px;
            background: rgba(255, 255, 255, 0.86);
            border: 1px solid rgba(15, 23, 42, 0.08);
            color: #0F172A;
            white-space: nowrap;
        }
        .policy-pill-pass {
            background: #ECFDF5;
            border: 1px solid #6EE7B7;
            color: #065F46;
        }
        .policy-pill-flag {
            background: #FEF3C7;
            border: 1px solid #FCD34D;
            color: #92400E;
        }
        .policy-pill-knockout {
            background: #FEE2E2;
            border: 1px solid #FCA5A5;
            color: #991B1B;
        }
        /* Adverse Action Card */
        .adverse-card {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        .adverse-title {
            font-size: 1rem;
            font-weight: 750;
            color: #0F172A;
            margin: 0 0 0.25rem 0;
        }
        .adverse-subtitle {
            font-size: 0.81rem;
            color: #64748B;
            margin-bottom: 0.9rem;
        }
        .factor-group-label {
            font-size: 0.76rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            margin: 0.75rem 0 0.45rem 0;
        }
        .factor-risk {
            color: #B91C1C;
        }
        .factor-safe {
            color: #047857;
        }
        .factor-item {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.52rem 0.7rem;
            border-radius: 8px;
            margin-bottom: 0.42rem;
            font-size: 0.87rem;
        }
        .factor-item-risk {
            background: #FEF2F2;
            border: 1px solid #FECACA;
            color: #7F1D1D;
        }
        .factor-item-safe {
            background: #ECFDF5;
            border: 1px solid #A7F3D0;
            color: #064E3B;
        }
        .factor-impact {
            font-weight: 750;
            font-variant-numeric: tabular-nums;
            margin-left: 0.75rem;
            white-space: nowrap;
        }
        .callout-card {
            background: #EFF6FF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid #1D4ED8;
            border-radius: 10px;
            padding: 1rem 1.25rem;
            color: #1E3A8A;
            font-size: 0.92rem;
            line-height: 1.55;
            margin-top: 0.9rem;
        }
        .el-highlight-card {
            background: #FFFFFF;
            border: 1px solid #CBD5E1;
            border-left: 4px solid #1E3A8A;
            border-radius: 10px;
            padding: 0.85rem 1.15rem;
            color: #0F172A;
            font-size: 0.94rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }
        .ratio-strip {
            background: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 8px;
            padding: 0.65rem 0.9rem;
            font-size: 0.83rem;
            color: #334155;
            margin-top: 0.45rem;
        }
        .required-cols-box {
            background: #F8FAFC;
            border: 1px solid #CBD5E1;
            border-radius: 10px;
            padding: 0.85rem 1.05rem;
            font-size: 0.95rem;
            line-height: 1.8;
            color: #0F172A;
        }
        .col-pill {
            display: inline-block;
            background-color: #F1F5F9;
            color: #0F172A;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            padding: 3px 8px;
            margin: 2px 3px;
            font-size: 0.9rem;
            font-weight: 600;
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            line-height: 1.35;
        }
        .preset-indicator {
            font-size: 0.82rem;
            color: #475569;
            margin-bottom: 0.65rem;
        }
        /* Tabs refinement */
        div[data-baseweb="tab-list"] {
            gap: 0.5rem;
            border-bottom: 1px solid #CBD5E1;
            margin-bottom: 1rem;
        }
        button[data-baseweb="tab"] {
            font-weight: 650;
            color: #475569;
            padding: 0.55rem 1.1rem;
            border-radius: 8px 8px 0 0;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #0F172A;
            background-color: #FFFFFF;
        }
        /* Plotly chart wrapper */
        div[data-testid="stPlotlyChart"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 0.5rem 0.6rem;
            box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_model():
    """Load pre-trained XGBoost underwriting model from disk."""
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error(
            f"Trained model file `{MODEL_PATH}` was not found in the project root directory. "
            "Ensure `xgb_credit_risk_engine.pkl` is present alongside `app.py`."
        )
        st.stop()
    except Exception as exc:
        st.error(f"Failed to load `{MODEL_PATH}`: {exc}")
        st.stop()


@st.cache_resource
def load_explainer(_model):
    """Initialize cached SHAP TreeExplainer for fast local attributions."""
    return shap.TreeExplainer(_model)


def init_session_state() -> None:
    """Initialize form widget keys and default risk policy settings."""
    if "initialized" not in st.session_state:
        for key, value in DEMO_PRESETS["Prime Low-Risk Applicant"].items():
            st.session_state[key] = value
        st.session_state["active_preset"] = "Prime Low-Risk Applicant"
        st.session_state["lgd_pct"] = 60
        st.session_state["approve_cutoff"] = 20
        st.session_state["reject_cutoff"] = 50
        st.session_state["initialized"] = True


def apply_preset(preset_name: str) -> None:
    """Populate all applicant inputs from a selected presentation preset."""
    for key, value in DEMO_PRESETS[preset_name].items():
        st.session_state[key] = value
    st.session_state["active_preset"] = preset_name


def mark_custom_profile() -> None:
    """Update profile badge when user edits inputs manually."""
    st.session_state["active_preset"] = "Custom Applicant Profile"


def build_feature_frame() -> pd.DataFrame:
    """Transform UI inputs into the exact 19-column DataFrame expected by the model."""
    age = float(st.session_state["person_age"])
    income = float(st.session_state["person_income"])
    emp_length = float(st.session_state["person_emp_length"])
    home_ownership = st.session_state["person_home_ownership"]
    default_on_file = st.session_state["cb_person_default_on_file"]
    cred_hist_length = int(st.session_state["cb_person_cred_hist_length"])
    loan_amnt = float(st.session_state["loan_amnt"])
    loan_int_rate = float(st.session_state["loan_int_rate"])
    loan_grade = st.session_state["loan_grade"]
    loan_intent = st.session_state["loan_intent"]

    row = {col: 0 for col in FEATURE_COLUMNS}
    row["person_age"] = age
    row["person_income"] = income
    row["person_emp_length"] = emp_length
    row["loan_grade"] = GRADE_MAP[loan_grade]
    row["loan_amnt"] = loan_amnt
    row["loan_int_rate"] = loan_int_rate
    row["loan_percent_income"] = loan_amnt / income
    row["cb_person_default_on_file"] = DEFAULT_ON_FILE_MAP[default_on_file]
    row["cb_person_cred_hist_length"] = cred_hist_length
    row["interest_burden"] = (loan_amnt * (loan_int_rate / 100.0)) / income
    row["cred_hist_to_age"] = cred_hist_length / age

    if home_ownership != "MORTGAGE":
        row[f"person_home_ownership_{home_ownership}"] = 1
    if loan_intent != "DEBTCONSOLIDATION":
        row[f"loan_intent_{loan_intent}"] = 1

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def evaluate_policy_rules(row_dict: dict) -> dict:
    """Evaluate deterministic BFSI credit policy knockout and escalation rules."""
    default_flag = str(row_dict["cb_person_default_on_file"]).strip().upper()
    grade = str(row_dict["loan_grade"]).strip().upper()
    lti = float(row_dict["loan_percent_income"])
    int_rate = float(row_dict["loan_int_rate"])

    hard_reasons = []
    if default_flag == "Y" and grade in {"E", "F", "G"}:
        hard_reasons.append(
            "Policy Knockout: Prior default on file combined with subprime credit grade (E–G)"
        )
    if lti > 0.60:
        hard_reasons.append(
            "Policy Knockout: Requested loan exceeds 60% of annual income"
        )

    if hard_reasons:
        return {
            "status": "hard_knockout",
            "badge": "Hard Policy Override",
            "pill_class": "policy-pill-knockout",
            "reason": "; ".join(hard_reasons),
        }

    if lti > 0.45 or (int_rate > 20.0 and lti > 0.30):
        return {
            "status": "soft_flag",
            "badge": "Policy Escalation",
            "pill_class": "policy-pill-flag",
            "reason": (
                "Soft Policy Flag: High leverage (>45% Loan-to-Income or >20% APR with >30% LTI)"
            ),
        }

    return {
        "status": "passed",
        "badge": "Policy Check: Passed",
        "pill_class": "policy-pill-pass",
        "reason": "Passed all deterministic credit knockout and leverage checks.",
    }


def resolve_underwriting_decision(
    prob: float,
    row_dict: dict,
    approve_cutoff_pct: float = 20.0,
    reject_cutoff_pct: float = 50.0,
) -> dict:
    """Combine ML probability cutoffs with deterministic policy rules."""
    approve_thresh = approve_cutoff_pct / 100.0
    reject_thresh = reject_cutoff_pct / 100.0

    if prob < approve_thresh:
        ml_tier = "AUTO-APPROVE"
    elif prob <= reject_thresh:
        ml_tier = "MANUAL REVIEW"
    else:
        ml_tier = "AUTO-REJECT"

    policy = evaluate_policy_rules(row_dict)
    final_tier = ml_tier
    if policy["status"] == "hard_knockout":
        final_tier = "AUTO-REJECT"
    elif policy["status"] == "soft_flag" and ml_tier == "AUTO-APPROVE":
        final_tier = "MANUAL REVIEW"

    if final_tier == "AUTO-APPROVE":
        return {
            "tier": "AUTO-APPROVE",
            "ml_tier": ml_tier,
            "action": "Straight-Through Digital Processing — Eligible for instant sanction",
            "css_class": "decision-approve",
            "color": "#059669",
            "band": f"Low Risk (< {approve_cutoff_pct:.0f}% PD)",
            "summary_heading": "Approval Decision Summary",
            "policy": policy,
        }
    if final_tier == "MANUAL REVIEW":
        action = (
            "Escalated by policy rules for Credit Officer income and bank verification"
            if policy["status"] == "soft_flag" and ml_tier == "AUTO-APPROVE"
            else "Route to Credit Officer for income and bank statement verification"
        )
        return {
            "tier": "MANUAL REVIEW",
            "ml_tier": ml_tier,
            "action": action,
            "css_class": "decision-review",
            "color": "#D97706",
            "band": f"Moderate Risk ({approve_cutoff_pct:.0f}%–{reject_cutoff_pct:.0f}% PD)",
            "summary_heading": "Manual Review Drivers",
            "policy": policy,
        }
    action = (
        "Declined via Hard Policy Override — Mandatory credit knockout triggered"
        if policy["status"] == "hard_knockout" and ml_tier != "AUTO-REJECT"
        else "Declined — High NPA Risk exceeding underwriting cutoff"
    )
    return {
        "tier": "AUTO-REJECT",
        "ml_tier": ml_tier,
        "action": action,
        "css_class": "decision-reject",
        "color": "#DC2626",
        "band": f"High Risk (> {reject_cutoff_pct:.0f}% PD)",
        "summary_heading": "Adverse Action Reasons",
        "policy": policy,
    }


def format_base_feature_info(feature_name: str, row: pd.Series) -> tuple[str, str]:
    """Translate raw non-dummy model column names and values into business labels."""
    val = float(row[feature_name])
    mapping = {
        "person_age": ("Applicant Age", f"{int(val)} yrs"),
        "person_income": ("Annual Income", f"${val:,.0f}"),
        "person_emp_length": ("Employment Length", f"{int(val)} yrs"),
        "loan_grade": ("Credit Risk Grade", f"Grade {INV_GRADE_MAP.get(int(val), str(int(val)))}"),
        "loan_amnt": ("Requested Loan Amount", f"${val:,.0f}"),
        "loan_int_rate": ("Interest Rate", f"{val:.1f}%"),
        "loan_percent_income": ("Loan-to-Income Ratio", f"{val:.1%}"),
        "cb_person_default_on_file": (
            "Prior Default on File",
            "Yes" if int(val) == 1 else "No",
        ),
        "cb_person_cred_hist_length": ("Credit History Length", f"{int(val)} yrs"),
        "interest_burden": ("Annual Interest Burden", f"{val:.2%}"),
        "cred_hist_to_age": ("Credit History-to-Age Ratio", f"{val:.2f}"),
    }
    return mapping.get(feature_name, (feature_name, f"{val:.2f}"))


def build_grouped_shap_df(
    shap_vals: np.ndarray,
    feature_df: pd.DataFrame,
    home_ownership: str,
    loan_intent: str,
) -> pd.DataFrame:
    """Aggregate one-hot dummy SHAP values into parent categorical groups (13 drivers)."""
    shap_by_col = dict(zip(FEATURE_COLUMNS, [float(v) for v in shap_vals]))
    row_series = feature_df.iloc[0]

    records = []
    skip_cols = set(HOME_DUMMY_COLS + INTENT_DUMMY_COLS)
    for feat_name in FEATURE_COLUMNS:
        if feat_name in skip_cols:
            continue
        label, disp_val = format_base_feature_info(feat_name, row_series)
        records.append(
            {
                "feature": feat_name,
                "label": label,
                "display_value": disp_val,
                "shap_value": shap_by_col[feat_name],
            }
        )

    home_shap = sum(shap_by_col[col] for col in HOME_DUMMY_COLS)
    records.append(
        {
            "feature": "person_home_ownership",
            "label": "Home Ownership",
            "display_value": HOME_LABELS.get(home_ownership, home_ownership.title()),
            "shap_value": float(home_shap),
        }
    )

    intent_shap = sum(shap_by_col[col] for col in INTENT_DUMMY_COLS)
    records.append(
        {
            "feature": "loan_intent",
            "label": "Loan Purpose",
            "display_value": INTENT_LABELS.get(loan_intent, loan_intent.title()),
            "shap_value": float(intent_shap),
        }
    )

    return pd.DataFrame(records)


def create_risk_gauge(
    prob: float,
    decision_color: str,
    approve_cutoff: float = 20.0,
    reject_cutoff: float = 50.0,
) -> go.Figure:
    """Build a semicircle default-probability gauge with active policy zones."""
    prob_pct = prob * 100.0
    tick_vals = sorted({0, int(approve_cutoff), int(reject_cutoff), 80, 100})
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_pct,
            domain={"x": [0.05, 0.95], "y": [0.10, 0.88]},
            number={"suffix": "%", "valueformat": ".2f", "font": {"size": 36, "color": "#0F172A"}},
            title={
                "text": "Predicted Probability of Default (PD)",
                "font": {"size": 15, "color": "#0F172A"},
            },
            gauge={
                "axis": {
                    "range": [0, 100],
                    "tickvals": tick_vals,
                    "ticktext": [f"{t}%" for t in tick_vals],
                    "tickcolor": "#475569",
                    "ticklen": 6,
                    "tickfont": {"color": "#334155", "size": 12},
                },
                "bar": {"color": decision_color, "thickness": 0.34},
                "bgcolor": "#F8FAFC",
                "borderwidth": 1,
                "bordercolor": "#CBD5E1",
                "steps": [
                    {"range": [0, approve_cutoff], "color": "#D1FAE5"},
                    {"range": [approve_cutoff, reject_cutoff], "color": "#FEF3C7"},
                    {"range": [reject_cutoff, 100], "color": "#FEE2E2"},
                ],
                "threshold": {
                    "line": {"color": "#0F172A", "width": 4},
                    "thickness": 0.85,
                    "value": prob_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=320,
        margin=dict(l=38, r=38, t=64, b=34),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#0F172A"},
    )
    return fig


def create_shap_bar_chart(shap_df: pd.DataFrame) -> go.Figure:
    """Plot the Top 8 grouped local SHAP feature contributions."""
    top_df = shap_df.reindex(shap_df["shap_value"].abs().sort_values(ascending=False).index).head(8)
    plot_df = top_df.iloc[::-1].copy()

    colors = ["#DC2626" if v > 0 else "#059669" for v in plot_df["shap_value"]]
    labels = [f"{lbl} ({val})" for lbl, val in zip(plot_df["label"], plot_df["display_value"])]
    text_vals = [f"{v:+.2f}" for v in plot_df["shap_value"]]

    max_abs = max(float(plot_df["shap_value"].abs().max()), 0.5)
    pad = max_abs * 0.26

    fig = go.Figure(
        go.Bar(
            x=plot_df["shap_value"],
            y=labels,
            orientation="h",
            marker={"color": colors, "line": {"width": 0}},
            text=text_vals,
            textposition="outside",
            textfont={"size": 12, "color": "#0F172A"},
            hovertemplate="<b>%{y}</b><br>SHAP Impact: %{x:+.3f} log-odds<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.4, line_color="#475569")
    fig.update_layout(
        title={
            "text": "Top 8 Local SHAP Drivers (Red = Risk Up, Green = Risk Down)",
            "font": {"size": 14, "color": "#0F172A"},
            "x": 0.01,
        },
        xaxis={
            "title": "SHAP Impact on Default Log-Odds",
            "range": [-(max_abs + pad), max_abs + pad],
            "gridcolor": "#F1F5F9",
            "zeroline": False,
            "tickfont": {"color": "#334155"},
            "title_font": {"color": "#0F172A", "size": 12},
        },
        yaxis={
            "tickfont": {"color": "#0F172A", "size": 12},
        },
        height=370,
        margin=dict(l=10, r=24, t=46, b=42),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#0F172A"},
        showlegend=False,
    )
    return fig


def build_credit_memo_text(
    profile: dict,
    feature_df: pd.DataFrame,
    prob: float,
    expected_loss: float,
    lgd_pct: int,
    approve_cutoff: int,
    reject_cutoff: int,
    decision: dict,
    risk_drivers: pd.DataFrame,
    protective_drivers: pd.DataFrame,
) -> str:
    """Format an audit-ready text underwriting memo for download."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lti = float(feature_df["loan_percent_income"].iloc[0])
    burden = float(feature_df["interest_burden"].iloc[0])
    cred_ratio = float(feature_df["cred_hist_to_age"].iloc[0])

    risk_lines = (
        "\n".join(
            f"  - {r['label']} ({r['display_value']}): {r['shap_value']:+.3f} log-odds"
            for _, r in risk_drivers.iterrows()
        )
        or "  - None"
    )
    safe_lines = (
        "\n".join(
            f"  - {r['label']} ({r['display_value']}): {r['shap_value']:+.3f} log-odds"
            for _, r in protective_drivers.iterrows()
        )
        or "  - None"
    )

    return (
        "========================================================================\n"
        "EXPLAINABLE CREDIT RISK & UNDERWRITING DECISION MEMO\n"
        "========================================================================\n"
        f"Generated At       : {timestamp}\n"
        f"Model Engine       : XGBoost Classifier (xgb_credit_risk_engine.pkl) + SHAP\n"
        "\n"
        "1. APPLICANT PROFILE\n"
        "------------------------------------------------------------------------\n"
        f"Age                : {profile['person_age']} years\n"
        f"Annual Income      : ${profile['person_income']:,.0f} (USD)\n"
        f"Employment Length  : {profile['person_emp_length']} years\n"
        f"Home Ownership     : {profile['person_home_ownership']} ({HOME_LABELS[profile['person_home_ownership']]})\n"
        f"Prior Default      : {profile['cb_person_default_on_file']}\n"
        f"Credit History     : {profile['cb_person_cred_hist_length']} years\n"
        "\n"
        "2. LOAN REQUEST & ENGINEERED RATIOS\n"
        "------------------------------------------------------------------------\n"
        f"Requested Amount   : ${profile['loan_amnt']:,.0f} (USD)\n"
        f"Interest Rate      : {profile['loan_int_rate']:.1f}% APR\n"
        f"Credit Risk Grade  : {profile['loan_grade']}\n"
        f"Loan Purpose       : {profile['loan_intent']} ({INTENT_LABELS[profile['loan_intent']]})\n"
        f"Loan-to-Income     : {lti:.2%}\n"
        f"Interest Burden    : {burden:.2%}\n"
        f"Credit Hist / Age  : {cred_ratio:.2f}\n"
        "\n"
        "3. POLICY CHECK, RISK SCORING & FINAL DECISION\n"
        "------------------------------------------------------------------------\n"
        f"Policy Settings    : LGD={lgd_pct}% | Approve < {approve_cutoff}% | Reject > {reject_cutoff}%\n"
        f"Policy Rule Check  : {decision['policy']['badge']} — {decision['policy']['reason']}\n"
        f"Predicted PD       : {prob:.2%}\n"
        f"Expected Loss (EL) : ${expected_loss:,.2f} (PD x ${profile['loan_amnt']:,.0f} x {lgd_pct}% LGD)\n"
        f"ML Tier            : {decision['ml_tier']}\n"
        f"Final Decision     : {decision['tier']}\n"
        f"Routing Action     : {decision['action']}\n"
        "\n"
        "4. SHAP EXPLAINABILITY ATTRIBUTION (LOG-ODDS IMPACT)\n"
        "------------------------------------------------------------------------\n"
        "Top Risk-Increasing Factors:\n"
        f"{risk_lines}\n\n"
        "Top Protective Factors:\n"
        f"{safe_lines}\n"
        "========================================================================\n"
    )


def prepare_batch_features(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean uploaded batch records and produce exact 19-column model matrix + rule metadata."""
    df = raw_df.copy()

    # Normalize categoricals before grade-median interest-rate imputation
    df["loan_grade"] = (
        df["loan_grade"].fillna("B").astype(str).str.strip().str.upper().replace({"": "B", "NAN": "B", "NONE": "B"})
    )
    df.loc[~df["loan_grade"].isin(GRADE_MAP.keys()), "loan_grade"] = "B"

    df["person_home_ownership"] = (
        df["person_home_ownership"]
        .fillna("OTHER")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"": "OTHER", "NAN": "OTHER", "NONE": "OTHER"})
    )
    df.loc[~df["person_home_ownership"].isin(HOME_OWNERSHIP_OPTIONS), "person_home_ownership"] = "OTHER"

    df["loan_intent"] = (
        df["loan_intent"]
        .fillna("PERSONAL")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"": "PERSONAL", "NAN": "PERSONAL", "NONE": "PERSONAL"})
    )
    df.loc[~df["loan_intent"].isin(LOAN_INTENT_OPTIONS), "loan_intent"] = "PERSONAL"

    default_norm = (
        df["cb_person_default_on_file"]
        .fillna("N")
        .astype(str)
        .str.strip()
        .str.upper()
        .replace({"YES": "Y", "TRUE": "Y", "1": "Y", "NO": "N", "FALSE": "N", "0": "N", "": "N", "NAN": "N"})
    )
    default_norm = default_norm.where(default_norm.isin(["Y", "N"]), "N")
    df["cb_person_default_on_file"] = default_norm

    numeric_cols = [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "cb_person_cred_hist_length",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df.loc[df["person_age"] <= 0, "person_age"] = np.nan
    df.loc[df["person_income"] <= 0, "person_income"] = np.nan

    # Impute interest rate by loan grade median in batch, then training grade median, then 10.99
    batch_grade_medians = df.groupby("loan_grade")["loan_int_rate"].transform("median")
    df["loan_int_rate"] = df["loan_int_rate"].fillna(batch_grade_medians)
    df["loan_int_rate"] = df["loan_int_rate"].fillna(df["loan_grade"].map(GRADE_INT_RATE_MEDIANS))
    df["loan_int_rate"] = df["loan_int_rate"].fillna(OVERALL_INT_RATE_MEDIAN)

    for col, fallback_val in NUMERIC_FALLBACK_MEDIANS.items():
        col_median = df[col].median()
        fill_val = fallback_val if pd.isna(col_median) else float(col_median)
        df[col] = df[col].fillna(fill_val)

    df["loan_percent_income"] = df["loan_amnt"] / df["person_income"]
    df["interest_burden"] = (df["loan_amnt"] * (df["loan_int_rate"] / 100.0)) / df["person_income"]
    df["cred_hist_to_age"] = df["cb_person_cred_hist_length"] / df["person_age"]

    features = pd.DataFrame(index=df.index)
    features["person_age"] = df["person_age"].astype(float)
    features["person_income"] = df["person_income"].astype(float)
    features["person_emp_length"] = df["person_emp_length"].astype(float)
    features["loan_grade"] = df["loan_grade"].map(GRADE_MAP).astype(int)
    features["loan_amnt"] = df["loan_amnt"].astype(float)
    features["loan_int_rate"] = df["loan_int_rate"].astype(float)
    features["loan_percent_income"] = df["loan_percent_income"].astype(float)
    features["cb_person_default_on_file"] = df["cb_person_default_on_file"].map(DEFAULT_ON_FILE_MAP).astype(int)
    features["cb_person_cred_hist_length"] = df["cb_person_cred_hist_length"].astype(int)
    features["interest_burden"] = df["interest_burden"].astype(float)
    features["cred_hist_to_age"] = df["cred_hist_to_age"].astype(float)

    features["person_home_ownership_OTHER"] = (df["person_home_ownership"] == "OTHER").astype(int)
    features["person_home_ownership_OWN"] = (df["person_home_ownership"] == "OWN").astype(int)
    features["person_home_ownership_RENT"] = (df["person_home_ownership"] == "RENT").astype(int)

    features["loan_intent_EDUCATION"] = (df["loan_intent"] == "EDUCATION").astype(int)
    features["loan_intent_HOMEIMPROVEMENT"] = (df["loan_intent"] == "HOMEIMPROVEMENT").astype(int)
    features["loan_intent_MEDICAL"] = (df["loan_intent"] == "MEDICAL").astype(int)
    features["loan_intent_PERSONAL"] = (df["loan_intent"] == "PERSONAL").astype(int)
    features["loan_intent_VENTURE"] = (df["loan_intent"] == "VENTURE").astype(int)

    features = features[FEATURE_COLUMNS]
    rule_meta = df[
        ["cb_person_default_on_file", "loan_grade", "loan_percent_income", "loan_int_rate", "loan_amnt"]
    ].copy()
    return features, rule_meta


def build_sample_batch_df() -> pd.DataFrame:
    """Provide 6 realistic sample applications covering Approve, Review, Reject, and Knockout."""
    return pd.DataFrame(
        [
            {
                "person_age": 36,
                "person_income": 105000,
                "person_home_ownership": "MORTGAGE",
                "person_emp_length": 9,
                "loan_intent": "EDUCATION",
                "loan_grade": "A",
                "loan_amnt": 10000,
                "loan_int_rate": 7.8,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 11,
            },
            {
                "person_age": 41,
                "person_income": 130000,
                "person_home_ownership": "OWN",
                "person_emp_length": 12,
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "A",
                "loan_amnt": 12000,
                "loan_int_rate": 7.2,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 14,
            },
            {
                "person_age": 29,
                "person_income": 55000,
                "person_home_ownership": "RENT",
                "person_emp_length": 4,
                "loan_intent": "HOMEIMPROVEMENT",
                "loan_grade": "C",
                "loan_amnt": 14000,
                "loan_int_rate": 13.9,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 6,
            },
            {
                "person_age": 34,
                "person_income": 50000,
                "person_home_ownership": "MORTGAGE",
                "person_emp_length": 6,
                "loan_intent": "MEDICAL",
                "loan_grade": "B",
                "loan_amnt": 24000,
                "loan_int_rate": 10.5,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 8,
            },
            {
                "person_age": 25,
                "person_income": 38000,
                "person_home_ownership": "RENT",
                "person_emp_length": 2,
                "loan_intent": "PERSONAL",
                "loan_grade": "D",
                "loan_amnt": 12000,
                "loan_int_rate": 15.5,
                "cb_person_default_on_file": "Y",
                "cb_person_cred_hist_length": 3,
            },
            {
                "person_age": 30,
                "person_income": 65000,
                "person_home_ownership": "MORTGAGE",
                "person_emp_length": 5,
                "loan_intent": "DEBTCONSOLIDATION",
                "loan_grade": "F",
                "loan_amnt": 15000,
                "loan_int_rate": 18.5,
                "cb_person_default_on_file": "Y",
                "cb_person_cred_hist_length": 7,
            },
        ]
    )


def create_batch_tier_chart(counts_df: pd.DataFrame) -> go.Figure:
    """Create a clean bar chart of batch underwriting decision tier counts."""
    fig = go.Figure(
        go.Bar(
            x=counts_df["Decision"],
            y=counts_df["Count"],
            marker_color=counts_df["Color"],
            text=[f"{c:,} ({p:.1f}%)" for c, p in zip(counts_df["Count"], counts_df["Share"])],
            textposition="outside",
            textfont={"size": 12, "color": "#0F172A"},
        )
    )
    max_count = max(int(counts_df["Count"].max()), 1)
    fig.update_layout(
        title={
            "text": "Batch Portfolio Decision Tier Breakdown",
            "font": {"size": 14, "color": "#0F172A"},
        },
        xaxis={"tickfont": {"color": "#0F172A", "size": 12}},
        yaxis={
            "title": "Applicant Count",
            "range": [0, max_count * 1.22],
            "gridcolor": "#F1F5F9",
            "tickfont": {"color": "#334155"},
            "title_font": {"color": "#0F172A"},
        },
        height=340,
        margin=dict(l=20, r=20, t=52, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font={"family": "Inter, Segoe UI, sans-serif", "color": "#0F172A"},
        showlegend=False,
    )
    return fig


def render_header() -> None:
    """Render executive title and 2-line purpose banner at the top of the app."""
    st.markdown(
        """
        <div class="exec-header">
            <div class="exec-eyebrow">BFSI Credit Risk &amp; XAI Underwriting Platform &bull; XGBoost + Policy Rules + SHAP</div>
            <h1 class="exec-title">Explainable Credit Risk &amp; Underwriting Decision Engine</h1>
            <div class="purpose-card">
                <p><strong>What this engine does:</strong> Evaluates a loan applicant's profile in real time to predict default probability, automatically routes the application into Auto-Approve, Manual Review, or Auto-Reject, and explains the exact reasons behind every decision using SHAP.</p>
                <p><strong>Why it matters:</strong> Helps Banks &amp; NBFCs automate ~73.5% of underwriting decisions, slash approved-portfolio defaults from 21.87% down to 2.45%, and provide transparent rejection reasons compliant with RBI Fair Practices guidelines.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_simulator_tab(model, explainer) -> None:
    """Render Tab 1: Interactive Live Underwriting Simulator + Policy Rules + SHAP."""
    st.markdown('<div class="section-heading">Quick Presentation Demo Presets</div>', unsafe_allow_html=True)

    preset_cols = st.columns(3)
    preset_specs = [
        ("Prime Low-Risk Applicant", "Auto-Approve (<20% PD)"),
        ("Borderline Review Applicant", "Manual Review (20–50% PD)"),
        ("High-Risk Applicant", "Auto-Reject (>50% PD)"),
    ]
    for col, (preset_name, caption) in zip(preset_cols, preset_specs):
        is_active = st.session_state.get("active_preset") == preset_name
        with col:
            st.button(
                preset_name,
                key=f"btn_{preset_name}",
                help=f"Load preset profile triggering {caption}",
                on_click=apply_preset,
                args=(preset_name,),
                type="primary" if is_active else "secondary",
                width="stretch",
            )

    active_label = st.session_state.get("active_preset", "Custom Applicant Profile")
    st.markdown(
        f'<div class="preset-indicator">Active Profile Mode: <strong>{active_label}</strong> &mdash; Adjust any field below for real-time scoring.</div>',
        unsafe_allow_html=True,
    )

    with st.expander("Underwriting Policy & Risk Settings (LGD & Cutoffs)", expanded=False):
        p1, p2, p3 = st.columns(3)
        with p1:
            st.slider(
                "LGD — Loss Given Default (%)",
                min_value=20,
                max_value=90,
                step=5,
                format="%d%%",
                key="lgd_pct",
            )
        with p2:
            st.slider(
                "Auto-Approve Cutoff (%)",
                min_value=5,
                max_value=40,
                step=1,
                format="%d%%",
                key="approve_cutoff",
            )
        with p3:
            st.slider(
                "Auto-Reject Cutoff (%)",
                min_value=45,
                max_value=85,
                step=1,
                format="%d%%",
                key="reject_cutoff",
            )

    lgd_pct = int(st.session_state["lgd_pct"])
    approve_cutoff = int(st.session_state["approve_cutoff"])
    reject_cutoff = max(int(st.session_state["reject_cutoff"]), approve_cutoff + 5)

    st.markdown('<div class="section-heading">Applicant Profile &amp; Loan Request</div>', unsafe_allow_html=True)
    col_left, col_right = st.columns(2, gap="large")

    with col_left:
        st.markdown("**Applicant Profile**")
        c1, c2 = st.columns(2)
        with c1:
            st.number_input(
                "Age (Years)",
                min_value=20,
                max_value=65,
                step=1,
                key="person_age",
                on_change=mark_custom_profile,
            )

        current_age = int(st.session_state["person_age"])
        max_emp = max(0, current_age - 18)
        max_cred = max(2, current_age - 18)
        st.session_state["person_emp_length"] = min(int(st.session_state["person_emp_length"]), max_emp)
        st.session_state["cb_person_cred_hist_length"] = min(
            int(st.session_state["cb_person_cred_hist_length"]), max_cred
        )

        with c1:
            if max_emp > 0:
                st.slider(
                    "Employment Length (Years)",
                    min_value=0,
                    max_value=max_emp,
                    step=1,
                    key="person_emp_length",
                    on_change=mark_custom_profile,
                )
            else:
                st.number_input(
                    "Employment Length (Years)",
                    min_value=0,
                    max_value=0,
                    step=1,
                    key="person_emp_length",
                    disabled=True,
                )
            st.selectbox(
                "Prior Default on File",
                options=["N", "Y"],
                format_func=lambda x: "N (No Prior Default)" if x == "N" else "Y (Default on File)",
                key="cb_person_default_on_file",
                on_change=mark_custom_profile,
            )

        with c2:
            st.number_input(
                "Annual Income ($)",
                min_value=15000,
                max_value=250000,
                step=1000,
                key="person_income",
                on_change=mark_custom_profile,
            )
            if max_cred > 2:
                st.slider(
                    "Credit History Length (Years)",
                    min_value=2,
                    max_value=max_cred,
                    step=1,
                    key="cb_person_cred_hist_length",
                    on_change=mark_custom_profile,
                )
            else:
                st.number_input(
                    "Credit History Length (Years — fixed at 2 for Age 20)",
                    min_value=2,
                    max_value=2,
                    step=1,
                    key="cb_person_cred_hist_length",
                    disabled=True,
                )
            st.selectbox(
                "Home Ownership",
                options=HOME_OWNERSHIP_OPTIONS,
                format_func=lambda x: f"{x} ({HOME_LABELS[x]})",
                key="person_home_ownership",
                on_change=mark_custom_profile,
            )

    with col_right:
        st.markdown("**Loan Details**")
        c3, c4 = st.columns(2)
        with c3:
            st.number_input(
                "Requested Loan Amount ($)",
                min_value=1000,
                max_value=35000,
                step=500,
                key="loan_amnt",
                on_change=mark_custom_profile,
            )
            st.selectbox(
                "Credit Risk Grade",
                options=list(GRADE_MAP.keys()),
                key="loan_grade",
                on_change=mark_custom_profile,
            )
        with c4:
            st.slider(
                "Interest Rate (%)",
                min_value=5.0,
                max_value=24.0,
                step=0.1,
                format="%.1f%%",
                key="loan_int_rate",
                on_change=mark_custom_profile,
            )
            st.selectbox(
                "Loan Purpose / Intent",
                options=LOAN_INTENT_OPTIONS,
                format_func=lambda x: f"{x} ({INTENT_LABELS[x]})",
                key="loan_intent",
                on_change=mark_custom_profile,
            )

        feature_df = build_feature_frame()
        lti_preview = float(feature_df["loan_percent_income"].iloc[0])
        burden_preview = float(feature_df["interest_burden"].iloc[0])
        cred_age_preview = float(feature_df["cred_hist_to_age"].iloc[0])
        st.markdown(
            f"""
            <div class="ratio-strip">
                <strong>Engineered Ratios:</strong>
                Loan-to-Income: <strong>{lti_preview:.1%}</strong> &nbsp;|&nbsp;
                Annual Interest Burden: <strong>{burden_preview:.2%}</strong> &nbsp;|&nbsp;
                Credit History / Age: <strong>{cred_age_preview:.2f}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Subtle training-bounds extrapolation notice
    extrap_reasons = []
    if int(st.session_state["person_age"]) > 50:
        extrap_reasons.append("Age > 50")
    if int(st.session_state["person_emp_length"]) > 17:
        extrap_reasons.append("Employment Length > 17 yrs")
    if int(st.session_state["person_income"]) < 22932 or int(st.session_state["person_income"]) > 225000:
        extrap_reasons.append("Income outside $22,932–$225,000")
    if extrap_reasons:
        st.info(
            "Model Extrapolation Note: "
            + ", ".join(extrap_reasons)
            + " falls outside the clipped training bounds (`Age <= 50`, `Emp <= 17 yrs`, `Income $22,932–$225,000`)."
        )

    prob = float(model.predict_proba(feature_df)[0, 1])
    loan_amnt = float(feature_df["loan_amnt"].iloc[0])
    income = float(feature_df["person_income"].iloc[0])
    rate = float(feature_df["loan_int_rate"].iloc[0])
    annual_interest = loan_amnt * (rate / 100.0)
    expected_loss = prob * loan_amnt * (lgd_pct / 100.0)

    rule_input = {
        "cb_person_default_on_file": st.session_state["cb_person_default_on_file"],
        "loan_grade": st.session_state["loan_grade"],
        "loan_percent_income": lti_preview,
        "loan_int_rate": rate,
    }
    decision = resolve_underwriting_decision(prob, rule_input, approve_cutoff, reject_cutoff)
    policy = decision["policy"]

    st.markdown(
        f"""
        <div class="decision-banner {decision['css_class']}">
            <div>
                <div class="decision-tag">Underwriting Routing Decision &bull; {decision['band']}</div>
                <div class="decision-main">{decision['tier']}</div>
                <div class="decision-action">{decision['action']}</div>
                <div class="decision-policy-note">{policy['reason']}</div>
            </div>
            <div class="decision-badges">
                <div class="decision-pill">Default Probability: {prob:.2%}</div>
                <div class="decision-pill {policy['pill_class']}">{policy['badge']}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    gauge_col, kpi_col = st.columns([1.05, 1.15], gap="large")
    with gauge_col:
        st.plotly_chart(
            create_risk_gauge(prob, decision["color"], approve_cutoff, reject_cutoff),
            width="stretch",
            config={"displayModeBar": False},
        )

    with kpi_col:
        k_top_l, k_top_r = st.columns(2)
        with k_top_l:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top-color: {decision['color']};">
                    <div class="kpi-label">Default Probability</div>
                    <div class="kpi-value">{prob:.2%}</div>
                    <div class="kpi-sub">Cutoffs: &lt;{approve_cutoff}% | {approve_cutoff}–{reject_cutoff}% | &gt;{reject_cutoff}%</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k_top_r:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top-color: {decision['color']};">
                    <div class="kpi-label">Expected Loss (EL)</div>
                    <div class="kpi-value">${expected_loss:,.2f}</div>
                    <div class="kpi-sub">{prob:.2%} PD &times; ${loan_amnt:,.0f} EAD &times; {lgd_pct}% LGD</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        k_bot_l, k_bot_r = st.columns(2)
        with k_bot_l:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Loan-to-Income Ratio</div>
                    <div class="kpi-value">{lti_preview:.1%}</div>
                    <div class="kpi-sub">${loan_amnt:,.0f} on ${income:,.0f} income</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k_bot_r:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Annual Interest Burden</div>
                    <div class="kpi-value">{burden_preview:.2%}</div>
                    <div class="kpi-sub">${annual_interest:,.0f}/yr at {rate:.1f}% APR</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Local SHAP Explainability (Grouped 13-feature attributions)
    st.markdown(
        '<div class="section-heading">Explainable AI (SHAP) Transparency &amp; Adverse Action Reasons</div>',
        unsafe_allow_html=True,
    )

    shap_exp = explainer(feature_df)
    shap_vals = np.asarray(shap_exp.values[0], dtype=float)
    grouped_shap_df = build_grouped_shap_df(
        shap_vals=shap_vals,
        feature_df=feature_df,
        home_ownership=st.session_state["person_home_ownership"],
        loan_intent=st.session_state["loan_intent"],
    )

    risk_drivers = (
        grouped_shap_df[grouped_shap_df["shap_value"] > 0]
        .sort_values("shap_value", ascending=False)
        .head(3)
    )
    protective_drivers = (
        grouped_shap_df[grouped_shap_df["shap_value"] < 0]
        .sort_values("shap_value", ascending=True)
        .head(2)
    )

    shap_col, summary_col = st.columns([1.3, 1], gap="large")
    with shap_col:
        st.plotly_chart(
            create_shap_bar_chart(grouped_shap_df),
            width="stretch",
            config={"displayModeBar": False},
        )

    with summary_col:
        risk_html = ""
        if risk_drivers.empty:
            risk_html = '<div class="ratio-strip">No significant risk-increasing factors identified.</div>'
        else:
            for _, r in risk_drivers.iterrows():
                risk_html += (
                    f'<div class="factor-item factor-item-risk">'
                    f'<span><strong>{r["label"]}</strong> ({r["display_value"]})</span>'
                    f'<span class="factor-impact">{r["shap_value"]:+.2f}</span>'
                    f"</div>"
                )

        safe_html = ""
        if protective_drivers.empty:
            safe_html = '<div class="ratio-strip">No material risk-reducing factors identified.</div>'
        else:
            for _, r in protective_drivers.iterrows():
                safe_html += (
                    f'<div class="factor-item factor-item-safe">'
                    f'<span><strong>{r["label"]}</strong> ({r["display_value"]})</span>'
                    f'<span class="factor-impact">{r["shap_value"]:+.2f}</span>'
                    f"</div>"
                )

        st.markdown(
            f"""
            <div class="adverse-card">
                <div class="adverse-title">{decision['summary_heading']}</div>
                <div class="adverse-subtitle">Aligned with RBI Fair Practices &amp; ECOA explainability principles (SHAP log-odds impact; source dataset denominated in USD)</div>
                <div class="factor-group-label factor-risk">Top 3 Risk-Increasing Factors</div>
                {risk_html}
                <div class="factor-group-label factor-safe">Top 2 Protective Factors</div>
                {safe_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

    current_profile = {
        "person_age": int(st.session_state["person_age"]),
        "person_income": int(st.session_state["person_income"]),
        "person_emp_length": int(st.session_state["person_emp_length"]),
        "person_home_ownership": st.session_state["person_home_ownership"],
        "cb_person_default_on_file": st.session_state["cb_person_default_on_file"],
        "cb_person_cred_hist_length": int(st.session_state["cb_person_cred_hist_length"]),
        "loan_amnt": int(st.session_state["loan_amnt"]),
        "loan_int_rate": float(st.session_state["loan_int_rate"]),
        "loan_grade": st.session_state["loan_grade"],
        "loan_intent": st.session_state["loan_intent"],
    }
    memo_text = build_credit_memo_text(
        profile=current_profile,
        feature_df=feature_df,
        prob=prob,
        expected_loss=expected_loss,
        lgd_pct=lgd_pct,
        approve_cutoff=approve_cutoff,
        reject_cutoff=reject_cutoff,
        decision=decision,
        risk_drivers=risk_drivers,
        protective_drivers=protective_drivers,
    )
    st.download_button(
        label="Download Credit Underwriting Memo (.txt)",
        data=memo_text,
        file_name="credit_underwriting_memo.txt",
        mime="text/plain",
        type="secondary",
    )


def render_batch_tab(model) -> None:
    """Render Tab 2: Batch Loan Scoring via CSV or Excel Upload."""
    st.markdown('<div class="section-heading">Batch Loan Scoring (CSV / Excel Upload)</div>', unsafe_allow_html=True)

    lgd_pct = int(st.session_state.get("lgd_pct", 60))
    approve_cutoff = int(st.session_state.get("approve_cutoff", 20))
    reject_cutoff = max(int(st.session_state.get("reject_cutoff", 50)), approve_cutoff + 5)

    st.caption(
        f"Active Underwriting Policy (configurable in Tab 1): LGD = {lgd_pct}% | "
        f"Auto-Approve < {approve_cutoff}% | Manual Review {approve_cutoff}–{reject_cutoff}% | "
        f"Auto-Reject > {reject_cutoff}% + Hard Policy Knockouts"
    )

    sample_df = build_sample_batch_df()
    t_col1, t_col2 = st.columns([1.2, 2.8], gap="large")
    with t_col1:
        st.download_button(
            label="Download Sample CSV Template",
            data=sample_df.to_csv(index=False),
            file_name="sample_loan_applications.csv",
            mime="text/csv",
            type="secondary",
            width="stretch",
        )
    with t_col2:
        pills_html = ", ".join(f'<span class="col-pill">{col}</span>' for col in REQUIRED_BATCH_COLUMNS)
        st.markdown(
            f'<div class="required-cols-box">'
            f"<strong>Required Columns:</strong> {pills_html} "
            f'(extra ID columns or <span class="col-pill">loan_status</span> are safely preserved).'
            f"</div>",
            unsafe_allow_html=True,
        )

    uploaded_file = st.file_uploader(
        "Upload Applicant Portfolio File (.csv, .xlsx, .xls)",
        type=["csv", "xlsx", "xls"],
        key="batch_file_uploader",
    )
    if uploaded_file is None:
        st.info("Download the sample CSV template above or upload your own loan portfolio file to score applicants in bulk.")
        return

    file_name = uploaded_file.name.lower()
    try:
        if file_name.endswith(".csv"):
            raw_df = pd.read_csv(uploaded_file)
        elif file_name.endswith(".xlsx"):
            raw_df = pd.read_excel(uploaded_file, engine="openpyxl")
        else:
            raw_df = pd.read_excel(uploaded_file)
    except Exception as exc:
        st.error(f"Could not read uploaded file `{uploaded_file.name}`: {exc}")
        return

    if raw_df.empty:
        st.warning("The uploaded file contains 0 rows.")
        return

    raw_df.columns = [str(col).strip() for col in raw_df.columns]
    missing_cols = [col for col in REQUIRED_BATCH_COLUMNS if col not in raw_df.columns]
    if missing_cols:
        st.error(
            "Uploaded file is missing required columns: " + ", ".join(f"`{col}`" for col in missing_cols)
        )
        return

    features_df, rule_meta = prepare_batch_features(raw_df)
    probs = model.predict_proba(features_df)[:, 1]

    decisions = []
    policy_checks = []
    expected_losses = []
    for prob_val, default_flag, grade_val, lti_val, rate_val, amnt_val in zip(
        probs,
        rule_meta["cb_person_default_on_file"],
        rule_meta["loan_grade"],
        rule_meta["loan_percent_income"],
        rule_meta["loan_int_rate"],
        rule_meta["loan_amnt"],
    ):
        res = resolve_underwriting_decision(
            float(prob_val),
            {
                "cb_person_default_on_file": default_flag,
                "loan_grade": grade_val,
                "loan_percent_income": float(lti_val),
                "loan_int_rate": float(rate_val),
            },
            approve_cutoff,
            reject_cutoff,
        )
        decisions.append(res["tier"])
        if res["policy"]["status"] == "passed":
            policy_checks.append("Passed")
        else:
            policy_checks.append(res["policy"]["reason"])
        expected_losses.append(round(float(prob_val) * float(amnt_val) * (lgd_pct / 100.0), 2))

    scored_df = raw_df.copy()
    scored_df["Default_Probability_%"] = np.round(probs * 100.0, 2)
    scored_df["Expected_Loss_$"] = expected_losses
    scored_df["Policy_Check"] = policy_checks
    scored_df["Underwriting_Decision"] = decisions
    scored_df["Predicted_Defaulter"] = np.where(
        scored_df["Underwriting_Decision"] == "AUTO-REJECT", "Yes", "No"
    )

    total_apps = len(scored_df)
    approve_cnt = int((scored_df["Underwriting_Decision"] == "AUTO-APPROVE").sum())
    review_cnt = int((scored_df["Underwriting_Decision"] == "MANUAL REVIEW").sum())
    reject_cnt = int((scored_df["Underwriting_Decision"] == "AUTO-REJECT").sum())
    total_el = float(scored_df["Expected_Loss_$"].sum())

    b1, b2, b3, b4 = st.columns(4)
    batch_kpis = [
        ("Total Applicants Scored", f"{total_apps:,}", "100.0% of uploaded batch", "#1E3A8A"),
        ("Auto-Approve", f"{approve_cnt:,}", f"{approve_cnt / total_apps:.1%} of portfolio", "#059669"),
        ("Manual Review", f"{review_cnt:,}", f"{review_cnt / total_apps:.1%} of portfolio", "#D97706"),
        ("Auto-Reject (Defaulters)", f"{reject_cnt:,}", f"{reject_cnt / total_apps:.1%} flagged high risk", "#DC2626"),
    ]
    for col, (label, val, sub, color) in zip([b1, b2, b3, b4], batch_kpis):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top-color: {color};">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        f"""
        <div class="el-highlight-card">
            <strong>Total Portfolio Expected Loss (EL):</strong>
            <span style="font-size: 1.18rem; font-weight: 800; color: #1E3A8A; margin-left: 0.4rem;">${total_el:,.2f}</span>
            <span style="color: #475569; margin-left: 0.6rem;">(Sum of PD &times; Loan Amount &times; {lgd_pct}% LGD across {total_apps:,} applications)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tier_counts_df = pd.DataFrame(
        [
            {"Decision": "AUTO-APPROVE", "Count": approve_cnt, "Share": approve_cnt / total_apps * 100, "Color": "#059669"},
            {"Decision": "MANUAL REVIEW", "Count": review_cnt, "Share": review_cnt / total_apps * 100, "Color": "#D97706"},
            {"Decision": "AUTO-REJECT", "Count": reject_cnt, "Share": reject_cnt / total_apps * 100, "Color": "#DC2626"},
        ]
    )
    st.plotly_chart(
        create_batch_tier_chart(tier_counts_df),
        width="stretch",
        config={"displayModeBar": False},
    )

    # Bonus validation strip when binary loan_status ground truth is present
    if "loan_status" in scored_df.columns:
        status_numeric = pd.to_numeric(scored_df["loan_status"], errors="coerce")
        valid_mask = status_numeric.notna() & status_numeric.isin([0, 1])
        if valid_mask.any():
            val_df = pd.DataFrame(
                {
                    "Tier": scored_df.loc[valid_mask, "Underwriting_Decision"],
                    "Actual": status_numeric.loc[valid_mask].astype(int),
                    "Pred_PD": scored_df.loc[valid_mask, "Default_Probability_%"],
                }
            )
            val_summary = (
                val_df.groupby("Tier")
                .agg(
                    Applicants=("Actual", "count"),
                    Actual_Defaults=("Actual", "sum"),
                    Actual_Default_Rate=("Actual", lambda s: s.mean() * 100.0),
                    Mean_Predicted_PD=("Pred_PD", "mean"),
                )
                .reindex(["AUTO-APPROVE", "MANUAL REVIEW", "AUTO-REJECT"])
                .dropna(how="all")
            )
            if not val_summary.empty:
                st.markdown('<div class="section-heading">Actual vs. Predicted Tier Validation</div>', unsafe_allow_html=True)
                val_display = pd.DataFrame(
                    {
                        "Predicted Tier": val_summary.index,
                        "Applicants": val_summary["Applicants"].astype(int).map(lambda v: f"{v:,}"),
                        "Actual Defaults": val_summary["Actual_Defaults"].astype(int).map(lambda v: f"{v:,}"),
                        "Actual Default Rate": val_summary["Actual_Default_Rate"].map(lambda v: f"{v:.2f}%"),
                        "Mean Predicted PD": val_summary["Mean_Predicted_PD"].map(lambda v: f"{v:.2f}%"),
                    }
                )
                st.dataframe(val_display, width="stretch", hide_index=True)

    st.markdown('<div class="section-heading">Scored Applications Explorer</div>', unsafe_allow_html=True)
    f_col1, f_col2 = st.columns([1.2, 2.8])
    with f_col1:
        selected_tier = st.selectbox(
            "Filter by Underwriting Decision",
            options=["All Applicants", "AUTO-REJECT", "MANUAL REVIEW", "AUTO-APPROVE"],
            key="batch_filter_tier",
        )
    if selected_tier == "All Applicants":
        filtered_df = scored_df
    else:
        filtered_df = scored_df[scored_df["Underwriting_Decision"] == selected_tier]

    st.dataframe(filtered_df, width="stretch", hide_index=True)
    st.download_button(
        label="Download Scored Results (CSV)",
        data=scored_df.to_csv(index=False),
        file_name="scored_loan_applications.csv",
        mime="text/csv",
        type="primary",
    )


def render_benchmarks_tab() -> None:
    """Render Tab 3: Verified Model Benchmarks and 3-Tier Portfolio Impact."""
    st.markdown(
        '<div class="section-heading">Verified Holdout Test Performance (6,484 Applicants | 32,416 Clean Records)</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    kpis = [
        ("ROC-AUC (Production)", "0.9447", "XGBoost (Class Weight)", "#1E3A8A"),
        ("Default Recall", "78.98%", "High-precision risk capture (81.45% Prec.)", "#1E3A8A"),
        ("Instant Automation", "73.49%", "52.28% Approve + 21.21% Reject", "#059669"),
        ("Auto-Approve Default Rate", "2.45%", "Down from 21.87% portfolio baseline", "#059669"),
    ]
    for col, (label, val, sub, color) in zip([k1, k2, k3, k4], kpis):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card" style="border-top-color: {color};">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-sub">{sub}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown(
        """
        <div class="el-highlight-card">
            <strong>Estimated NPA Loss Avoided (Illustrative Estimate):</strong>
            <span style="font-size: 1.15rem; font-weight: 800; color: #059669; margin-left: 0.4rem;">~$6.45M</span>
            <span style="color: #475569; margin-left: 0.5rem;">
                Estimated exposure protected on the holdout test set: <strong>1,120</strong> intercepted defaults &times;
                <strong>$9,594</strong> dataset mean loan amount &times; <strong>60%</strong> standard unsecured LGD.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    benchmark_df = pd.DataFrame(
        [
            {"Model": "XGBoost (Class Weight)", "ChartLabel": "XGBoost (Class Wt)", "ROC-AUC": 0.9447, "Recall": 78.98, "Precision": 81.45, "F1-Score": 0.8020},
            {"Model": "XGBoost (SMOTE)", "ChartLabel": "XGBoost (SMOTE)", "ROC-AUC": 0.9314, "Recall": 73.84, "Precision": 90.41, "F1-Score": 0.8129},
            {"Model": "Random Forest (SMOTE)", "ChartLabel": "Random Forest (SMOTE)", "ROC-AUC": 0.9258, "Recall": 73.98, "Precision": 83.45, "F1-Score": 0.7843},
            {"Model": "Logistic Regression (SMOTE)", "ChartLabel": "LogReg (SMOTE)", "ROC-AUC": 0.8395, "Recall": 65.30, "Precision": 55.85, "F1-Score": 0.6021},
        ]
    )

    st.markdown('<div class="section-heading">Model Comparison &amp; 3-Tier Portfolio Impact</div>', unsafe_allow_html=True)
    left_col, right_col = st.columns([1, 1], gap="medium")

    with left_col:
        fig_models = go.Figure()
        metrics_cfg = [
            ("ROC-AUC (%)", benchmark_df["ROC-AUC"] * 100, "#0F172A"),
            ("Recall (%)", benchmark_df["Recall"], "#2563EB"),
            ("Precision (%)", benchmark_df["Precision"], "#059669"),
            ("F1-Score (%)", benchmark_df["F1-Score"] * 100, "#64748B"),
        ]
        for metric_name, values, color in metrics_cfg:
            fig_models.add_trace(
                go.Bar(
                    name=metric_name,
                    x=benchmark_df["ChartLabel"],
                    y=values,
                    marker_color=color,
                    text=[f"{v:.2f}%" for v in values],
                    textposition="outside",
                    textangle=-90,
                    textfont={"size": 11, "color": "#0F172A"},
                    cliponaxis=False,
                )
            )
        fig_models.update_layout(
            title={
                "text": "Model Evaluation Metrics Comparison (Test Set)",
                "font": {"size": 14, "color": "#0F172A"},
                "x": 0.5,
                "xanchor": "center",
                "y": 0.96,
                "yanchor": "top",
            },
            barmode="group",
            bargap=0.22,
            bargroupgap=0.08,
            yaxis={
                "title": "Score (%)",
                "range": [0, 118],
                "gridcolor": "#F1F5F9",
                "tickfont": {"color": "#334155"},
                "title_font": {"color": "#0F172A"},
            },
            xaxis={
                "tickfont": {"color": "#0F172A", "size": 11},
                "tickangle": -15,
            },
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "center",
                "x": 0.5,
                "font": {"color": "#0F172A", "size": 11},
            },
            height=420,
            margin=dict(l=20, r=20, t=92, b=58),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font={"family": "Inter, Segoe UI, sans-serif", "color": "#0F172A"},
        )
        st.plotly_chart(fig_models, width="stretch", config={"displayModeBar": False})

        display_df = benchmark_df[["Model", "ROC-AUC", "Recall", "Precision", "F1-Score"]].copy()
        display_df["ROC-AUC"] = display_df["ROC-AUC"].map(lambda v: f"{v:.4f}")
        display_df["Recall"] = display_df["Recall"].map(lambda v: f"{v:.2f}%")
        display_df["Precision"] = display_df["Precision"].map(lambda v: f"{v:.2f}%")
        display_df["F1-Score"] = display_df["F1-Score"].map(lambda v: f"{v:.4f}")
        st.dataframe(display_df, width="stretch", hide_index=True)

    with right_col:
        tier_df = pd.DataFrame(
            [
                {
                    "Tier": "Auto-Approve (<20%)",
                    "Applicants": 3390,
                    "Share": 52.28,
                    "DefaultRate": 2.45,
                    "Defaults": 83,
                    "Color": "#059669",
                },
                {
                    "Tier": "Manual Review (20–50%)",
                    "Applicants": 1719,
                    "Share": 26.51,
                    "DefaultRate": 12.51,
                    "Defaults": 215,
                    "Color": "#D97706",
                },
                {
                    "Tier": "Auto-Reject (>50%)",
                    "Applicants": 1375,
                    "Share": 21.21,
                    "DefaultRate": 81.45,
                    "Defaults": 1120,
                    "Color": "#DC2626",
                },
            ]
        )

        fig_portfolio = go.Figure()
        fig_portfolio.add_trace(
            go.Bar(
                name="Portfolio Share (%)",
                x=tier_df["Tier"],
                y=tier_df["Share"],
                marker_color=tier_df["Color"],
                text=[f"{s:.2f}%<br>({n:,} apps)" for s, n in zip(tier_df["Share"], tier_df["Applicants"])],
                textposition="outside",
                textfont={"size": 11, "color": "#0F172A"},
                cliponaxis=False,
            )
        )
        fig_portfolio.add_trace(
            go.Bar(
                name="Actual Default Rate (%)",
                x=tier_df["Tier"],
                y=tier_df["DefaultRate"],
                marker_color="#0F172A",
                opacity=0.82,
                text=[f"{d:.2f}%<br>Default" for d in tier_df["DefaultRate"]],
                textposition="outside",
                textfont={"size": 11, "color": "#0F172A"},
                cliponaxis=False,
            )
        )
        fig_portfolio.update_layout(
            title={
                "text": "3-Tier Portfolio Routing: Share vs Actual Default Rate",
                "font": {"size": 14, "color": "#0F172A"},
                "x": 0.5,
                "xanchor": "center",
                "y": 0.96,
                "yanchor": "top",
            },
            barmode="group",
            bargap=0.25,
            bargroupgap=0.18,
            yaxis={
                "title": "Percentage (%)",
                "range": [0, 106],
                "gridcolor": "#F1F5F9",
                "tickfont": {"color": "#334155"},
                "title_font": {"color": "#0F172A"},
            },
            xaxis={"tickfont": {"color": "#0F172A", "size": 11}},
            legend={
                "orientation": "h",
                "yanchor": "bottom",
                "y": 1.02,
                "xanchor": "center",
                "x": 0.5,
                "font": {"color": "#0F172A", "size": 11},
            },
            height=420,
            margin=dict(l=20, r=20, t=92, b=58),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font={"family": "Inter, Segoe UI, sans-serif", "color": "#0F172A"},
        )
        st.plotly_chart(fig_portfolio, width="stretch", config={"displayModeBar": False})

        tier_display = pd.DataFrame(
            {
                "Tier": tier_df["Tier"],
                "Applicants": tier_df["Applicants"].map(lambda v: f"{v:,}"),
                "Share": tier_df["Share"].map(lambda v: f"{v:.2f}%"),
                "Defaults": ["83", "215", "1,120"],
                "Default Rate": tier_df["DefaultRate"].map(lambda v: f"{v:.2f}%"),
            }
        )
        st.dataframe(
            tier_display,
            width="stretch",
            hide_index=True,
            column_config={
                "Tier": st.column_config.TextColumn("Tier", width="medium"),
                "Applicants": st.column_config.TextColumn("Applicants", width="small"),
                "Share": st.column_config.TextColumn("Share", width="small"),
                "Defaults": st.column_config.TextColumn("Defaults", width="small"),
                "Default Rate": st.column_config.TextColumn("Default Rate", width="small"),
            },
        )
        st.caption("1,120 of 1,418 defaults intercepted by the Auto-Reject (>50%) tier on the 6,484-applicant test set.")

    st.markdown(
        """
        <div class="callout-card">
            <strong>Why XGBoost (Class Weight) Outperformed SMOTE on 78:22 Imbalance:</strong>
            On moderate class imbalance (78.13% non-default vs. 21.87% default), native <code>scale_pos_weight</code> (~3.57) keeps authentic empirical feature distributions intact—avoiding synthetic SMOTE boundary noise—and delivers superior risk ranking (<strong>0.9447 ROC-AUC</strong>, <strong>78.98% Recall</strong>) with strong monotonic risk separation across tiers (<strong>2.45%</strong> vs. <strong>12.51%</strong> vs. <strong>81.45%</strong> actual default rates). Because class weighting shifts raw probabilities conservatively upward, post-hoc calibration (Isotonic Regression or Platt Scaling) can be applied when strict regulatory PD calibration is required.
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_styles()
    init_session_state()

    model = load_model()
    explainer = load_explainer(model)

    render_header()

    tab_sim, tab_batch, tab_bench = st.tabs(
        [
            "Live Underwriting Simulator",
            "Batch Loan Scoring (CSV / Excel)",
            "Model Benchmarks & Business Impact",
        ]
    )
    with tab_sim:
        render_simulator_tab(model, explainer)
    with tab_batch:
        render_batch_tab(model)
    with tab_bench:
        render_benchmarks_tab()


if __name__ == "__main__":
    main()
