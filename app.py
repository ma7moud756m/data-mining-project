import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import os

# Set Streamlit page configuration
st.set_page_config(
    page_title="Diabetes Risk Prediction System",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for rich aesthetics and modern dark/light styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');

    html, body, [class*="css"]  {
        font-family: 'Outfit', sans-serif;
    }

    .main-title {
        font-size: 2.3rem;
        font-weight: 700;
        background: linear-gradient(135deg, #0284c7 0%, #2563eb 50%, #4f46e5 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        color: #64748b;
        font-size: 1.05rem;
        margin-bottom: 1.8rem;
    }

    .metric-card {
        background: linear-gradient(135deg, rgba(255, 255, 255, 0.05), rgba(255, 255, 255, 0.01));
        border: 1px solid rgba(226, 232, 240, 0.3);
        border-radius: 14px;
        padding: 1.2rem;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.05);
        backdrop-filter: blur(10px);
        text-align: center;
        transition: transform 0.2s ease;
    }

    .metric-card:hover {
        transform: translateY(-2px);
    }

    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        margin-top: 0.3rem;
    }

    .metric-label {
        font-size: 0.9rem;
        color: #64748b;
        font-weight: 500;
    }

    .risk-high {
        background: linear-gradient(135deg, #fef2f2 0%, #ffe4e6 100%);
        border: 1px solid #fecdd3;
        color: #991b1b;
        padding: 1.2rem;
        border-radius: 14px;
    }

    .risk-low {
        background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
        border: 1px solid #bbf7d0;
        color: #166534;
        padding: 1.2rem;
        border-radius: 14px;
    }

    .risk-mod {
        background: linear-gradient(135deg, #fffbeb 0%, #fef3c7 100%);
        border: 1px solid #fde68a;
        color: #92400e;
        padding: 1.2rem;
        border-radius: 14px;
    }

    .stButton>button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .stProgress > div > div > div > div {
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

# Available Model Artifacts
BASE_DIR = os.path.dirname(__file__)
MODEL_REGISTRY = {
    "Hard Voting Ensemble (voting_hard_model.pkl)": {
        "filename": "voting_hard_model.pkl",
        "short_name": "Hard Voting Ensemble",
        "description": "Hard-voting ensemble of Logistic Regression, Decision Tree, XGBoost, and CatBoost pipelines",
    },
    "XGBoost Pipeline (final_model.pkl)": {
        "filename": "final_model.pkl",
        "short_name": "XGBoost Pipeline",
        "description": "Standalone XGBoost classifier with median/mode imputation, scaling, and ordinal/one-hot encoding",
    },
}
DATASET_PATH = os.path.join(BASE_DIR, '../data/diabetes_dataset.csv')


@st.cache_resource
def load_model(model_filename):
    """Load a trained Diabetes ML model or ensemble pipeline from disk."""
    model_path = os.path.join(BASE_DIR, model_filename)
    try:
        loaded = joblib.load(model_path)
        return loaded, None
    except Exception as e:
        return None, str(e)


def extract_pipeline_details(sub_pipeline):
    """Extract preprocessor transformers, feature names, and importance weights from a Pipeline."""
    if sub_pipeline is None or not hasattr(sub_pipeline, "named_steps"):
        return None
    preproc = sub_pipeline.named_steps.get("preprocessor")
    clf = sub_pipeline.named_steps.get("classifier")
    transformer_info = []
    if preproc is not None and hasattr(preproc, "transformers_"):
        for name, trans, cols in preproc.transformers_:
            if name == "remainder":
                continue
            step_desc = (
                " -> ".join(type(step).__name__ for step in trans.named_steps.values())
                if hasattr(trans, "named_steps")
                else type(trans).__name__
            )
            transformer_info.append((name, len(cols), step_desc))
    encoded_count = len(preproc.get_feature_names_out()) if preproc is not None else None
    return {
        "classifier_name": type(clf).__name__ if clf is not None else "Unknown",
        "classifier": clf,
        "preprocessor": preproc,
        "transformer_info": transformer_info,
        "encoded_count": encoded_count,
    }


def get_model_summary(model_obj, model_filename):
    """Extract architecture metadata dynamically from either a Pipeline or VotingClassifier."""
    if model_obj is None:
        return None
    if hasattr(model_obj, "named_estimators_"):
        sub_summaries = {}
        for est_name, est in model_obj.named_estimators_.items():
            sub_summaries[est_name] = extract_pipeline_details(est)
        return {
            "kind": "voting",
            "model_file": model_filename,
            "classifier_name": f"VotingClassifier ({getattr(model_obj, 'voting', 'hard')})",
            "voting": getattr(model_obj, "voting", "hard"),
            "sub_summaries": sub_summaries,
        }
    details = extract_pipeline_details(model_obj)
    if details is None:
        return None
    return {
        "kind": "pipeline",
        "model_file": model_filename,
        **details,
    }


def predict_with_model(model_obj, input_df):
    """Run unified prediction across both Pipeline (with predict_proba) and Hard VotingClassifier."""
    preds = np.asarray(model_obj.predict(input_df), dtype=int)
    if hasattr(model_obj, "predict_proba"):
        probs = np.asarray(model_obj.predict_proba(input_df)[:, 1], dtype=float)
        return {
            "preds": preds,
            "probs": probs,
            "is_voting": False,
            "estimator_details": None,
            "positive_votes": None,
            "n_estimators": 1,
        }

    if hasattr(model_obj, "named_estimators_"):
        estimator_details = []
        prob_matrix = []
        vote_matrix = []
        for est_name, est in model_obj.named_estimators_.items():
            est_votes = np.asarray(est.predict(input_df), dtype=int)
            if hasattr(est, "predict_proba"):
                est_probs = np.asarray(est.predict_proba(input_df)[:, 1], dtype=float)
            else:
                est_probs = est_votes.astype(float)
            est_clf = est.named_steps.get("classifier", est) if hasattr(est, "named_steps") else est
            estimator_details.append({
                "key": est_name,
                "classifier": type(est_clf).__name__,
                "votes": est_votes,
                "probs": est_probs,
            })
            vote_matrix.append(est_votes)
            prob_matrix.append(est_probs)

        mean_probs = np.mean(np.vstack(prob_matrix), axis=0)
        positive_votes = np.sum(np.vstack(vote_matrix), axis=0).astype(int)
        return {
            "preds": preds,
            "probs": mean_probs,
            "is_voting": True,
            "estimator_details": estimator_details,
            "positive_votes": positive_votes,
            "n_estimators": len(estimator_details),
        }

    return {
        "preds": preds,
        "probs": preds.astype(float),
        "is_voting": False,
        "estimator_details": None,
        "positive_votes": None,
        "n_estimators": 1,
    }


# Sidebar Setup
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/hospital-2.png", width=70)
    st.markdown("### **Diabetes Diagnostic AI**")
    st.caption("Powered by Machine Learning Diagnostic Pipelines")
    st.markdown("---")

    st.markdown("#### **Diagnostic Model**")
    selected_model_label = st.selectbox(
        "Select Active Model",
        list(MODEL_REGISTRY.keys()),
        key="active_model_label",
    )
    selected_model_cfg = MODEL_REGISTRY[selected_model_label]
    pipeline, load_error = load_model(selected_model_cfg["filename"])
    pipeline_summary = get_model_summary(pipeline, selected_model_cfg["filename"])

    if pipeline is not None:
        st.success(f"✅ `{selected_model_cfg['filename']}` Loaded", icon="🎯")
    else:
        st.error(f"❌ Failed to load `{selected_model_cfg['filename']}`: {load_error}")

    st.markdown("#### **Navigation**")
    app_mode = st.radio(
        "Select Feature Mode",
        [
            "🩺 Single Patient Assessment",
            "📊 Batch Data Prediction (CSV/XLSX)",
            "📈 Model Analytics & Feature Importance",
            "ℹ️ Clinical Reference & Guide"
        ]
    )

    st.markdown("---")
    st.markdown("##### **Model Metadata**")
    if pipeline_summary is not None:
        st.caption(f"• Artifact: `{pipeline_summary['model_file']}`")
        st.caption(f"• Model: {pipeline_summary['classifier_name']}")
        if pipeline_summary["kind"] == "voting":
            est_names = ", ".join(
                info["classifier_name"] for info in pipeline_summary["sub_summaries"].values() if info
            )
            st.caption(f"• Estimators ({len(pipeline_summary['sub_summaries'])}): {est_names}")
            st.caption("• Expected Input Features: 28 Clinical & Lifestyle Variables")
        else:
            st.caption("• Preprocessor: ColumnTransformer (Imputers, Scaler, Ordinal + OneHot)")
            if pipeline_summary["encoded_count"] is not None:
                st.caption(f"• Transformed Features: {pipeline_summary['encoded_count']} (from 28 inputs)")
    else:
        st.caption("• Model not available")

# Feature Column Specifications
FEATURE_COLS = [
    'age', 'alcohol_consumption_per_week', 'physical_activity_minutes_per_week',
    'diet_score', 'sleep_hours_per_day', 'screen_time_hours_per_day',
    'family_history_diabetes', 'hypertension_history', 'cardiovascular_history',
    'bmi', 'waist_to_hip_ratio', 'systolic_bp', 'diastolic_bp', 'heart_rate',
    'cholesterol_total', 'hdl_cholesterol', 'ldl_cholesterol', 'triglycerides',
    'glucose_fasting', 'glucose_postprandial', 'insulin_level', 'hba1c',
    'gender', 'ethnicity', 'education_level', 'income_level',
    'employment_status', 'smoking_status'
]

HEALTHY_PRESET = {
    'age': 45,
    'gender': 'Female',
    'ethnicity': 'White',
    'education_level': 'Graduate',
    'income_level': 'Middle',
    'employment_status': 'Employed',
    'smoking_status': 'Never',
    'alcohol_consumption_per_week': 2.0,
    'physical_activity_minutes_per_week': 180,
    'diet_score': 7.0,
    'sleep_hours_per_day': 7.5,
    'screen_time_hours_per_day': 4.0,
    'family_history_diabetes': 'No',
    'hypertension_history': 'No',
    'cardiovascular_history': 'No',
    'bmi': 23.5,
    'waist_to_hip_ratio': 0.82,
    'systolic_bp': 118,
    'diastolic_bp': 76,
    'heart_rate': 70,
    'cholesterol_total': 180,
    'hdl_cholesterol': 58,
    'ldl_cholesterol': 98,
    'triglycerides': 110,
    'glucose_fasting': 92.0,
    'glucose_postprandial': 125.0,
    'insulin_level': 7.5,
    'hba1c': 5.2,
}

BORDERLINE_PRESET = {
    **HEALTHY_PRESET,
    'age': 73,
    'smoking_status': 'Former',
    'alcohol_consumption_per_week': 3.0,
    'physical_activity_minutes_per_week': 90,
    'diet_score': 5.5,
    'sleep_hours_per_day': 6.5,
    'screen_time_hours_per_day': 6.0,
    'family_history_diabetes': 'Yes',
    'bmi': 28.2,
    'waist_to_hip_ratio': 0.89,
    'systolic_bp': 132,
    'diastolic_bp': 84,
    'heart_rate': 76,
    'cholesterol_total': 212,
    'hdl_cholesterol': 44,
    'ldl_cholesterol': 132,
    'triglycerides': 175,
    'glucose_fasting': 114.0,
    'glucose_postprandial': 168.0,
    'insulin_level': 14.0,
    'hba1c': 6.1,
}

HIGH_RISK_PRESET = {
    **HEALTHY_PRESET,
    'age': 62,
    'gender': 'Male',
    'ethnicity': 'Hispanic',
    'family_history_diabetes': 'Yes',
    'hypertension_history': 'Yes',
    'cardiovascular_history': 'Yes',
    'bmi': 34.2,
    'waist_to_hip_ratio': 0.98,
    'systolic_bp': 148,
    'diastolic_bp': 92,
    'glucose_fasting': 155.0,
    'glucose_postprandial': 230.0,
    'insulin_level': 22.0,
    'hba1c': 8.2,
    'smoking_status': 'Current',
    'physical_activity_minutes_per_week': 30,
    'diet_score': 3.0,
    'triglycerides': 240,
    'hdl_cholesterol': 32,
}


def init_patient_form_state():
    """Initialize single-patient form widget state with healthy defaults."""
    for field, default_val in HEALTHY_PRESET.items():
        st.session_state.setdefault(f"patient_{field}", default_val)
    st.session_state.setdefault("assessment_history", [])
    st.session_state.setdefault("assessment_counter", 0)


def apply_patient_preset(preset, toast_msg):
    """Apply a patient preset dictionary directly to session state before rerun."""
    for field, val in preset.items():
        st.session_state[f"patient_{field}"] = val
    st.session_state["patient_preset_toast"] = toast_msg


def preset_to_model_row(preset):
    """Convert a UI preset dictionary into a model-ready 28-feature row."""
    row = dict(preset)
    for col in ('family_history_diabetes', 'hypertension_history', 'cardiovascular_history'):
        row[col] = 1 if row[col] == "Yes" else 0
    return {col: row[col] for col in FEATURE_COLS}


def classify_risk_tier(pred_proba):
    """Map predicted diabetes probability to risk tier label."""
    if pred_proba >= 0.70:
        return "High Risk"
    if pred_proba >= 0.30:
        return "Moderate Risk"
    return "Low Risk"


def build_clinical_alerts(patient):
    """Return clinical observation tuples (markdown_text, plain_text) for a patient."""
    alerts = []
    if patient['hba1c'] >= 6.5:
        alerts.append(("🔴 **HbA1c ≥ 6.5%**: Diabetic glycemic range.", f"HbA1c {patient['hba1c']:.1f}% (>= 6.5% diabetic range)"))
    elif patient['hba1c'] >= 5.7:
        alerts.append(("🟡 **HbA1c 5.7–6.4%**: Prediabetes glycemic range.", f"HbA1c {patient['hba1c']:.1f}% (5.7-6.4% prediabetes range)"))

    if patient['glucose_fasting'] >= 126:
        alerts.append(("🔴 **Fasting Glucose ≥ 126 mg/dL**: Elevated fasting glucose.", f"Fasting Glucose {patient['glucose_fasting']:.0f} mg/dL (>= 126 mg/dL)"))
    elif patient['glucose_fasting'] >= 100:
        alerts.append(("🟡 **Fasting Glucose 100–125 mg/dL**: Impaired fasting glucose.", f"Fasting Glucose {patient['glucose_fasting']:.0f} mg/dL (100-125 mg/dL)"))

    if patient['glucose_postprandial'] >= 200:
        alerts.append(("🔴 **Postprandial Glucose ≥ 200 mg/dL**: Diabetic post-meal elevation.", f"Postprandial Glucose {patient['glucose_postprandial']:.0f} mg/dL (>= 200 mg/dL)"))
    elif patient['glucose_postprandial'] >= 140:
        alerts.append(("🟡 **Postprandial Glucose 140–199 mg/dL**: Impaired glucose tolerance.", f"Postprandial Glucose {patient['glucose_postprandial']:.0f} mg/dL (140-199 mg/dL)"))

    if patient['bmi'] >= 30:
        alerts.append(("⚠️ **Obesity (BMI ≥ 30)**: Significant metabolic risk contributor.", f"BMI {patient['bmi']:.1f} kg/m^2 (Obesity >= 30)"))
    elif patient['bmi'] >= 25:
        alerts.append(("🟡 **Overweight (BMI 25.0–29.9)**: Moderate weight-related risk.", f"BMI {patient['bmi']:.1f} kg/m^2 (Overweight 25.0-29.9)"))

    if patient['systolic_bp'] >= 130 or patient['diastolic_bp'] >= 80:
        alerts.append(("⚠️ **Elevated Blood Pressure (≥ 130/80 mmHg)**: Cardiovascular co-factor.", f"BP {patient['systolic_bp']}/{patient['diastolic_bp']} mmHg (Elevated >= 130/80)"))

    if patient['triglycerides'] >= 200:
        alerts.append(("⚠️ **High Triglycerides (≥ 200 mg/dL)**: Dyslipidemia indicator.", f"Triglycerides {patient['triglycerides']} mg/dL (>= 200 mg/dL)"))

    if patient['hdl_cholesterol'] < 40:
        alerts.append(("⚠️ **Low HDL Cholesterol (< 40 mg/dL)**: Reduced protective lipid profile.", f"HDL Cholesterol {patient['hdl_cholesterol']} mg/dL (< 40 mg/dL)"))

    return alerts


def build_biomarker_comparison_chart(patient):
    """Build a normalized bar chart comparing patient biomarkers to clinical upper limits."""
    benchmarks = [
        ("HbA1c (%)", patient['hba1c'], 5.7, "%"),
        ("Fasting Glucose", patient['glucose_fasting'], 100.0, "mg/dL"),
        ("Postprandial Glucose", patient['glucose_postprandial'], 140.0, "mg/dL"),
        ("BMI", patient['bmi'], 25.0, "kg/m²"),
        ("Systolic BP", float(patient['systolic_bp']), 120.0, "mmHg"),
        ("Triglycerides", float(patient['triglycerides']), 150.0, "mg/dL"),
    ]
    rows = []
    for label, val, normal_limit, unit in benchmarks:
        pct_of_limit = (val / normal_limit) * 100.0
        status = "Normal" if pct_of_limit <= 100.0 else ("Elevated" if pct_of_limit <= 125.0 else "High")
        rows.append({
            "Biomarker": label,
            "Pct of Healthy Limit (%)": round(pct_of_limit, 1),
            "Patient Value": f"{val:.1f} {unit}",
            "Healthy Upper Limit": f"< {normal_limit:.1f} {unit}",
            "Status": status,
        })
    df_bench = pd.DataFrame(rows)
    fig = px.bar(
        df_bench,
        x="Pct of Healthy Limit (%)",
        y="Biomarker",
        orientation="h",
        color="Status",
        color_discrete_map={"Normal": "#22c55e", "Elevated": "#f59e0b", "High": "#ef4444"},
        hover_data=["Patient Value", "Healthy Upper Limit"],
        title="Patient Biomarkers vs. Healthy Clinical Upper Limit (100% = Threshold)",
    )
    fig.add_vline(x=100, line_dash="dash", line_color="#475569", annotation_text="Normal Limit (100%)")
    fig.update_layout(height=340, margin=dict(l=10, r=20, t=45, b=20), yaxis=dict(autorange="reversed"))
    return fig


def build_patient_report_text(patient, pred_proba, pred_class, timestamp, model_filename):
    """Generate a plain-text clinical diagnostic summary for download."""
    tier = classify_risk_tier(pred_proba)
    alerts = build_clinical_alerts(patient)
    alert_lines = "\n".join(f"  - {plain}" for _, plain in alerts) if alerts else "  - All evaluated biomarkers within healthy limits."
    return (
        "DIABETES DIAGNOSTIC AI - PATIENT RISK REPORT\n"
        f"Generated: {timestamp}\n"
        f"Model Artifact: {model_filename}\n"
        "==================================================\n"
        f"Predicted Risk Category : {tier}\n"
        f"Predicted Class         : {'Positive (1)' if pred_class == 1 else 'Negative (0)'}\n"
        f"Diabetes Probability    : {pred_proba * 100:.1f}%\n"
        "\nKEY CLINICAL BIOMARKERS\n"
        f"  Age / Gender          : {patient['age']} yrs / {patient['gender']}\n"
        f"  BMI / Waist-to-Hip    : {patient['bmi']:.1f} kg/m^2 / {patient['waist_to_hip_ratio']:.2f}\n"
        f"  Blood Pressure        : {patient['systolic_bp']}/{patient['diastolic_bp']} mmHg\n"
        f"  Fasting Glucose       : {patient['glucose_fasting']:.0f} mg/dL\n"
        f"  Postprandial Glucose  : {patient['glucose_postprandial']:.0f} mg/dL\n"
        f"  HbA1c                 : {patient['hba1c']:.1f}%\n"
        f"  Insulin               : {patient['insulin_level']:.1f} uU/mL\n"
        f"  HDL / LDL / Triglyc.  : {patient['hdl_cholesterol']} / {patient['ldl_cholesterol']} / {patient['triglycerides']} mg/dL\n"
        "\nCLINICAL OBSERVATIONS\n"
        f"{alert_lines}\n"
    )


def format_feature_name(raw_name):
    """Clean scikit-learn ColumnTransformer feature prefixes for display."""
    for prefix in ("num__", "binary__", "ordinal__", "nominal__"):
        if raw_name.startswith(prefix):
            return raw_name[len(prefix):]
    return raw_name

# ----------------------------------------------------
# PAGE 1: SINGLE PATIENT ASSESSMENT
# ----------------------------------------------------
if app_mode == "🩺 Single Patient Assessment":
    st.markdown('<p class="main-title">Single Patient Risk Assessment</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Enter patient clinical metrics, lifestyle parameters, and laboratory test results for instant AI risk prediction.</p>', unsafe_allow_html=True)

    if pipeline is None:
        st.error(f"Model file missing or corrupted. Please check `{selected_model_cfg['filename']}`.")
        st.stop()

    init_patient_form_state()

    if st.session_state.get("patient_preset_toast"):
        toast_text, toast_icon = st.session_state.pop("patient_preset_toast")
        st.toast(toast_text, icon=toast_icon)

    # Preset Patient Profiles
    col_p1, col_p2, col_p3, col_p4 = st.columns([1, 1, 1, 1])
    with col_p1:
        st.button(
            "🟢 Load Healthy Patient",
            width="stretch",
            on_click=apply_patient_preset,
            args=(HEALTHY_PRESET, ("Loaded Healthy Patient Preset Defaults", "🟢")),
        )
    with col_p2:
        st.button(
            "🟡 Load Prediabetic Profile",
            width="stretch",
            on_click=apply_patient_preset,
            args=(BORDERLINE_PRESET, ("Loaded Prediabetic Patient Preset Defaults", "🟡")),
        )
    with col_p3:
        st.button(
            "🔴 Load High-Risk Patient",
            width="stretch",
            on_click=apply_patient_preset,
            args=(HIGH_RISK_PRESET, ("Loaded High-Risk Patient Preset Defaults", "🔴")),
        )

    with st.form("patient_form"):
        st.markdown("### 📋 Patient Intake Form")

        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("#### **1. Demographics & Lifestyle**")
            age = st.slider("Age (Years)", 18, 90, key="patient_age")
            gender = st.selectbox("Gender", ["Female", "Male"], key="patient_gender")
            ethnicity = st.selectbox("Ethnicity", ["White", "Black", "Hispanic", "Asian", "Other"], key="patient_ethnicity")
            education_level = st.selectbox("Education Level", ["Highschool", "Graduate", "Postgraduate", "No formal"], key="patient_education_level")
            income_level = st.selectbox("Income Level", ["Low", "Lower-Middle", "Middle", "Upper-Middle", "High"], key="patient_income_level")
            employment_status = st.selectbox("Employment Status", ["Employed", "Unemployed", "Retired", "Student"], key="patient_employment_status")
            smoking_status = st.selectbox("Smoking Status", ["Never", "Former", "Current"], key="patient_smoking_status")
            alcohol_consumption_per_week = st.slider("Alcohol Drinks / Week", 0.0, 10.0, step=0.5, key="patient_alcohol_consumption_per_week")
            physical_activity_minutes_per_week = st.slider("Physical Activity (mins/wk)", 0, 800, step=10, key="patient_physical_activity_minutes_per_week")
            diet_score = st.slider("Diet Quality Score (0-10)", 0.0, 10.0, step=0.5, key="patient_diet_score")
            sleep_hours_per_day = st.slider("Sleep Hours / Day", 3.0, 10.0, step=0.5, key="patient_sleep_hours_per_day")
            screen_time_hours_per_day = st.slider("Screen Time Hours / Day", 0.5, 16.0, step=0.5, key="patient_screen_time_hours_per_day")

        with c2:
            st.markdown("#### **2. Medical History & Vitals**")
            fam_hist = st.radio("Family History of Diabetes?", ["No", "Yes"], horizontal=True, key="patient_family_history_diabetes")
            hyp_hist = st.radio("Hypertension History?", ["No", "Yes"], horizontal=True, key="patient_hypertension_history")
            cardio_hist = st.radio("Cardiovascular Disease History?", ["No", "Yes"], horizontal=True, key="patient_cardiovascular_history")

            bmi = st.number_input("BMI (kg/m²)", 15.0, 45.0, step=0.1, key="patient_bmi")
            waist_to_hip_ratio = st.number_input("Waist-to-Hip Ratio", 0.65, 1.10, step=0.01, key="patient_waist_to_hip_ratio")
            systolic_bp = st.number_input("Systolic Blood Pressure (mmHg)", 80, 180, key="patient_systolic_bp")
            diastolic_bp = st.number_input("Diastolic Blood Pressure (mmHg)", 50, 110, key="patient_diastolic_bp")
            heart_rate = st.number_input("Heart Rate (BPM)", 40, 110, key="patient_heart_rate")

        with c3:
            st.markdown("#### **3. Clinical Lab Biomarkers**")
            glucose_fasting = st.number_input("Fasting Glucose (mg/dL)", 60.0, 200.0, step=1.0, key="patient_glucose_fasting")
            glucose_postprandial = st.number_input("Postprandial Glucose (mg/dL)", 70.0, 300.0, step=1.0, key="patient_glucose_postprandial")
            hba1c = st.number_input("HbA1c Level (%)", 4.0, 10.0, step=0.1, key="patient_hba1c")
            insulin_level = st.number_input("Insulin Level (µU/mL)", 2.0, 35.0, step=0.1, key="patient_insulin_level")
            cholesterol_total = st.number_input("Total Cholesterol (mg/dL)", 100, 320, key="patient_cholesterol_total")
            hdl_cholesterol = st.number_input("HDL Cholesterol (mg/dL)", 20, 100, key="patient_hdl_cholesterol")
            ldl_cholesterol = st.number_input("LDL Cholesterol (mg/dL)", 50, 270, key="patient_ldl_cholesterol")
            triglycerides = st.number_input("Triglycerides (mg/dL)", 30, 350, key="patient_triglycerides")

        submitted = st.form_submit_button("🚀 Run AI Risk Diagnostic", width="stretch")

    if submitted:
        input_data = {
            'age': age,
            'alcohol_consumption_per_week': alcohol_consumption_per_week,
            'physical_activity_minutes_per_week': physical_activity_minutes_per_week,
            'diet_score': diet_score,
            'sleep_hours_per_day': sleep_hours_per_day,
            'screen_time_hours_per_day': screen_time_hours_per_day,
            'family_history_diabetes': 1 if fam_hist == "Yes" else 0,
            'hypertension_history': 1 if hyp_hist == "Yes" else 0,
            'cardiovascular_history': 1 if cardio_hist == "Yes" else 0,
            'bmi': bmi,
            'waist_to_hip_ratio': waist_to_hip_ratio,
            'systolic_bp': systolic_bp,
            'diastolic_bp': diastolic_bp,
            'heart_rate': heart_rate,
            'cholesterol_total': cholesterol_total,
            'hdl_cholesterol': hdl_cholesterol,
            'ldl_cholesterol': ldl_cholesterol,
            'triglycerides': triglycerides,
            'glucose_fasting': glucose_fasting,
            'glucose_postprandial': glucose_postprandial,
            'insulin_level': insulin_level,
            'hba1c': hba1c,
            'gender': gender,
            'ethnicity': ethnicity,
            'education_level': education_level,
            'income_level': income_level,
            'employment_status': employment_status,
            'smoking_status': smoking_status
        }

        input_df = pd.DataFrame([input_data])
        pred_out = predict_with_model(pipeline, input_df)
        pred_class = int(pred_out["preds"][0])
        pred_proba = float(pred_out["probs"][0])
        is_voting = pred_out["is_voting"]
        positive_votes = int(pred_out["positive_votes"][0]) if is_voting else None
        n_estimators = pred_out["n_estimators"]
        estimator_rows = (
            [
                {
                    "Estimator": item["key"],
                    "Classifier": item["classifier"],
                    "Vote": "Positive (1)" if int(item["votes"][0]) == 1 else "Negative (0)",
                    "Probability (%)": round(float(item["probs"][0]) * 100, 1),
                }
                for item in pred_out["estimator_details"]
            ]
            if is_voting
            else None
        )
        assessed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        st.session_state["assessment_counter"] += 1
        assessment_id = st.session_state["assessment_counter"]
        st.session_state["last_assessment"] = {
            "id": assessment_id,
            "timestamp": assessed_at,
            "model_label": selected_model_cfg["short_name"],
            "model_file": selected_model_cfg["filename"],
            "input_data": input_data,
            "pred_class": pred_class,
            "pred_proba": pred_proba,
            "is_voting": is_voting,
            "positive_votes": positive_votes,
            "n_estimators": n_estimators,
            "estimator_rows": estimator_rows,
        }
        st.session_state["assessment_history"].insert(0, {
            "Run #": assessment_id,
            "Timestamp": assessed_at,
            "Model": selected_model_cfg["short_name"],
            "Decision": "Positive (1)" if pred_class == 1 else "Negative (0)",
            "Risk Category": classify_risk_tier(pred_proba),
            "Score (%)": round(pred_proba * 100, 1),
            "HbA1c (%)": hba1c,
            "Fasting Glucose": glucose_fasting,
            "BMI": bmi,
            "Age": age,
        })

    if "last_assessment" in st.session_state:
        last_res = st.session_state["last_assessment"]
        patient = last_res["input_data"]
        pred_class = last_res["pred_class"]
        pred_proba = last_res["pred_proba"]
        assessment_id = last_res["id"]
        is_voting = last_res.get("is_voting", False)
        positive_votes = last_res.get("positive_votes")
        n_estimators = last_res.get("n_estimators", 1)
        estimator_rows = last_res.get("estimator_rows")

        st.markdown("---")
        st.markdown(f"### 📊 Diagnostic Results · `{last_res.get('model_file', selected_model_cfg['filename'])}`")

        res_col1, res_col2 = st.columns([1, 1])

        with res_col1:
            risk_pct = round(pred_proba * 100, 1)
            score_label = "Mean Ensemble Confidence" if is_voting else "Probability of Diabetes"
            vote_summary_html = (
                f"<p style='margin-bottom:0.4rem;'><strong>Hard Vote Consensus:</strong> {positive_votes} / {n_estimators} models voted Positive</p>"
                if is_voting
                else ""
            )

            if pred_class == 1 or pred_proba >= 0.70:
                st.markdown(f"""
                <div class="risk-high">
                    <h2>⚠️ HIGH RISK DETECTED</h2>
                    <p style="font-size:1.2rem; font-weight:600;">{score_label}: {risk_pct}%</p>
                    {vote_summary_html}
                    <p>The classifier predicts high likelihood of Type-2 Diabetes based on elevated biomarkers and risk factors.</p>
                </div>
                """, unsafe_allow_html=True)
            elif pred_proba >= 0.30 or (is_voting and positive_votes >= 1):
                st.markdown(f"""
                <div class="risk-mod">
                    <h2>⚡ MODERATE RISK (BORDERLINE / SPLIT INDICATORS)</h2>
                    <p style="font-size:1.2rem; font-weight:600;">{score_label}: {risk_pct}%</p>
                    {vote_summary_html}
                    <p>The patient exhibits borderline or split-model risk indicators. Lifestyle modifications and monitoring are advised.</p>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="risk-low">
                    <h2>✅ LOW RISK DETECTED</h2>
                    <p style="font-size:1.2rem; font-weight:600;">{score_label}: {risk_pct}%</p>
                    {vote_summary_html}
                    <p>The patient's clinical markers are within low-risk ranges according to the model.</p>
                </div>
                """, unsafe_allow_html=True)

            if is_voting and estimator_rows:
                st.markdown("#### **Ensemble Estimator Votes**")
                st.dataframe(pd.DataFrame(estimator_rows), width="stretch", hide_index=True)

            # Key clinical alerts
            st.markdown("#### **Key Diagnostic Observations**")
            alerts = build_clinical_alerts(patient)

            if alerts:
                for alt_md, _ in alerts:
                    st.markdown(alt_md)
            else:
                st.markdown("🟢 All primary glycemic and metabolic markers are within healthy reference limits.")

        with res_col2:
            # Gauge Chart
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=pred_proba * 100,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Mean Ensemble Score (%)" if is_voting else "Diabetes Risk Score (%)", 'font': {'size': 20, 'color': "#1e293b"}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "#475569"},
                    'bar': {'color': "#2563eb"},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "#cbd5e1",
                    'steps': [
                        {'range': [0, 30], 'color': "#dcfce7"},
                        {'range': [30, 70], 'color': "#fef3c7"},
                        {'range': [70, 100], 'color': "#fee2e2"}
                    ],
                    'threshold': {
                        'line': {'color': "#dc2626", 'width': 4},
                        'thickness': 0.75,
                        'value': pred_proba * 100
                    }
                }
            ))
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_gauge, width="stretch")

        # KPI Cards for Primary Biomarkers
        with st.container(horizontal=True):
            st.metric(
                "HbA1c Level",
                f"{patient['hba1c']:.1f}%",
                f"{patient['hba1c'] - 5.7:+.1f}% vs 5.7% limit",
                delta_color="inverse",
                border=True,
            )
            st.metric(
                "Fasting Glucose",
                f"{patient['glucose_fasting']:.0f} mg/dL",
                f"{patient['glucose_fasting'] - 100:+.0f} vs 100 mg/dL",
                delta_color="inverse",
                border=True,
            )
            st.metric(
                "Postprandial Glucose",
                f"{patient['glucose_postprandial']:.0f} mg/dL",
                f"{patient['glucose_postprandial'] - 140:+.0f} vs 140 mg/dL",
                delta_color="inverse",
                border=True,
            )
            st.metric(
                "BMI",
                f"{patient['bmi']:.1f} kg/m²",
                f"{patient['bmi'] - 25.0:+.1f} vs 25.0 limit",
                delta_color="inverse",
                border=True,
            )

        tab_clinical, tab_sim, tab_compare, tab_history = st.tabs([
            "🩺 Biomarker Breakdown & Report",
            "🧪 What-If Risk Simulator",
            "⚖️ Model Comparison",
            "🕒 Session Assessment History",
        ])

        with tab_clinical:
            st.plotly_chart(build_biomarker_comparison_chart(patient), width="stretch")
            dl_col1, dl_col2 = st.columns(2)
            with dl_col1:
                report_txt = build_patient_report_text(
                    patient,
                    pred_proba,
                    pred_class,
                    last_res["timestamp"],
                    last_res.get("model_file", selected_model_cfg["filename"]),
                )
                st.download_button(
                    label="📄 Download Clinical Summary (.txt)",
                    data=report_txt.encode("utf-8"),
                    file_name=f"patient_risk_report_{assessment_id}.txt",
                    mime="text/plain",
                    width="stretch",
                )
            with dl_col2:
                export_df = pd.DataFrame([{
                    **patient,
                    "Model_Artifact": last_res.get("model_file", selected_model_cfg["filename"]),
                    "Predicted_Class": pred_class,
                    "Diabetes_Risk_Probability": round(pred_proba * 100, 2),
                    "Risk_Category": classify_risk_tier(pred_proba),
                }])
                st.download_button(
                    label="📥 Download Patient Record (.csv)",
                    data=export_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"patient_assessment_{assessment_id}.csv",
                    mime="text/csv",
                    width="stretch",
                )

        with tab_sim:
            st.caption(f"Simulating live with active model `{selected_model_cfg['filename']}`. Adjust modifiable factors to see how risk changes.")
            sim_c1, sim_c2 = st.columns(2)
            with sim_c1:
                sim_hba1c = st.slider("Simulated HbA1c (%)", 4.0, 10.0, float(patient["hba1c"]), step=0.1, key=f"sim_hba1c_{assessment_id}")
                sim_fg = st.slider("Simulated Fasting Glucose (mg/dL)", 60.0, 200.0, float(patient["glucose_fasting"]), step=1.0, key=f"sim_fg_{assessment_id}")
                sim_ppg = st.slider("Simulated Postprandial Glucose (mg/dL)", 70.0, 300.0, float(patient["glucose_postprandial"]), step=1.0, key=f"sim_ppg_{assessment_id}")
            with sim_c2:
                sim_bmi = st.slider("Simulated BMI (kg/m²)", 15.0, 45.0, float(patient["bmi"]), step=0.1, key=f"sim_bmi_{assessment_id}")
                sim_act = st.slider("Simulated Physical Activity (mins/wk)", 0, 800, int(patient["physical_activity_minutes_per_week"]), step=10, key=f"sim_act_{assessment_id}")
                sim_diet = st.slider("Simulated Diet Quality Score (0-10)", 0.0, 10.0, float(patient["diet_score"]), step=0.5, key=f"sim_diet_{assessment_id}")

            sim_patient = {
                **patient,
                "hba1c": sim_hba1c,
                "glucose_fasting": sim_fg,
                "glucose_postprandial": sim_ppg,
                "bmi": sim_bmi,
                "physical_activity_minutes_per_week": sim_act,
                "diet_score": sim_diet,
            }
            sim_out = predict_with_model(pipeline, pd.DataFrame([sim_patient]))
            sim_class = int(sim_out["preds"][0])
            sim_proba = float(sim_out["probs"][0])
            sim_pct = round(sim_proba * 100, 1)
            delta_pct = round((sim_proba - pred_proba) * 100, 1)

            with st.container(horizontal=True):
                st.metric("Baseline Score", f"{risk_pct}%", classify_risk_tier(pred_proba), delta_color="off", border=True)
                st.metric("Simulated Score", f"{sim_pct}%", f"{delta_pct:+.1f}% vs baseline", delta_color="inverse", border=True)
                st.metric("Simulated Decision", "Positive (1)" if sim_class == 1 else "Negative (0)", border=True)

        with tab_compare:
            st.caption("Side-by-side comparison of both available models on the current patient profile.")
            patient_df = pd.DataFrame([patient])
            cmp_rows = []
            for label, cfg in MODEL_REGISTRY.items():
                cmp_model, cmp_err = load_model(cfg["filename"])
                if cmp_model is None:
                    cmp_rows.append({
                        "Model": cfg["short_name"],
                        "Artifact": cfg["filename"],
                        "Decision": f"Load Error: {cmp_err}",
                        "Risk Score (%)": None,
                        "Notes": "Unavailable",
                    })
                    continue
                cmp_out = predict_with_model(cmp_model, patient_df)
                c_pred = int(cmp_out["preds"][0])
                c_prob = round(float(cmp_out["probs"][0]) * 100, 1)
                c_note = (
                    f"{int(cmp_out['positive_votes'][0])}/{cmp_out['n_estimators']} votes Positive"
                    if cmp_out["is_voting"]
                    else "Direct predict_proba"
                )
                cmp_rows.append({
                    "Model": cfg["short_name"],
                    "Artifact": cfg["filename"],
                    "Decision": "Positive (1)" if c_pred == 1 else "Negative (0)",
                    "Risk Score (%)": c_prob,
                    "Notes": c_note,
                })
            st.dataframe(pd.DataFrame(cmp_rows), width="stretch", hide_index=True)

        with tab_history:
            history_df = pd.DataFrame(st.session_state["assessment_history"])
            st.dataframe(history_df, width="stretch", hide_index=True)
            if st.button("🗑️ Clear Session History"):
                st.session_state["assessment_history"] = []
                st.rerun()

# ----------------------------------------------------
# PAGE 2: BATCH DATA PREDICTION
# ----------------------------------------------------
elif app_mode == "📊 Batch Data Prediction (CSV/XLSX)":
    st.markdown('<p class="main-title">Batch File Diagnostic Processor</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Upload a CSV or Excel file containing patient records to compute automated risk scores for multiple patients simultaneously.</p>', unsafe_allow_html=True)

    if pipeline is None:
        st.error("Model unavailable.")
        st.stop()

    col_b1, col_b2 = st.columns([2, 1])

    with col_b1:
        uploaded_file = st.file_uploader("Upload Patient Dataset (.csv or .xlsx)", type=["csv", "xlsx"])

    with col_b2:
        st.markdown("#### **Quick Test & Template**")
        use_sample = st.button("📁 Load Server Sample Dataset (`diabetes_dataset.csv`)", width="stretch")
        template_df = pd.DataFrame([
            preset_to_model_row(HEALTHY_PRESET),
            preset_to_model_row(BORDERLINE_PRESET),
            preset_to_model_row(HIGH_RISK_PRESET),
        ])
        st.download_button(
            label="📄 Download 3-Row Sample CSV Template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="diabetes_batch_template.csv",
            mime="text/csv",
            width="stretch",
        )

    df_batch = None
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df_batch = pd.read_csv(uploaded_file)
            else:
                df_batch = pd.read_excel(uploaded_file)
            st.success(f"Successfully loaded {len(df_batch)} records from file: `{uploaded_file.name}`")
        except Exception as e:
            st.error(f"Error reading file: {e}")
    elif use_sample:
        if os.path.exists(DATASET_PATH):
            df_batch = pd.read_csv(DATASET_PATH)
            st.success(f"Loaded sample dataset containing {len(df_batch)} records.")
        else:
            st.error(f"Sample dataset file not found at `{DATASET_PATH}`.")

    if df_batch is not None:
        st.markdown("### 📋 Preview Input Data")
        st.dataframe(df_batch.head(5), width="stretch")

        missing_features = [col for col in FEATURE_COLS if col not in df_batch.columns]

        if missing_features:
            st.error(f"⚠️ Missing required columns in uploaded dataset: {missing_features}")
        else:
            if st.button("⚡ Run Pipeline Predictions for All Records", width="stretch"):
                with st.spinner(f"Processing records through {selected_model_cfg['short_name']}..."):
                    X_input = df_batch[FEATURE_COLS]
                    batch_out = predict_with_model(pipeline, X_input)
                    preds = batch_out["preds"]
                    probs = batch_out["probs"]

                    df_results = df_batch.copy()
                    df_results['Predicted_Class'] = preds
                    if batch_out["is_voting"]:
                        df_results['Positive_Votes'] = [
                            f"{int(v)}/{batch_out['n_estimators']}" for v in batch_out["positive_votes"]
                        ]
                    df_results['Diabetes_Risk_Probability'] = np.round(probs * 100, 2)
                    df_results['Risk_Category'] = pd.cut(
                        probs,
                        bins=[-0.01, 0.30, 0.70, 1.01],
                        labels=['Low Risk', 'Moderate Risk', 'High Risk']
                    )
                    st.session_state["batch_results"] = df_results

    if "batch_results" in st.session_state:
        df_results = st.session_state["batch_results"]
        preds = df_results['Predicted_Class'].to_numpy()
        probs = df_results['Diabetes_Risk_Probability'].to_numpy() / 100.0

        st.markdown("---")
        st.markdown("### 📈 Batch Analysis Executive Dashboard")

        # Metrics Summary
        m1, m2, m3, m4 = st.columns(4)
        total_n = len(df_results)
        high_n = int((preds == 1).sum())
        low_n = int((preds == 0).sum())
        avg_prob = float(np.mean(probs) * 100)

        with m1:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Total Patients</div><div class="metric-value" style="color:#2563eb;">{total_n:,}</div></div>', unsafe_allow_html=True)
        with m2:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Predicted Positive</div><div class="metric-value" style="color:#dc2626;">{high_n:,} ({round(high_n/total_n*100, 1)}%)</div></div>', unsafe_allow_html=True)
        with m3:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Predicted Negative</div><div class="metric-value" style="color:#16a34a;">{low_n:,} ({round(low_n/total_n*100, 1)}%)</div></div>', unsafe_allow_html=True)
        with m4:
            st.markdown(f'<div class="metric-card"><div class="metric-label">Mean Population Risk</div><div class="metric-value" style="color:#8b5cf6;">{round(avg_prob, 1)}%</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)

        # Charts
        ch1, ch2 = st.columns(2)
        with ch1:
            risk_counts = df_results['Risk_Category'].value_counts().reset_index()
            fig_pie = px.pie(
                risk_counts, values='count', names='Risk_Category',
                title='Population Risk Stratification Distribution',
                color='Risk_Category',
                color_discrete_map={'Low Risk': '#22c55e', 'Moderate Risk': '#f59e0b', 'High Risk': '#ef4444'}
            )
            st.plotly_chart(fig_pie, width="stretch")

        with ch2:
            fig_hist = px.histogram(
                df_results, x='Diabetes_Risk_Probability', nbins=30,
                title='Predicted Risk Score Density Distribution (%)',
                labels={'Diabetes_Risk_Probability': 'Risk Probability (%)'},
                color='Risk_Category',
                color_discrete_map={'Low Risk': '#22c55e', 'Moderate Risk': '#f59e0b', 'High Risk': '#ef4444'}
            )
            st.plotly_chart(fig_hist, width="stretch")

        # Scatter plot of key biomarkers
        fig_scatter = px.scatter(
            df_results,
            x='glucose_fasting',
            y='hba1c',
            color='Diabetes_Risk_Probability',
            size='bmi',
            hover_data=['age', 'gender', 'Risk_Category'],
            title='Fasting Glucose vs. HbA1c (Bubble Size = BMI)',
            color_continuous_scale='Reds'
        )
        st.plotly_chart(fig_scatter, width="stretch")

        # Interactive Risk Category Filter & Results Table
        st.markdown("### 💾 Detailed Prediction Results")
        selected_tiers = st.pills(
            "Filter by Risk Category",
            options=["Low Risk", "Moderate Risk", "High Risk"],
            default=["Low Risk", "Moderate Risk", "High Risk"],
            selection_mode="multi",
        )
        filtered_results = (
            df_results[df_results["Risk_Category"].isin(selected_tiers)]
            if selected_tiers
            else df_results.iloc[0:0]
        )
        st.caption(f"Showing {len(filtered_results):,} of {len(df_results):,} records")
        st.dataframe(filtered_results, width="stretch")

        csv = filtered_results.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Filtered Predictions CSV Report",
            data=csv,
            file_name=f"diabetes_predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            width="stretch"
        )

# ----------------------------------------------------
# PAGE 3: MODEL ANALYTICS & FEATURE IMPORTANCE
# ----------------------------------------------------
elif app_mode == "📈 Model Analytics & Feature Importance":
    st.markdown('<p class="main-title">Model Architecture & Feature Analytics</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Inspect feature importance weights, preprocessing transformers, and model parameters.</p>', unsafe_allow_html=True)

    if pipeline is not None and pipeline_summary is not None:
        try:
            if pipeline_summary["kind"] == "voting":
                st.markdown("#### **Ensemble Composition (`voting_hard_model.pkl`)**")
                est_keys = list(pipeline.named_estimators_.keys())
                overview_rows = []
                for est_key in est_keys:
                    sub_sum = pipeline_summary["sub_summaries"][est_key]
                    overview_rows.append({
                        "Estimator Key": est_key,
                        "Classifier": sub_sum["classifier_name"],
                        "Encoded Features": sub_sum["encoded_count"],
                    })
                st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True)

                selected_est_key = st.selectbox(
                    "Inspect Ensemble Estimator",
                    est_keys,
                    format_func=lambda k: f"{k} ({pipeline_summary['sub_summaries'][k]['classifier_name']})",
                )
                active_details = pipeline_summary["sub_summaries"][selected_est_key]
            else:
                active_details = pipeline_summary

            model = active_details["classifier"]
            preproc = active_details["preprocessor"]

            raw_feature_names = preproc.get_feature_names_out().tolist()
            clean_feature_names = [format_feature_name(name) for name in raw_feature_names]

            if hasattr(model, "feature_importances_"):
                raw_imp = np.asarray(model.feature_importances_, dtype=float)
                metric_title = "Importance"
            elif hasattr(model, "coef_"):
                raw_imp = np.abs(np.asarray(model.coef_[0], dtype=float))
                metric_title = "|Standardized Coef|"
            else:
                raw_imp = np.zeros(len(clean_feature_names), dtype=float)
                metric_title = "Score"

            total_imp = raw_imp.sum()
            norm_weights = (raw_imp / total_imp * 100.0) if total_imp > 0 else raw_imp

            df_imp = pd.DataFrame({
                'Feature': clean_feature_names,
                'Raw_Feature': raw_feature_names,
                metric_title: raw_imp,
                'Weight (%)': np.round(norm_weights, 2),
            }).sort_values(by=metric_title, ascending=True)

            col_a1, col_a2 = st.columns([3, 2])

            with col_a1:
                top_n = st.slider("Number of Top Features to Display", 5, len(df_imp), min(15, len(df_imp)))
                fig_imp = px.bar(
                    df_imp.tail(top_n),
                    x='Weight (%)',
                    y='Feature',
                    orientation='h',
                    title=f'Top {top_n} Features — {active_details["classifier_name"]}',
                    color='Weight (%)',
                    color_continuous_scale='Viridis',
                    hover_data=[metric_title],
                )
                fig_imp.update_layout(height=520)
                st.plotly_chart(fig_imp, width="stretch")

            with col_a2:
                st.markdown("#### **Pipeline Component Overview**")
                st.markdown(f"- **Artifact**: `{pipeline_summary['model_file']}`")
                st.markdown(f"- **Classifier**: `{active_details['classifier_name']}`")
                if hasattr(model, "max_depth") and model.max_depth is not None:
                    st.markdown(f"- **Max Depth**: `{model.max_depth}`")
                st.markdown(f"- **Encoded Feature Count**: `{len(df_imp)}`")

                st.markdown("#### **Preprocessing Transformers**")
                trans_df = pd.DataFrame(
                    active_details["transformer_info"],
                    columns=["Group", "Input Cols", "Pipeline Steps"],
                )
                st.dataframe(trans_df, width="stretch", hide_index=True)

                st.markdown("#### **Top 5 Predictive Biomarkers**")
                top5 = df_imp.tail(5).iloc[::-1]
                for _, row in top5.iterrows():
                    st.markdown(f"• **{row['Feature']}**: {row['Weight (%)']}% normalized weight")

            with st.expander("📋 View Full Feature Importance Table", icon=":material/table_chart:"):
                st.dataframe(
                    df_imp.iloc[::-1][['Feature', 'Weight (%)', metric_title]].reset_index(drop=True),
                    width="stretch",
                    hide_index=True,
                )

        except Exception as e:
            st.error(f"Error computing feature importances: {e}")

# ----------------------------------------------------
# PAGE 4: CLINICAL REFERENCE & GUIDE
# ----------------------------------------------------
elif app_mode == "ℹ️ Clinical Reference & Guide":
    st.markdown('<p class="main-title">Clinical Biomarker Reference Guide</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">Medical reference guidelines for glycemic control, lipid profiles, and risk thresholds.</p>', unsafe_allow_html=True)

    g1, g2 = st.columns(2)

    with g1:
        st.markdown("""
        ### 🩸 Glycemic Reference Ranges
        | Test Biomarker | Normal | Prediabetes | Diabetes Range |
        | :--- | :--- | :--- | :--- |
        | **Fasting Blood Glucose** | < 100 mg/dL | 100 – 125 mg/dL | ≥ 126 mg/dL |
        | **Postprandial Glucose** | < 140 mg/dL | 140 – 199 mg/dL | ≥ 200 mg/dL |
        | **HbA1c Level** | < 5.7 % | 5.7 – 6.4 % | ≥ 6.5 % |

        ### 🫀 Lipid & Cardiovascular Parameters
        | Biomarker | Ideal Target | High / Borderline |
        | :--- | :--- | :--- |
        | **Total Cholesterol** | < 200 mg/dL | ≥ 240 mg/dL |
        | **HDL (Good Cholesterol)** | > 50 mg/dL (M) / > 40 mg/dL (F) | < 40 mg/dL |
        | **LDL (Bad Cholesterol)** | < 100 mg/dL | ≥ 160 mg/dL |
        | **Triglycerides** | < 150 mg/dL | ≥ 200 mg/dL |
        """)

    with g2:
        st.markdown("""
        ### 🏋️ Body Composition & Pressure
        | Indicator | Healthy Range | Overweight / Stage 1 | Obese / Stage 2 |
        | :--- | :--- | :--- | :--- |
        | **BMI (kg/m²)** | 18.5 – 24.9 | 25.0 – 29.9 | ≥ 30.0 |
        | **Systolic BP** | < 120 mmHg | 120 – 129 mmHg | ≥ 130 mmHg |
        | **Diastolic BP** | < 80 mmHg | 80 – 89 mmHg | ≥ 90 mmHg |

        ### 💡 Guidelines for Batch Upload
        To ensure accurate predictions when uploading custom CSV files:
        1. Ensure column headers strictly match the 28 required field names.
        2. Ensure categorical variables use matching string encodings (e.g. `'Female'`, `'Male'`, `'Never'`, `'Former'`, `'Current'`).
        3. Do not leave missing values (`NaN`) in vital lab metrics.
        """)
