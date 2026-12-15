# 🩺 Diabetes Risk Prediction System

An interactive **Streamlit** web app that predicts the likelihood of diabetes from 28 clinical, lifestyle, and demographic features. It is built on top of machine-learning pipelines trained in a Jupyter notebook (EDA → preprocessing → model comparison → deployment).

> ⚠️ **Disclaimer:** This project is for educational and portfolio purposes only. It is **not** a medical device and must not be used for diagnosis or treatment decisions. Always consult a qualified healthcare professional.

---

## ✨ Features

The app has four modes, selectable from the sidebar:

| Mode | What it does |
| :--- | :--- |
| **🩺 Single Patient Assessment** | Fill in a patient intake form (or load a Healthy / Prediabetic / High-Risk preset) and get an instant risk score with a gauge chart, clinical alerts, and biomarker-vs-healthy-limit chart. |
| **📊 Batch Data Prediction** | Upload a `.csv` or `.xlsx` file of patients, score everyone at once, explore the dashboard (risk distribution, histogram, glucose vs. HbA1c scatter), filter by risk tier, and download the results. |
| **📈 Model Analytics & Feature Importance** | Inspect the active model: feature importances / coefficients, preprocessing transformers, and ensemble composition. |
| **ℹ️ Clinical Reference & Guide** | Reference tables for glycemic, lipid, BMI, and blood-pressure ranges, plus tips for preparing batch files. |

**Extras in Single Patient mode**

- 🧪 **What-If Simulator**: change HbA1c, glucose, BMI, activity, or diet and see how the risk score moves.
- ⚖️ **Model Comparison**: run both models side by side on the same patient.
- 🕒 **Session History**: every assessment in the current session is logged.
- 📄 **Downloads**: clinical summary (`.txt`) and patient record (`.csv`).

**Risk tiers** (based on predicted probability): **Low** < 30%, **Moderate** 30–70%, **High** ≥ 70%.

---

## 🤖 Models

Two trained scikit-learn-compatible artifacts are available in the app:

| File | Description |
| :--- | :--- |
| `voting_hard_model.pkl` | Hard-voting ensemble of Logistic Regression, Decision Tree, XGBoost, and CatBoost pipelines. |
| `final_model.pkl` | Standalone XGBoost pipeline (the model picked for deployment). |

All pipelines share the same preprocessing (`ColumnTransformer`):

- **Numeric**: median imputation → `StandardScaler`
- **Binary**: most-frequent imputation
- **Ordinal** (`education_level`, `income_level`): most-frequent imputation → `OrdinalEncoder`
- **Nominal** (`gender`, `ethnicity`, `employment_status`, `smoking_status`): most-frequent imputation → `OneHotEncoder`

### How they were built (see the notebook)

1. Exploratory data analysis grouped by personal info, lifestyle, medical history, body, vitals, lab tests, and diabetes markers.
2. Target: `diagnosed_diabetes`. The columns `diabetes_risk_score` and `diabetes_stage` were dropped to avoid target leakage.
3. Stratified 70/30 train/test split (`random_state=42`).
4. Hyperparameter tuning with `GridSearchCV` (scoring = **recall**) for Logistic Regression, KNN, Decision Tree, Random Forest, XGBoost, CatBoost, and Naive Bayes.
5. Ensembles: Stacking, Soft Voting, and Hard Voting, compared on accuracy, precision, recall, F1, and train/test gap.

---

## 📁 Project Structure

```
diabetes-risk-prediction/
├── app/
│   ├── app.py                  # Streamlit application
│   ├── voting_hard_model.pkl   # Hard-voting ensemble
│   └── final_model.pkl         # XGBoost pipeline
├── data/
│   └── diabetes_dataset.csv    # Dataset (used by the "Load Server Sample" button)
├── notebook/
│   └── notebook.ipynb          # EDA + model training
├── requirements.txt
└── README.md
```

> The app looks for the model files **next to `app.py`** and for the dataset at **`../data/diabetes_dataset.csv`**, so keep this layout.

---

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/ma7moud756m/<repo-name>.git
cd <repo-name>
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the app

```bash
streamlit run app/app.py
```

The app opens at **http://localhost:8501**.

> **Tip:** `.pkl` files are sensitive to library versions. If you see a loading error in the sidebar, install the same `scikit-learn`, `xgboost`, and `catboost` versions that were used to train the models (or re-run the notebook to regenerate the `.pkl` files).

---

## 📊 Batch File Format

Your CSV/Excel file must contain these **28 columns** (extra columns are ignored):

| Group | Columns |
| :--- | :--- |
| Demographics | `age`, `gender`, `ethnicity`, `education_level`, `income_level`, `employment_status` |
| Lifestyle | `smoking_status`, `alcohol_consumption_per_week`, `physical_activity_minutes_per_week`, `diet_score`, `sleep_hours_per_day`, `screen_time_hours_per_day` |
| Medical history | `family_history_diabetes`, `hypertension_history`, `cardiovascular_history` (0 / 1) |
| Body & vitals | `bmi`, `waist_to_hip_ratio`, `systolic_bp`, `diastolic_bp`, `heart_rate` |
| Lab tests | `cholesterol_total`, `hdl_cholesterol`, `ldl_cholesterol`, `triglycerides`, `glucose_fasting`, `glucose_postprandial`, `insulin_level`, `hba1c` |

**Accepted category values**

- `gender`: `Female`, `Male`
- `ethnicity`: `White`, `Black`, `Hispanic`, `Asian`, `Other`
- `education_level`: `No formal`, `Highschool`, `Graduate`, `Postgraduate`
- `income_level`: `Low`, `Lower-Middle`, `Middle`, `Upper-Middle`, `High`
- `employment_status`: `Employed`, `Unemployed`, `Retired`, `Student`
- `smoking_status`: `Never`, `Former`, `Current`

Not sure about the format? Use the **"Download 3-Row Sample CSV Template"** button inside the Batch mode.

---

## 🛠️ Tech Stack

Python · Streamlit · pandas · NumPy · scikit-learn · XGBoost · CatBoost · Plotly · joblib · imbalanced-learn (notebook only) · Matplotlib / Seaborn (notebook only)

---

## 👤 Author

**Mahmoud**, Computer Science (AI) student at Beni Suef National University
GitHub: [@ma7moud756m](https://github.com/ma7moud756m) · Portfolio: [mahmoud-hub.vercel.app](https://mahmoud-hub.vercel.app)
