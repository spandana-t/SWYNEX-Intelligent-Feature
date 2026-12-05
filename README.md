# SWYNEX-Intelligent-Feature

**AI-Based Student Performance Prediction System** — SWYNEX Task 3

An end-to-end, beginner-friendly Machine Learning web application built with **Python**, **Scikit-learn**, and **Streamlit** that predicts student final examination marks, detects academic risk, and generates personalized study recommendations.

---

## Project Overview

Academic institutions and students often lack early, actionable visibility into final exam performance until it is too late to intervene. This project combines a trained regression model with rule-based academic risk analysis and an interactive multi-page Streamlit dashboard to turn study habits and continuous assessment scores into clear predictions and targeted study plans.

### Problem Statement
Manually tracking attendance, daily study hours, assignments, and internal test scores across students makes it difficult to spot struggling learners early or quantify how habit changes affect final outcomes.

### Objectives
- Predict a student's expected final examination marks (out of 100) using a trained Machine Learning model.
- Classify predicted performance into clear tiers (*Excellent*, *Good*, *Average*, *At Risk*).
- Detect academic risk (*Low*, *Medium*, *High*) with transparent, human-readable reasons.
- Provide personalized, input-driven study recommendations rather than generic messages.
- Enable subject-wise analysis, interactive What-if simulations, and side-by-side student comparisons.

---

## Intelligent Features

1. **Student Performance Prediction:** Predicts final exam marks (0–100) from 6 academic and behavioral inputs.
2. **Performance Classification:**
   - **Excellent:** 85–100
   - **Good:** 70–84
   - **Average:** 50–69
   - **At Risk:** Below 50
3. **Academic Risk Detection:** Evaluates attendance, study hours, prior marks, and predicted score to assign *Low Risk*, *Medium Risk*, or *High Risk* with specific reasons.
4. **Personalized Study Recommendations:** Generates prioritized recommendations directly from the student's actual inputs and weak subjects.
5. **Subject-wise Performance Analysis:** Analyzes marks across *Mathematics*, *Programming*, *Database Management*, *Computer Networks*, and *Artificial Intelligence*.
6. **What-if Analysis:** Interactive sliders for study hours and attendance that recompute live ML predictions and sensitivity curves.
7. **Student Performance Dashboard:** KPI metric cards and comparative charts benchmarking the student against dataset averages.
8. **Student Comparison:** Side-by-side comparison of two students using live ML predictions and grouped charts.

---

## Technologies Used

- **Python**
- **Pandas** & **NumPy** (data generation, validation, and manipulation)
- **Scikit-learn** (`LinearRegression`, `RandomForestRegressor`, `train_test_split`, regression metrics)
- **Joblib** (model serialization and loading)
- **Matplotlib** & **Seaborn** (charts, residual plots, and comparisons)
- **Streamlit** (multi-page interactive web dashboard)

---

## Dataset Description

> **Important Notice:** `data/student_data.csv` is a **synthetic dataset** (600 records) generated programmatically using logical academic relationships and realistic Gaussian variation. It does **not** contain real student records.

| Column | Description | Range |
| :--- | :--- | :--- |
| `study_hours` | Daily self-study hours | 0.5 – 10.0 hrs |
| `attendance` | Class attendance percentage | 35.0 – 100.0 % |
| `previous_marks` | Prior examination marks | 22.0 – 98.0 |
| `assignment_marks` | Coursework & assignment marks | 25.0 – 100.0 |
| `internal_marks` | Internal assessment marks | 20.0 – 100.0 |
| `extracurricular_hours` | Daily extracurricular hours | 0.0 – 5.0 hrs |
| `final_marks` | Target final examination marks | 0.0 – 100.0 |

---

## Machine Learning Workflow

1. **Data Generation & Validation:** `src/preprocessing.py` generates 600 logically correlated records and validates all user inputs.
2. **Train/Test Split:** 80% training (480 rows) / 20% testing (120 rows) using `random_state=42`.
3. **Model Comparison:** Trains both **Linear Regression** and **Random Forest Regressor** on the same split.
4. **Model Selection:** Evaluates both models on the test set using MAE, MSE, RMSE, and R² Score, then saves the better-performing model to `models/student_model.pkl` via Joblib.
5. **Inference & Evaluation:** `app.py` loads `models/student_model.pkl` for live predictions, What-if simulations, student comparisons, and dynamic test-set evaluation.

### Model Evaluation Metrics (Test Set)

| Model | MAE | MSE | RMSE | R² Score |
| :--- | :---: | :---: | :---: | :---: |
| Linear Regression | 2.6410 | 12.3982 | 3.5211 | 0.9164 |
| **Random Forest Regressor (Selected)** | **2.4845** | **10.6575** | **3.2646** | **0.9281** |

---

## Installation & How to Run

### 1. Clone the Repository
```bash
git clone https://github.com/<your-username>/SWYNEX-Intelligent-Feature.git
cd SWYNEX-Intelligent-Feature
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Generate Dataset & Train the Model
```bash
python train_model.py
```

### 4. Launch the Streamlit Application
```bash
streamlit run app.py
```

---

## Project Structure

```text
SWYNEX-Intelligent-Feature/
├── app.py                     # Multi-page Streamlit UI application
├── train_model.py             # Dataset generation, model comparison & saving
├── requirements.txt           # Project dependencies
├── README.md                  # Project documentation
├── .gitignore                 # Git ignore rules
├── data/
│   └── student_data.csv       # Synthetic dataset (600 records)
├── models/
│   └── student_model.pkl      # Saved best-performing ML model
├── src/
│   ├── __init__.py
│   ├── preprocessing.py       # Data generation, loading & input validation
│   ├── model.py               # Training, saving, loading & classification
│   ├── evaluation.py          # Metrics, residuals, test cases & limitations
│   └── recommendations.py     # Risk detection, recommendations & subject analysis
└── screenshots/               # Application screenshots folder
```

---

## Limitations

- **Synthetic Data:** Predictions reflect synthetic relationships rather than real institutional grading data.
- **Unmodeled Factors:** External factors such as exam anxiety, health issues, teaching quality, and exam difficulty are not captured.
- **Extrapolation Bounds:** Tree-based models cannot extrapolate beyond the target range observed during training.
- **Study Quality vs. Quantity:** The model tracks daily study hours, not the effectiveness or focus of study sessions.

> **Disclaimer:** Predicted scores are statistical estimates for academic support and are not guaranteed to be exact.

---

## Future Improvements

- Train on anonymized real-world institutional datasets with cross-validation.
- Add downloadable PDF/CSV student progress reports.
- Support batch CSV uploads for class-wide risk screening.
- Integrate SHAP values for per-student feature attribution.

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including `data/student_data.csv` and `models/student_model.pkl`) to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io/) and sign in with GitHub.
3. Click **New app**, select your `SWYNEX-Intelligent-Feature` repository, branch `main`, and main file path `app.py`.
4. Click **Deploy** — Streamlit Cloud will install `requirements.txt` and launch the app automatically.
