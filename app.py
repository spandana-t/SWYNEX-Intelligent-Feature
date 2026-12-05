"""SWYNEX - AI-Based Student Performance Prediction System (Streamlit App)."""

from __future__ import annotations

from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.evaluation import (
    evaluate_saved_model_and_baseline,
    get_model_limitations,
    run_evaluation_test_cases,
)
from src.model import classify_performance, load_model, predict_final_marks
from src.preprocessing import (
    DATA_PATH,
    MODEL_PATH,
    SUBJECT_NAMES,
    load_dataset,
    validate_student_inputs,
    validate_subject_marks,
)
from src.recommendations import (
    analyze_subjects,
    detect_academic_risk,
    generate_recommendations,
)

# -----------------------------------------------------------------------------
# Page Configuration & Styling
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="SWYNEX | AI Student Performance Prediction",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid")

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #2563eb 60%, #0ea5e9 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.18);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.95rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
        opacity: 0.92;
    }
    .metric-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
        margin-bottom: 0.75rem;
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 600;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    .metric-value {
        font-size: 1.75rem;
        font-weight: 700;
        color: #0f172a;
        margin-top: 0.25rem;
    }
    .badge {
        display: inline-block;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        color: #ffffff;
    }
    .info-box {
        background-color: #f8fafc;
        border-left: 4px solid #2563eb;
        padding: 0.9rem 1.1rem;
        border-radius: 8px;
        margin-bottom: 0.75rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# -----------------------------------------------------------------------------
# Cached Resource Loaders with Safe Error Handling
# -----------------------------------------------------------------------------
@st.cache_resource
def get_trained_model() -> Any:
    return load_model(MODEL_PATH)


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return load_dataset(DATA_PATH)


def safe_load_resources() -> tuple[Optional[Any], Optional[pd.DataFrame], list[str]]:
    """Safely load both model and dataset, returning user-friendly errors if missing."""
    errors = []
    model = None
    df = None
    try:
        model = get_trained_model()
    except Exception as exc:
        errors.append(f"Model Load Error: {exc}")

    try:
        df = get_dataset()
    except Exception as exc:
        errors.append(f"Dataset Load Error: {exc}")

    return model, df, errors


def init_session_state(model: Optional[Any]) -> None:
    """Initialize session state with a default student profile and live prediction."""
    if "student_profile" not in st.session_state:
        st.session_state.student_profile = {
            "student_name": "Aarav Sharma",
            "study_hours": 4.5,
            "attendance": 84.0,
            "previous_marks": 74.0,
            "assignment_marks": 80.0,
            "internal_marks": 76.0,
            "extracurricular_hours": 1.5,
        }

    if "subject_marks" not in st.session_state:
        st.session_state.subject_marks = {
            "Mathematics": 78.0,
            "Programming": 86.0,
            "Database Management": 72.0,
            "Computer Networks": 58.0,
            "Artificial Intelligence": 81.0,
        }

    if "predicted_marks" not in st.session_state and model is not None:
        try:
            st.session_state.predicted_marks = predict_final_marks(
                model, st.session_state.student_profile
            )
        except Exception:
            st.session_state.predicted_marks = None


def render_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="main-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, subtext: str = "") -> None:
    sub_html = f"<div style='font-size:0.82rem;color:#475569;margin-top:0.2rem;'>{subtext}</div>" if subtext else ""
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Page 1: Home
# -----------------------------------------------------------------------------
def page_home(model: Optional[Any], df: Optional[pd.DataFrame]) -> None:
    render_header(
        "AI-Based Student Performance Prediction System",
        "SWYNEX Intelligent Feature — Predicting academic outcomes, detecting risk, and guiding student success.",
    )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_metric_card("Dataset Records", f"{len(df) if df is not None else 'N/A'}", "Synthetic student profiles")
    with col2:
        render_metric_card("Input Features", "6", "Study, Attendance & Marks")
    with col3:
        model_label = type(model).__name__ if model is not None else "Not Loaded"
        render_metric_card("Active ML Model", model_label, "Trained via Scikit-learn")
    with col4:
        avg_final = f"{df['final_marks'].mean():.1f}" if df is not None else "N/A"
        render_metric_card("Dataset Avg Score", avg_final, "Out of 100 marks")

    st.subheader("Intelligent Features Included")
    f_col1, f_col2 = st.columns(2)
    with f_col1:
        st.markdown(
            """
            - **1. Student Performance Prediction:** Predict final exam marks out of 100 using a trained ML regression model.
            - **2. Performance Classification:** Categorize scores into *Excellent* (85–100), *Good* (70–84), *Average* (50–69), or *At Risk* (<50).
            - **3. Academic Risk Detection:** Identify *Low*, *Medium*, or *High* risk students with transparent, human-readable reasons.
            - **4. Personalized Study Recommendations:** Actionable guidance tailored directly to the student's actual inputs.
            """
        )
    with f_col2:
        st.markdown(
            """
            - **5. Subject-wise Performance Analysis:** Visualize strong and weak subjects across 5 core courses.
            - **6. What-if Analysis:** Simulate how improving study hours and attendance changes predicted marks in real time.
            - **7. Student Performance Dashboard:** Unified KPI cards and comparative charts for quick review.
            - **8. Student Comparison:** Side-by-side comparison of two students using live ML predictions.
            """
        )

    st.info(
        "Use the **Sidebar Navigation** on the left to start with **Student Prediction**, explore the "
        "**Performance Dashboard**, test **What-if Analysis**, or inspect **Model Evaluation**."
    )


# -----------------------------------------------------------------------------
# Page 2: Student Prediction
# -----------------------------------------------------------------------------
def page_student_prediction(model: Optional[Any]) -> None:
    render_header(
        "Student Performance Prediction",
        "Enter student details to predict final examination marks, classify performance, detect risk, and get study advice.",
    )

    if model is None:
        st.error("Trained model is not available. Please run `python train_model.py` first.")
        return

    current = st.session_state.student_profile

    with st.form("prediction_form"):
        st.subheader("Student Academic Inputs")
        student_name = st.text_input("Student Name", value=current["student_name"], placeholder="e.g., Aarav Sharma")

        c1, c2, c3 = st.columns(3)
        with c1:
            study_hours = st.number_input(
                "Study Hours per Day", min_value=-5.0, max_value=24.0, value=float(current["study_hours"]), step=0.5
            )
            attendance = st.number_input(
                "Attendance Percentage (%)", min_value=-10.0, max_value=110.0, value=float(current["attendance"]), step=1.0
            )
        with c2:
            previous_marks = st.number_input(
                "Previous Examination Marks (0–100)", min_value=-10.0, max_value=110.0, value=float(current["previous_marks"]), step=1.0
            )
            assignment_marks = st.number_input(
                "Assignment Marks (0–100)", min_value=-10.0, max_value=110.0, value=float(current["assignment_marks"]), step=1.0
            )
        with c3:
            internal_marks = st.number_input(
                "Internal Examination Marks (0–100)", min_value=-10.0, max_value=110.0, value=float(current["internal_marks"]), step=1.0
            )
            extracurricular_hours = st.number_input(
                "Extracurricular Hours per Day", min_value=-5.0, max_value=24.0, value=float(current["extracurricular_hours"]), step=0.5
            )

        submitted = st.form_submit_button("Predict Performance", type="primary", use_container_width=True)

    if submitted:
        is_valid, errors, cleaned = validate_student_inputs(
            student_name=student_name,
            study_hours=study_hours,
            attendance=attendance,
            previous_marks=previous_marks,
            assignment_marks=assignment_marks,
            internal_marks=internal_marks,
            extracurricular_hours=extracurricular_hours,
        )
        if not is_valid:
            for err in errors:
                st.error(err)
            return

        try:
            predicted = predict_final_marks(model, cleaned)
        except Exception as exc:
            st.error(f"Unable to generate prediction: {exc}")
            return

        st.session_state.student_profile = cleaned
        st.session_state.predicted_marks = predicted
        st.success(f"Prediction generated successfully for **{cleaned['student_name']}**!")

    # Display latest prediction if available
    predicted_marks = st.session_state.get("predicted_marks")
    profile = st.session_state.student_profile
    if predicted_marks is None:
        return

    category, cat_color = classify_performance(predicted_marks)
    risk_info = detect_academic_risk(
        study_hours=profile["study_hours"],
        attendance=profile["attendance"],
        previous_marks=profile["previous_marks"],
        predicted_marks=predicted_marks,
    )
    recs = generate_recommendations(
        student_data=profile,
        predicted_marks=predicted_marks,
        subject_marks=st.session_state.get("subject_marks"),
    )

    st.divider()
    st.subheader(f"Results for {profile['student_name']}")

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card("Predicted Final Marks", f"{predicted_marks:.2f} / 100", "ML model estimate")
    with m2:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Performance Classification</div>
                <div style="margin-top:0.55rem;">
                    <span class="badge" style="background-color:{cat_color}; font-size:1.05rem;">{category}</span>
                </div>
                <div style="font-size:0.82rem;color:#475569;margin-top:0.45rem;">
                    Excellent: 85+ | Good: 70–84 | Avg: 50–69 | Risk: &lt;50
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="metric-label">Academic Risk Level</div>
                <div style="margin-top:0.55rem;">
                    <span class="badge" style="background-color:{risk_info['color']}; font-size:1.05rem;">{risk_info['risk_level']}</span>
                </div>
                <div style="font-size:0.82rem;color:#475569;margin-top:0.45rem;">
                    Based on attendance, study hours, prior &amp; predicted marks
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    r_col1, r_col2 = st.columns(2)
    with r_col1:
        st.markdown("### Academic Risk Analysis")
        for reason in risk_info["reasons"]:
            st.markdown(f"- {reason}")

    with r_col2:
        st.markdown("### Personalized Study Recommendations")
        for rec in recs:
            priority_color = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}.get(rec["priority"], "🔵")
            st.markdown(f"**{priority_color} {rec['area']} ({rec['priority']} Priority):** {rec['advice']}")


# -----------------------------------------------------------------------------
# Page 3: Performance Dashboard
# -----------------------------------------------------------------------------
def page_performance_dashboard(model: Optional[Any], df: Optional[pd.DataFrame]) -> None:
    render_header(
        "Student Performance Dashboard",
        "Comprehensive overview of predicted performance, risk level, subject averages, and study habits.",
    )

    if model is None or df is None:
        st.error("Both the trained model and dataset are required. Run `python train_model.py` first.")
        return

    profile = st.session_state.student_profile
    predicted = st.session_state.get("predicted_marks")
    if predicted is None:
        predicted = predict_final_marks(model, profile)
        st.session_state.predicted_marks = predicted

    category, _ = classify_performance(predicted)
    risk_info = detect_academic_risk(
        study_hours=profile["study_hours"],
        attendance=profile["attendance"],
        previous_marks=profile["previous_marks"],
        predicted_marks=predicted,
    )
    subject_marks = st.session_state.subject_marks
    subject_summary = analyze_subjects(subject_marks)

    st.caption(f"Showing dashboard for **{profile['student_name']}** (update inputs on the Student Prediction or Subject Analysis page).")

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    with c1:
        render_metric_card("Predicted Marks", f"{predicted:.1f}", "Out of 100")
    with c2:
        render_metric_card("Category", category, "Performance tier")
    with c3:
        render_metric_card("Risk Level", risk_info["risk_level"], "Support indicator")
    with c4:
        render_metric_card("Avg Subject Marks", f"{subject_summary['average_marks']:.1f}", "Across 5 subjects")
    with c5:
        render_metric_card("Study Hours", f"{profile['study_hours']:.1f}h", "Per day")
    with c6:
        render_metric_card("Attendance", f"{profile['attendance']:.0f}%", "Class presence")

    chart_col1, chart_col2 = st.columns(2)
    with chart_col1:
        st.subheader("Student Profile vs. Dataset Average")
        metrics_labels = ["Study Hours (x10)", "Attendance (%)", "Previous Marks", "Assignment Marks", "Internal Marks", "Predicted Final"]
        student_vals = [
            profile["study_hours"] * 10.0,
            profile["attendance"],
            profile["previous_marks"],
            profile["assignment_marks"],
            profile["internal_marks"],
            predicted,
        ]
        dataset_vals = [
            df["study_hours"].mean() * 10.0,
            df["attendance"].mean(),
            df["previous_marks"].mean(),
            df["assignment_marks"].mean(),
            df["internal_marks"].mean(),
            df["final_marks"].mean(),
        ]

        comp_df = pd.DataFrame(
            {
                "Metric": metrics_labels * 2,
                "Score": student_vals + dataset_vals,
                "Source": [profile["student_name"]] * len(metrics_labels) + ["Dataset Average"] * len(metrics_labels),
            }
        )
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.barplot(data=comp_df, y="Metric", x="Score", hue="Source", palette=["#2563eb", "#94a3b8"], ax=ax)
        ax.set_xlim(0, 105)
        ax.set_xlabel("Value / Score (Study Hours scaled x10)")
        ax.set_ylabel("")
        ax.legend(loc="lower right")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with chart_col2:
        st.subheader("Subject-wise Marks Snapshot")
        subj_df = pd.DataFrame(
            {"Subject": list(subject_marks.keys()), "Marks": list(subject_marks.values())}
        )
        colors = ["#16a34a" if m >= 75 else ("#2563eb" if m >= 60 else "#dc2626") for m in subj_df["Marks"]]
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        bars = ax2.barh(subj_df["Subject"], subj_df["Marks"], color=colors)
        ax2.axvline(75, color="#16a34a", linestyle="--", linewidth=1, label="Strong (75)")
        ax2.axvline(60, color="#dc2626", linestyle="--", linewidth=1, label="Pass/Support (60)")
        ax2.set_xlim(0, 105)
        ax2.set_xlabel("Marks (0–100)")
        for bar in bars:
            width = bar.get_width()
            ax2.text(width + 1.5, bar.get_y() + bar.get_height() / 2, f"{width:.0f}", va="center", fontsize=9)
        ax2.legend(loc="lower right")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


# -----------------------------------------------------------------------------
# Page 4: Subject Analysis
# -----------------------------------------------------------------------------
def page_subject_analysis() -> None:
    render_header(
        "Subject-wise Performance Analysis",
        "Enter marks across core subjects to identify strong areas and subjects needing focused revision.",
    )

    current_subjects = st.session_state.subject_marks
    with st.form("subject_form"):
        cols = st.columns(len(SUBJECT_NAMES))
        entered_marks: Dict[str, float] = {}
        for idx, subj in enumerate(SUBJECT_NAMES):
            with cols[idx]:
                entered_marks[subj] = st.number_input(
                    subj,
                    min_value=-10.0,
                    max_value=110.0,
                    value=float(current_subjects.get(subj, 70.0)),
                    step=1.0,
                )
        submit_subj = st.form_submit_button("Analyze Subjects", type="primary", use_container_width=True)

    if submit_subj:
        is_valid, errors, cleaned_marks = validate_subject_marks(entered_marks)
        if not is_valid:
            for err in errors:
                st.error(err)
            return
        st.session_state.subject_marks = cleaned_marks
        st.success("Subject marks updated and analyzed!")

    marks = st.session_state.subject_marks
    summary = analyze_subjects(marks)

    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Average Subject Score", f"{summary['average_marks']:.2f} / 100")
    with c2:
        best_s, best_m = summary["best_subject"]
        render_metric_card("Strongest Subject", best_s, f"Score: {best_m:.1f}/100")
    with c3:
        weak_s, weak_m = summary["weakest_subject"]
        render_metric_card("Needs Most Attention", weak_s, f"Score: {weak_m:.1f}/100")

    ch1, ch2 = st.columns([3, 2])
    with ch1:
        st.subheader("Subject Marks Breakdown")
        subj_df = pd.DataFrame({"Subject": list(marks.keys()), "Marks": list(marks.values())})
        palette = ["#16a34a" if v >= 75 else ("#d97706" if v >= 60 else "#dc2626") for v in subj_df["Marks"]]
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        bars = ax.bar(subj_df["Subject"], subj_df["Marks"], color=palette, width=0.55)
        ax.axhline(75, color="#16a34a", linestyle="--", linewidth=1, label="Strong (>=75)")
        ax.axhline(60, color="#dc2626", linestyle="--", linewidth=1, label="Weak (<60)")
        ax.set_ylim(0, 108)
        ax.set_ylabel("Marks")
        plt.xticks(rotation=18, ha="right")
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}", ha="center", fontsize=9)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with ch2:
        st.subheader("Classification Summary")
        st.markdown("**Strong Subjects (>= 75):**")
        if summary["strong_subjects"]:
            for s, m in summary["strong_subjects"]:
                st.markdown(f"- 🟢 {s}: **{m:.1f}**")
        else:
            st.markdown("- None yet")

        st.markdown("**Average Subjects (60–74):**")
        if summary["average_subjects"]:
            for s, m in summary["average_subjects"]:
                st.markdown(f"- 🟠 {s}: **{m:.1f}**")
        else:
            st.markdown("- None")

        st.markdown("**Weak Subjects (< 60):**")
        if summary["weak_subjects"]:
            for s, m in summary["weak_subjects"]:
                st.markdown(f"- 🔴 {s}: **{m:.1f}** — *Schedule extra practice & revision*")
        else:
            st.markdown("- None — Great job!")


# -----------------------------------------------------------------------------
# Page 5: What-if Analysis
# -----------------------------------------------------------------------------
def page_what_if_analysis(model: Optional[Any]) -> None:
    render_header(
        "What-if Analysis",
        "Adjust study hours and attendance interactively to see how the trained ML model updates predicted final marks.",
    )

    if model is None:
        st.error("Trained model is not available. Please run `python train_model.py` first.")
        return

    base_profile = dict(st.session_state.student_profile)
    base_pred = predict_final_marks(model, base_profile)

    st.markdown(f"Baseline Student: **{base_profile['student_name']}** | Baseline Predicted Marks: **{base_pred:.2f} / 100**")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        new_study = st.slider(
            "Simulated Study Hours per Day",
            min_value=0.0,
            max_value=12.0,
            value=float(min(base_profile["study_hours"], 12.0)),
            step=0.5,
        )
    with col_s2:
        new_attendance = st.slider(
            "Simulated Attendance Percentage (%)",
            min_value=0.0,
            max_value=100.0,
            value=float(base_profile["attendance"]),
            step=1.0,
        )

    sim_profile = dict(base_profile)
    sim_profile["study_hours"] = new_study
    sim_profile["attendance"] = new_attendance

    sim_pred = predict_final_marks(model, sim_profile)
    delta = sim_pred - base_pred
    sim_cat, _ = classify_performance(sim_pred)
    sim_risk = detect_academic_risk(
        study_hours=new_study,
        attendance=new_attendance,
        previous_marks=sim_profile["previous_marks"],
        predicted_marks=sim_pred,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_metric_card("Baseline Marks", f"{base_pred:.2f}", f"Study: {base_profile['study_hours']}h | Att: {base_profile['attendance']:.0f}%")
    with k2:
        sign = "+" if delta >= 0 else ""
        render_metric_card("Simulated Marks", f"{sim_pred:.2f}", f"Change: {sign}{delta:.2f} marks")
    with k3:
        render_metric_card("New Category", sim_cat, "Updated tier")
    with k4:
        render_metric_card("New Risk Level", sim_risk["risk_level"], "Updated risk")

    # Sensitivity Curves using the actual trained model
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Impact of Study Hours on Predicted Marks")
        study_grid = np.linspace(0.5, 10.0, 20)
        study_preds = []
        for sh in study_grid:
            tmp = dict(sim_profile)
            tmp["study_hours"] = float(sh)
            study_preds.append(predict_final_marks(model, tmp))

        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(study_grid, study_preds, marker="o", color="#2563eb", linewidth=2)
        ax.axvline(new_study, color="#16a34a", linestyle="--", label=f"Selected ({new_study:.1f}h)")
        ax.set_xlabel("Study Hours per Day")
        ax.set_ylabel("Predicted Final Marks")
        ax.set_ylim(0, 105)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader("Impact of Attendance on Predicted Marks")
        att_grid = np.linspace(35.0, 100.0, 20)
        att_preds = []
        for att in att_grid:
            tmp = dict(sim_profile)
            tmp["attendance"] = float(att)
            att_preds.append(predict_final_marks(model, tmp))

        fig2, ax2 = plt.subplots(figsize=(6.5, 4))
        ax2.plot(att_grid, att_preds, marker="s", color="#0ea5e9", linewidth=2)
        ax2.axvline(new_attendance, color="#16a34a", linestyle="--", label=f"Selected ({new_attendance:.0f}%)")
        ax2.set_xlabel("Attendance (%)")
        ax2.set_ylabel("Predicted Final Marks")
        ax2.set_ylim(0, 105)
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)


# -----------------------------------------------------------------------------
# Page 6: Student Comparison
# -----------------------------------------------------------------------------
def page_student_comparison(model: Optional[Any]) -> None:
    render_header(
        "Student Comparison",
        "Compare two students side by side across study habits, attendance, prior marks, and ML-predicted final marks.",
    )

    if model is None:
        st.error("Trained model is not available. Please run `python train_model.py` first.")
        return

    with st.form("compare_form"):
        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Student A")
            name_a = st.text_input("Name (Student A)", value="Ananya Patel")
            study_a = st.number_input("Study Hours/Day (A)", min_value=-5.0, max_value=24.0, value=6.0, step=0.5)
            att_a = st.number_input("Attendance % (A)", min_value=-10.0, max_value=110.0, value=90.0, step=1.0)
            prev_a = st.number_input("Previous Marks (A)", min_value=-10.0, max_value=110.0, value=82.0, step=1.0)
            assign_a = st.number_input("Assignment Marks (A)", min_value=-10.0, max_value=110.0, value=85.0, step=1.0)
            internal_a = st.number_input("Internal Marks (A)", min_value=-10.0, max_value=110.0, value=84.0, step=1.0)
            extra_a = st.number_input("Extracurricular Hours (A)", min_value=-5.0, max_value=24.0, value=1.5, step=0.5)

        with col_b:
            st.subheader("Student B")
            name_b = st.text_input("Name (Student B)", value="Vikram Singh")
            study_b = st.number_input("Study Hours/Day (B)", min_value=-5.0, max_value=24.0, value=3.0, step=0.5)
            att_b = st.number_input("Attendance % (B)", min_value=-10.0, max_value=110.0, value=68.0, step=1.0)
            prev_b = st.number_input("Previous Marks (B)", min_value=-10.0, max_value=110.0, value=58.0, step=1.0)
            assign_b = st.number_input("Assignment Marks (B)", min_value=-10.0, max_value=110.0, value=62.0, step=1.0)
            internal_b = st.number_input("Internal Marks (B)", min_value=-10.0, max_value=110.0, value=55.0, step=1.0)
            extra_b = st.number_input("Extracurricular Hours (B)", min_value=-5.0, max_value=24.0, value=2.5, step=0.5)

        compare_btn = st.form_submit_button("Compare Students", type="primary", use_container_width=True)

    valid_a, err_a, clean_a = validate_student_inputs(name_a, study_a, att_a, prev_a, assign_a, internal_a, extra_a)
    valid_b, err_b, clean_b = validate_student_inputs(name_b, study_b, att_b, prev_b, assign_b, internal_b, extra_b)

    if not valid_a or not valid_b:
        if compare_btn:
            for e in err_a:
                st.error(f"Student A: {e}")
            for e in err_b:
                st.error(f"Student B: {e}")
        return

    pred_a = predict_final_marks(model, clean_a)
    pred_b = predict_final_marks(model, clean_b)
    cat_a, _ = classify_performance(pred_a)
    cat_b, _ = classify_performance(pred_b)

    m1, m2, m3 = st.columns(3)
    with m1:
        render_metric_card(f"{clean_a['student_name']} Predicted", f"{pred_a:.2f} / 100", f"Category: {cat_a}")
    with m2:
        render_metric_card(f"{clean_b['student_name']} Predicted", f"{pred_b:.2f} / 100", f"Category: {cat_b}")
    with m3:
        diff = abs(pred_a - pred_b)
        leader = clean_a["student_name"] if pred_a >= pred_b else clean_b["student_name"]
        render_metric_card("Score Gap", f"{diff:.2f} marks", f"Higher: {leader}")

    comp_metrics = ["Study Hours (x10)", "Attendance (%)", "Previous Marks", "Predicted Marks"]
    vals_a = [clean_a["study_hours"] * 10.0, clean_a["attendance"], clean_a["previous_marks"], pred_a]
    vals_b = [clean_b["study_hours"] * 10.0, clean_b["attendance"], clean_b["previous_marks"], pred_b]

    plot_df = pd.DataFrame(
        {
            "Metric": comp_metrics * 2,
            "Score": vals_a + vals_b,
            "Student": [clean_a["student_name"]] * 4 + [clean_b["student_name"]] * 4,
        }
    )

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.barplot(data=plot_df, x="Metric", y="Score", hue="Student", palette=["#2563eb", "#f59e0b"], ax=ax)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Value / Marks (Study Hours scaled x10)")
    ax.set_xlabel("")
    ax.set_title("Student A vs. Student B Comparison")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# -----------------------------------------------------------------------------
# Page 7: Model Evaluation
# -----------------------------------------------------------------------------
def page_model_evaluation(model: Optional[Any], df: Optional[pd.DataFrame]) -> None:
    render_header(
        "Model Evaluation & Failure Cases",
        "Live test-set metrics, actual vs. predicted comparison, residual analysis, test cases, and documented limitations.",
    )

    if model is None or df is None:
        st.error("Both the trained model and dataset are required. Run `python train_model.py` first.")
        return

    eval_data = evaluate_saved_model_and_baseline(df, model)
    saved_m = eval_data["saved_metrics"]

    st.subheader(f"Active Saved Model: {eval_data['saved_model_type']} (Train: {eval_data['train_size']} | Test: {eval_data['test_size']})")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("MAE", f"{saved_m['MAE']:.4f}", "Mean Absolute Error")
    with c2:
        render_metric_card("MSE", f"{saved_m['MSE']:.4f}", "Mean Squared Error")
    with c3:
        render_metric_card("RMSE", f"{saved_m['RMSE']:.4f}", "Root Mean Squared Error")
    with c4:
        render_metric_card("R² Score", f"{saved_m['R2']:.4f}", "Explained Variance")

    st.subheader("Model Comparison Table (Calculated on Test Split)")
    st.dataframe(eval_data["metrics_df"], use_container_width=True, hide_index=True)

    p_col1, p_col2 = st.columns(2)
    with p_col1:
        st.subheader("Actual vs. Predicted Marks")
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        ax.scatter(eval_data["y_test"], eval_data["y_pred"], alpha=0.65, color="#2563eb", edgecolor="white")
        ax.plot([0, 100], [0, 100], "r--", linewidth=1.5, label="Ideal Prediction (y = x)")
        ax.set_xlabel("Actual Final Marks")
        ax.set_ylabel("Predicted Final Marks")
        ax.set_xlim(0, 105)
        ax.set_ylim(0, 105)
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with p_col2:
        st.subheader("Residual Analysis (Actual − Predicted)")
        fig2, ax2 = plt.subplots(figsize=(6.5, 4.5))
        sns.histplot(eval_data["residuals"], kde=True, bins=20, color="#0ea5e9", ax=ax2)
        ax2.axvline(0, color="#dc2626", linestyle="--", linewidth=1.5, label="Zero Error")
        ax2.set_xlabel("Residual (Actual - Predicted)")
        ax2.set_ylabel("Frequency")
        ax2.legend()
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    if eval_data["feature_importance_df"] is not None:
        st.subheader("Feature Importance")
        fig3, ax3 = plt.subplots(figsize=(8, 3.2))
        sns.barplot(
            data=eval_data["feature_importance_df"],
            x="Importance",
            y="Feature",
            color="#2563eb",
            ax=ax3,
        )
        plt.tight_layout()
        st.pyplot(fig3)
        plt.close(fig3)

    st.divider()
    st.subheader("Evaluation Test Cases (Normal, Edge & Invalid Inputs)")
    test_results = run_evaluation_test_cases(model)
    st.dataframe(pd.DataFrame(test_results), use_container_width=True, hide_index=True)

    st.subheader("Documented Model Limitations & Failure Cases")
    for lim in get_model_limitations():
        st.markdown(f"**{lim['title']}:** {lim['description']}")

    st.warning(
        "**Disclaimer:** Predictions are statistical estimates based on synthetic training data and historical patterns. "
        "They are not guaranteed to be exact and should be used as an advisory academic support tool."
    )


# -----------------------------------------------------------------------------
# Page 8: About Project
# -----------------------------------------------------------------------------
def page_about_project() -> None:
    render_header(
        "About SWYNEX – Intelligent Feature",
        "AI-Based Student Performance Prediction System — Architecture, Dataset Notice, and Deployment Guide.",
    )

    st.markdown(
        """
        ### Project Overview
        This application was built for **SWYNEX Task 3** to demonstrate an end-to-end, beginner-friendly
        Machine Learning system that predicts student final examination marks and provides personalized academic guidance.

        ### Technologies Used
        - **Language:** Python
        - **Data Processing:** Pandas, NumPy
        - **Machine Learning:** Scikit-learn (`LinearRegression`, `RandomForestRegressor`), Joblib
        - **Visualization:** Matplotlib, Seaborn
        - **Web Dashboard:** Streamlit

        ### Synthetic Dataset Notice
        The dataset stored in `data/student_data.csv` (600 records) is **100% synthetic** and generated using
        logical academic relationships with realistic Gaussian variation. It does not contain real student records.

        ### How to Run Locally
        ```bash
        pip install -r requirements.txt
        python train_model.py
        streamlit run app.py
        ```
        """
    )


# -----------------------------------------------------------------------------
# Main App Router
# -----------------------------------------------------------------------------
def main() -> None:
    model, df, load_errors = safe_load_resources()
    init_session_state(model)

    with st.sidebar:
        st.markdown("## 🎓 SWYNEX AI")
        st.caption("Student Performance Predictor")
        page = st.radio(
            "Navigation",
            [
                "Home",
                "Student Prediction",
                "Performance Dashboard",
                "Subject Analysis",
                "What-if Analysis",
                "Student Comparison",
                "Model Evaluation",
                "About Project",
            ],
        )
        st.divider()
        if model is not None and df is not None:
            st.success(f"Model & Dataset Ready ({len(df)} rows)")
        else:
            st.warning("Run `python train_model.py` to initialize model/data.")

    if load_errors and page not in ("Home", "Subject Analysis", "About Project"):
        for err in load_errors:
            st.error(err)
        st.info("Run `python train_model.py` in your terminal to generate `data/student_data.csv` and `models/student_model.pkl`.")
        return

    if page == "Home":
        page_home(model, df)
    elif page == "Student Prediction":
        page_student_prediction(model)
    elif page == "Performance Dashboard":
        page_performance_dashboard(model, df)
    elif page == "Subject Analysis":
        page_subject_analysis()
    elif page == "What-if Analysis":
        page_what_if_analysis(model)
    elif page == "Student Comparison":
        page_student_comparison(model)
    elif page == "Model Evaluation":
        page_model_evaluation(model, df)
    elif page == "About Project":
        page_about_project()


if __name__ == "__main__":
    main()
