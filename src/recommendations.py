"""Academic risk detection, personalized study recommendations, and subject analysis."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


def detect_academic_risk(
    study_hours: float,
    attendance: float,
    previous_marks: float,
    predicted_marks: float,
) -> Dict[str, Any]:
    """Evaluate academic risk level (Low, Medium, High) with clear reasons."""
    risk_score = 0
    reasons: List[str] = []

    if predicted_marks < 50.0:
        risk_score += 3
        reasons.append(
            f"Predicted final marks ({predicted_marks:.1f}/100) fall below the passing threshold of 50."
        )
    elif predicted_marks < 65.0:
        risk_score += 1
        reasons.append(
            f"Predicted final marks ({predicted_marks:.1f}/100) leave a narrow safety margin above 50."
        )

    if attendance < 65.0:
        risk_score += 2
        reasons.append(
            f"Attendance is critically low ({attendance:.1f}% < 65%), increasing the risk of missed core concepts."
        )
    elif attendance < 75.0:
        risk_score += 1
        reasons.append(
            f"Attendance ({attendance:.1f}%) is below the recommended 75% benchmark."
        )

    if study_hours < 2.0:
        risk_score += 2
        reasons.append(
            f"Daily study time is very low ({study_hours:.1f} hrs/day < 2.0 hrs/day)."
        )
    elif study_hours < 3.5:
        risk_score += 1
        reasons.append(
            f"Daily study time ({study_hours:.1f} hrs/day) is moderate and may be insufficient for higher scores."
        )

    if previous_marks < 45.0:
        risk_score += 2
        reasons.append(
            f"Previous examination marks ({previous_marks:.1f}/100) indicate foundational gaps."
        )
    elif previous_marks < 60.0:
        risk_score += 1
        reasons.append(
            f"Previous examination marks ({previous_marks:.1f}/100) suggest room to strengthen core fundamentals."
        )

    if risk_score >= 4 or predicted_marks < 50.0:
        level = "High Risk"
        color = "#dc2626"
    elif risk_score >= 2:
        level = "Medium Risk"
        color = "#d97706"
    else:
        level = "Low Risk"
        color = "#16a34a"

    if not reasons:
        reasons.append(
            "Attendance, daily study hours, prior performance, and predicted marks are all in a healthy range."
        )

    return {
        "risk_level": level,
        "color": color,
        "risk_score": risk_score,
        "reasons": reasons,
    }


def generate_recommendations(
    student_data: Dict[str, Any],
    predicted_marks: float,
    subject_marks: Optional[Dict[str, float]] = None,
) -> List[Dict[str, str]]:
    """Generate personalized, input-driven study recommendations."""
    recommendations: List[Dict[str, str]] = []

    study_hours = float(student_data["study_hours"])
    attendance = float(student_data["attendance"])
    previous_marks = float(student_data["previous_marks"])
    assignment_marks = float(student_data["assignment_marks"])
    internal_marks = float(student_data["internal_marks"])
    extra_hours = float(student_data["extracurricular_hours"])

    # Study hours
    if study_hours < 2.0:
        recommendations.append(
            {
                "area": "Daily Study Routine",
                "priority": "High",
                "advice": (
                    f"Increase daily study hours from {study_hours:.1f} hrs/day to at least 3.5–4.0 hrs/day "
                    "using structured 45-minute focused study blocks."
                ),
            }
        )
    elif study_hours < 4.0:
        recommendations.append(
            {
                "area": "Daily Study Routine",
                "priority": "Medium",
                "advice": (
                    f"Add 1.0–1.5 extra study hours per day (currently {study_hours:.1f} hrs/day) "
                    "for active recall and problem-solving practice."
                ),
            }
        )

    # Attendance
    if attendance < 75.0:
        recommendations.append(
            {
                "area": "Class Attendance",
                "priority": "High" if attendance < 65.0 else "Medium",
                "advice": (
                    f"Improve attendance from {attendance:.1f}% to at least 80%+ to avoid missing "
                    "in-class explanations, lab sessions, and exam hints."
                ),
            }
        )

    # Previous marks
    if previous_marks < 60.0:
        recommendations.append(
            {
                "area": "Concept Revision",
                "priority": "High" if previous_marks < 45.0 else "Medium",
                "advice": (
                    f"Revise previous examination topics (prior score: {previous_marks:.1f}/100) "
                    "by reviewing past question papers and rebuilding prerequisite concepts."
                ),
            }
        )

    # Assignment marks
    if assignment_marks < 70.0:
        recommendations.append(
            {
                "area": "Assignments & Coursework",
                "priority": "Medium",
                "advice": (
                    f"Complete assignments regularly and on time (current score: {assignment_marks:.1f}/100) "
                    "to secure continuous assessment marks and reinforce lecture material."
                ),
            }
        )

    # Internal marks
    if internal_marks < 65.0:
        recommendations.append(
            {
                "area": "Internal Assessments",
                "priority": "High" if internal_marks < 50.0 else "Medium",
                "advice": (
                    f"Focus on upcoming internal tests and quizzes (current internal score: {internal_marks:.1f}/100) "
                    "through weekly mock tests and doubt-clearing sessions."
                ),
            }
        )

    # Extracurricular balance
    if extra_hours > 3.0 and study_hours < 4.0:
        recommendations.append(
            {
                "area": "Time Management",
                "priority": "Medium",
                "advice": (
                    f"Balance extracurricular activities ({extra_hours:.1f} hrs/day) with academic preparation "
                    "by capping non-academic activities at ~2.0 hrs/day during exam periods."
                ),
            }
        )

    # Subject-specific recommendations if provided
    if subject_marks:
        weak_subjects = [subj for subj, mark in subject_marks.items() if mark < 60.0]
        if weak_subjects:
            recommendations.append(
                {
                    "area": "Weak Subject Focus",
                    "priority": "High",
                    "advice": (
                        f"Allocate extra practice time to weaker subjects: {', '.join(weak_subjects)}. "
                        "Solve topic-wise exercises and review solved examples daily."
                    ),
                }
            )

    # Overall positive reinforcement if student is doing well
    if predicted_marks >= 85.0 and not recommendations:
        recommendations.append(
            {
                "area": "Excellence Maintenance",
                "priority": "Low",
                "advice": (
                    "Maintain your current study consistency, attendance, and assignment quality. "
                    "Challenge yourself with timed mock exams and advanced problems."
                ),
            }
        )
    elif not recommendations:
        recommendations.append(
            {
                "area": "Steady Improvement",
                "priority": "Low",
                "advice": (
                    "Your academic indicators are balanced. Focus on consistent weekly revision "
                    "and practice tests to push your predicted score into the Excellent (85+) tier."
                ),
            }
        )

    return recommendations


def analyze_subjects(subject_marks: Dict[str, float]) -> Dict[str, Any]:
    """Analyze subject-wise marks into strong, average, and weak categories."""
    strong: List[Tuple[str, float]] = []
    average: List[Tuple[str, float]] = []
    weak: List[Tuple[str, float]] = []

    for subject, mark in subject_marks.items():
        if mark >= 75.0:
            strong.append((subject, mark))
        elif mark >= 60.0:
            average.append((subject, mark))
        else:
            weak.append((subject, mark))

    avg_score = round(sum(subject_marks.values()) / len(subject_marks), 2)
    best_subject = max(subject_marks.items(), key=lambda item: item[1])
    weakest_subject = min(subject_marks.items(), key=lambda item: item[1])

    return {
        "average_marks": avg_score,
        "best_subject": best_subject,
        "weakest_subject": weakest_subject,
        "strong_subjects": strong,
        "average_subjects": average,
        "weak_subjects": weak,
    }
