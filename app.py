import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="EduPulse AI",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "random_forest_model.pkl"
PREPROCESSOR_PATH = BASE_DIR / "preprocessor.pkl"

# =====================================================
# 2. DESIGN
# =====================================================
st.markdown("""
<style>
.stApp {
    background-color: #F5F7FA;
    color: #172B4D;
}
[data-testid="stSidebar"] {
    background-color: #101D35;
}
[data-testid="stSidebar"] * {
    color: #F4F7FB !important;
}
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #142743;
}
.subtitle {
    color: #718096;
    font-size: 15px;
    margin-bottom: 25px;
}
.section-title {
    font-size: 22px;
    font-weight: 700;
    color: #142743;
    margin-top: 20px;
}
div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E4EAF1;
    box-shadow: 0 2px 8px rgba(20,39,67,0.04);
}
.stButton button {
    background-color: #168C83;
    color: white;
    border-radius: 8px;
    border: none;
}
.stButton button:hover {
    background-color: #116E68;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# 3. MODEL INPUT FEATURES
# =====================================================
FEATURES = [
    "age",
    "semester",
    "department",
    "previous_semester_gpa",
    "previous_backlogs",
    "attendance_percentage",
    "total_classes",
    "classes_attended",
    "classes_missed",
    "attendance_consistency",
    "assignment_average",
    "quiz_average",
    "midterm_marks",
    "practical_marks",
    "previous_subject_failures",
    "study_hours_per_day",
    "library_visits_per_week",
    "lms_login_frequency",
    "assignment_submission_rate",
    "assignment_delay_days",
    "classroom_participation",
    "extracurricular_hours_per_week",
    "consecutive_absences",
    "sleep_hours",
    "internet_access",
    "access_to_study_material",
    "participation_in_academic_activities"
]

NUMERIC_COLS = [
    "age",
    "semester",
    "previous_semester_gpa",
    "previous_backlogs",
    "attendance_percentage",
    "total_classes",
    "classes_attended",
    "classes_missed",
    "attendance_consistency",
    "assignment_average",
    "quiz_average",
    "midterm_marks",
    "practical_marks",
    "previous_subject_failures",
    "study_hours_per_day",
    "library_visits_per_week",
    "lms_login_frequency",
    "assignment_submission_rate",
    "assignment_delay_days",
    "classroom_participation",
    "extracurricular_hours_per_week",
    "consecutive_absences",
    "sleep_hours"
]

CATEGORICAL_COLS = [c for c in FEATURES if c not in NUMERIC_COLS]

RISK_COLORS = {
    "High Risk": "#E65B65",
    "Medium Risk": "#E9A23B",
    "Low Risk": "#168C83"
}
RISK_ORDER = ["High Risk", "Medium Risk", "Low Risk"]

# =====================================================
# 4. LOAD SAVED MODEL AND PREPROCESSOR
# =====================================================
@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    if not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(f"Preprocessor file not found: {PREPROCESSOR_PATH}")
    return joblib.load(MODEL_PATH), joblib.load(PREPROCESSOR_PATH)

try:
    model, preprocessor = load_artifacts()
except Exception as e:
    st.error("Could not load the saved model or preprocessor.")
    st.exception(e)
    st.stop()

# =====================================================
# 5. SIDEBAR
# =====================================================
with st.sidebar:
    st.markdown("# 🎓 EduPulse AI")
    st.caption("ACADEMIC INTELLIGENCE PLATFORM")
    st.divider()

    selected_page = st.radio(
        "NAVIGATION",
        [
            "📊 Executive Overview",
            "👤 Student Explorer",
            "🛡️ Early Intervention",
            "🧠 AI Model Insights",
            "📁 Reports & Data"
        ],
        label_visibility="visible"
    )

    st.divider()
    st.markdown("### DATA SOURCE")
    uploaded_file = st.file_uploader(
        "Upload Student CSV",
        type=["csv"],
        key="student_csv"
    )
    st.caption("Upload one or multiple student records.")
    st.divider()
    st.caption("EduPulse AI | AIML Project")
    st.caption("Academic Risk Prediction System")

# =====================================================
# 6. EMPTY STATE
# =====================================================
if uploaded_file is None:
    st.markdown(
        '<div class="main-title">Welcome to EduPulse AI</div>',
        unsafe_allow_html=True
    )
    st.markdown(
        '<div class="subtitle">AI-powered early academic risk prediction '
        'and intervention platform.</div>',
        unsafe_allow_html=True
    )
    st.info("Upload a student CSV file from the sidebar to begin.")
    c1, c2, c3 = st.columns(3)
    c1.metric("ML Engine", "Random Forest")
    c2.metric("Risk Categories", "3")
    c3.metric("Input Features", len(FEATURES))
    st.stop()

# =====================================================
# 7. READ, VALIDATE AND PREDICT
# =====================================================
try:
    uploaded_df = pd.read_csv(uploaded_file)

    if uploaded_df.empty:
        st.error("The uploaded CSV is empty.")
        st.stop()

    missing_columns = [c for c in FEATURES if c not in uploaded_df.columns]
    if missing_columns:
        st.error("Your CSV is missing required model input columns:")
        st.write(missing_columns)
        st.stop()

    X = uploaded_df[FEATURES].copy()

    for col in NUMERIC_COLS:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    for col in CATEGORICAL_COLS:
        X[col] = X[col].replace(r"^\s*$", np.nan, regex=True)

    missing_cells = int(X.isna().sum().sum())

    processed = preprocessor.transform(X)
    predictions = model.predict(processed)
    probabilities = model.predict_proba(processed)

    student_ids = (
        uploaded_df["student_id"].astype(str).values
        if "student_id" in uploaded_df.columns
        else np.array([f"Student {i+1}" for i in range(len(X))])
    )

    results = pd.DataFrame({
        "Student ID": student_ids,
        "Predicted Risk": predictions
    })

    for i, class_name in enumerate(model.classes_):
        results[f"{class_name} Probability"] = probabilities[:, i]

    results["High Risk Probability (%)"] = (
        results["High Risk Probability"] * 100
        if "High Risk Probability" in results.columns
        else 0.0
    )

    academic_cols = [
        "attendance_percentage",
        "previous_semester_gpa",
        "assignment_average",
        "quiz_average",
        "midterm_marks",
        "practical_marks"
    ]
    for col in academic_cols:
        results[col] = X[col].values

except Exception as e:
    st.error("Unable to process this CSV file.")
    st.exception(e)
    st.stop()

# =====================================================
# 8. SHARED METRICS
# =====================================================
total_students = len(results)
high_risk = int((results["Predicted Risk"] == "High Risk").sum())
medium_risk = int((results["Predicted Risk"] == "Medium Risk").sum())
low_risk = int((results["Predicted Risk"] == "Low Risk").sum())
high_percentage = high_risk / total_students * 100 if total_students else 0

avg_attendance = X["attendance_percentage"].mean()
avg_gpa = X["previous_semester_gpa"].mean()
avg_assignment = X["assignment_average"].mean()

# =====================================================
# 9. PAGE 1: EXECUTIVE OVERVIEW
# =====================================================
if selected_page == "📊 Executive Overview":
    st.markdown('<div class="main-title">Executive Overview</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">A centralized view of student performance, '
        'predicted academic risk and intervention priorities.</div>',
        unsafe_allow_html=True
    )

    st.markdown('<div class="section-title">Student Risk Snapshot</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("TOTAL STUDENTS", total_students)
    c2.metric("HIGH RISK", high_risk, f"{high_percentage:.1f}% of students")
    c3.metric("MEDIUM RISK", medium_risk)
    c4.metric("LOW RISK", low_risk)

    st.markdown('<div class="section-title">Academic Indicators</div>', unsafe_allow_html=True)
    a1, a2, a3 = st.columns(3)
    a1.metric("Average Attendance", f"{avg_attendance:.1f}%" if pd.notna(avg_attendance) else "N/A")
    a2.metric("Average Previous GPA", f"{avg_gpa:.2f}" if pd.notna(avg_gpa) else "N/A")
    a3.metric("Average Assignment Score", f"{avg_assignment:.1f}" if pd.notna(avg_assignment) else "N/A")

    st.divider()
    st.markdown("### Risk Distribution Analytics")
    left, right = st.columns(2)

    risk_counts = results["Predicted Risk"].value_counts().reindex(RISK_ORDER, fill_value=0)

    with left:
        fig = go.Figure(data=[go.Pie(
            labels=risk_counts.index,
            values=risk_counts.values,
            hole=0.65,
            marker=dict(colors=[RISK_COLORS[x] for x in risk_counts.index]),
            textinfo="label+percent"
        )])
        fig.update_layout(title="Student Risk Composition", height=370)
        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            x=risk_counts.index,
            y=risk_counts.values,
            color=risk_counts.index,
            color_discrete_map=RISK_COLORS,
            text=risk_counts.values,
            title="Students by Risk Category"
        )
        fig.update_layout(
            xaxis_title="Risk Category",
            yaxis_title="Number of Students",
            height=370,
            showlegend=False
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Attendance vs Previous GPA")
    scatter_df = X.copy()
    scatter_df["Predicted Risk"] = predictions
    scatter_df["Student ID"] = student_ids
    scatter_df = scatter_df.dropna(subset=["attendance_percentage", "previous_semester_gpa"])

    if not scatter_df.empty:
        fig = px.scatter(
            scatter_df,
            x="attendance_percentage",
            y="previous_semester_gpa",
            color="Predicted Risk",
            color_discrete_map=RISK_COLORS,
            hover_data=["Student ID"],
            title="Academic Performance Relationship"
        )
        fig.update_layout(height=430)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough attendance and GPA data to display this chart.")

    st.markdown("### Assessment Performance")
    assessment_cols = ["assignment_average", "quiz_average", "midterm_marks", "practical_marks"]
    assessment_df = pd.DataFrame({
        "Assessment": [c.replace("_", " ").title() for c in assessment_cols],
        "Average Score": [X[c].mean() for c in assessment_cols]
    }).dropna()

    fig = px.bar(
        assessment_df,
        x="Assessment",
        y="Average Score",
        color="Average Score",
        text_auto=".1f",
        color_continuous_scale=["#B9D8D2", "#168C83"],
        title="Average Assessment Scores"
    )
    st.plotly_chart(fig, use_container_width=True)

# =====================================================
# 10. PAGE 2: STUDENT EXPLORER
# =====================================================
elif selected_page == "👤 Student Explorer":
    st.markdown('<div class="main-title">Student Explorer</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Explore individual student profiles and predicted academic risk.</div>',
        unsafe_allow_html=True
    )

    selected_index = st.selectbox(
        "Search / Select Student",
        list(range(total_students)),
        format_func=lambda i: str(student_ids[i])
    )

    student = results.iloc[selected_index]
    student_input = X.iloc[selected_index]
    risk = str(student["Predicted Risk"])

    st.divider()
    st.markdown("### Student Risk Assessment")
    p1, p2, p3 = st.columns(3)
    p1.metric("Student ID", student["Student ID"])
    p2.metric("Predicted Risk", risk)
    p3.metric("High Risk Probability", f"{student['High Risk Probability (%)']:.1f}%")

    st.markdown("### Risk Probability Distribution")
    probability_cols = [f"{c} Probability" for c in model.classes_]
    probability_df = pd.DataFrame({
        "Risk Category": list(model.classes_),
        "Probability (%)": [float(student[c]) * 100 for c in probability_cols]
    })

    fig = px.bar(
        probability_df,
        x="Risk Category",
        y="Probability (%)",
        color="Risk Category",
        color_discrete_map=RISK_COLORS,
        text_auto=".1f",
        title="Model Prediction Probabilities"
    )
    fig.update_layout(yaxis_range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Academic Performance Profile")
    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Attendance",
        f"{student_input['attendance_percentage']:.1f}%"
        if pd.notna(student_input["attendance_percentage"]) else "N/A"
    )
    c2.metric(
        "Previous GPA",
        f"{student_input['previous_semester_gpa']:.2f}"
        if pd.notna(student_input["previous_semester_gpa"]) else "N/A"
    )
    c3.metric(
        "Assignment Average",
        f"{student_input['assignment_average']:.1f}"
        if pd.notna(student_input["assignment_average"]) else "N/A"
    )

    profile = pd.DataFrame({
        "Academic Parameter": student_input.index,
        "Value": student_input.values
    })
    with st.expander("View Complete Student Record"):
        st.dataframe(profile, use_container_width=True, hide_index=True)

    # -------------------------------------------------
    # SHAP EXPLANATION FOR THE SELECTED STUDENT
    # -------------------------------------------------
    st.divider()
    st.markdown("### 🔍 Explainable AI: Why This Risk Prediction?")

    try:
        import shap

        explainer = shap.TreeExplainer(model)
        one_student_processed = processed[selected_index:selected_index + 1]
        shap_output = explainer.shap_values(one_student_processed)

        class_index = list(model.classes_).index(risk)

        # SHAP output formats differ across SHAP versions.
        if isinstance(shap_output, list):
            selected_shap = np.asarray(shap_output[class_index])[0]
        else:
            shap_array = np.asarray(shap_output)
            if shap_array.ndim == 3:
                # Common formats: (rows, features, classes) or (classes, rows, features)
                if shap_array.shape[0] == 1 and shap_array.shape[2] == len(model.classes_):
                    selected_shap = shap_array[0, :, class_index]
                elif shap_array.shape[0] == len(model.classes_) and shap_array.shape[1] == 1:
                    selected_shap = shap_array[class_index, 0, :]
                else:
                    raise ValueError(
                        f"Unrecognized 3D SHAP output shape: {shap_array.shape}"
                    )
            elif shap_array.ndim == 2:
                selected_shap = shap_array[0]
            else:
                raise ValueError(
                    f"Unrecognized SHAP output dimensions: {shap_array.shape}"
                )

        try:
            transformed_feature_names = list(preprocessor.get_feature_names_out())
        except Exception:
            transformed_feature_names = [
                f"Feature {i+1}" for i in range(len(selected_shap))
            ]

        if len(transformed_feature_names) != len(selected_shap):
            transformed_feature_names = [
                f"Feature {i+1}" for i in range(len(selected_shap))
            ]

        shap_df = pd.DataFrame({
            "Feature": transformed_feature_names,
            "SHAP Impact": np.asarray(selected_shap, dtype=float)
        })
        shap_df["Absolute Impact"] = shap_df["SHAP Impact"].abs()
        shap_df = shap_df.sort_values("Absolute Impact", ascending=False).head(12)

        chart_df = shap_df.sort_values("SHAP Impact")
        chart_df["Direction"] = np.where(
            chart_df["SHAP Impact"] >= 0,
            "Pushes toward selected risk class",
            "Pushes away from selected risk class"
        )

        fig = px.bar(
            chart_df,
            x="SHAP Impact",
            y="Feature",
            orientation="h",
            color="Direction",
            color_discrete_map={
                "Pushes toward selected risk class": "#E65B65",
                "Pushes away from selected risk class": "#168C83"
            },
            title=f"Top Factors Influencing {risk} Prediction"
        )
        fig.update_layout(height=520, xaxis_title="SHAP value")
        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "For the selected class, positive SHAP values move the model output "
            "towards that class and negative values move it away. These are model "
            "contributions, not proof of cause."
        )

        st.markdown("#### Most influential factors")
        st.dataframe(
            shap_df[["Feature", "SHAP Impact"]].head(8),
            use_container_width=True,
            hide_index=True
        )

    except ImportError:
        st.warning("SHAP is not installed in this Python environment. Run: python -m pip install shap")
    except Exception as e:
        st.warning("The SHAP explanation could not be generated for this model/output.")
        st.caption(f"Technical detail: {e}")

# =====================================================
# 11. PAGE 3: EARLY INTERVENTION
# =====================================================
elif selected_page == "🛡️ Early Intervention":
    st.markdown('<div class="main-title">Early Intervention Center</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Identify students who may need mentor attention and academic support.</div>',
        unsafe_allow_html=True
    )

    high_df = results[results["Predicted Risk"] == "High Risk"].copy()
    medium_df = results[results["Predicted Risk"] == "Medium Risk"].copy()

    c1, c2, c3 = st.columns(3)
    c1.metric("High Priority", len(high_df))
    c2.metric("Monitor", len(medium_df))
    c3.metric("Low Risk", low_risk)

    priority_df = results[
        results["Predicted Risk"].isin(["High Risk", "Medium Risk"])
    ].copy().sort_values("High Risk Probability (%)", ascending=False)

    st.markdown("### Mentor Priority List")
    if not priority_df.empty:
        display_cols = [
            "Student ID",
            "Predicted Risk",
            "High Risk Probability (%)",
            "attendance_percentage",
            "previous_semester_gpa",
            "assignment_average"
        ]
        st.dataframe(
            priority_df[display_cols],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.success("No High or Medium Risk students were identified in this upload.")

    st.markdown("### Suggested Mentor Actions")
    st.error(
        "**High Risk:** Review the student's academic record, arrange an individual "
        "mentor meeting, and investigate possible learning barriers."
    )
    st.warning(
        "**Medium Risk:** Monitor attendance, assignment completion and assessment "
        "performance regularly. Agree on small follow-up goals."
    )
    st.success(
        "**Low Risk:** Continue regular academic monitoring and encourage consistent "
        "study habits."
    )
    st.caption(
        "Recommendations are general support prompts. A mentor should review each "
        "student's circumstances before deciding on an intervention."
    )

# =====================================================
# 12. PAGE 4: AI MODEL INSIGHTS
# =====================================================
elif selected_page == "🧠 AI Model Insights":
    st.markdown('<div class="main-title">AI Model Insights</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Understand the trained model and the factors it uses.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Algorithm", "Random Forest")
    c2.metric("Input Features", len(FEATURES))
    c3.metric("Risk Classes", len(model.classes_))

    st.markdown("### Model Information")
    st.write("**Model classes:**", list(model.classes_))
    st.write("**Transformed feature count:**", getattr(model, "n_features_in_", "Not available"))

    st.divider()
    st.markdown("### Global Feature Importance")

    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        try:
            feature_names = list(preprocessor.get_feature_names_out())
        except Exception:
            feature_names = [f"Feature {i+1}" for i in range(len(importances))]

        if len(feature_names) != len(importances):
            feature_names = [f"Feature {i+1}" for i in range(len(importances))]

        importance_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importances
        }).sort_values("Importance", ascending=False).head(15)

        fig = px.bar(
            importance_df.sort_values("Importance"),
            x="Importance",
            y="Feature",
            orientation="h",
            color="Importance",
            color_continuous_scale=["#B9D8D2", "#168C83"],
            title="Top 15 Features Used by Random Forest"
        )
        fig.update_layout(height=550)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("This model does not expose built-in feature importance.")

    st.markdown("### Prediction Probability Summary")
    max_probabilities = probabilities.max(axis=1) * 100
    st.metric("Average Maximum Class Probability", f"{max_probabilities.mean():.2f}%")
    st.caption(
        "This is the average maximum predicted class probability. It is not the "
        "same as model accuracy and does not establish calibration."
    )

    st.info(
        "Feature importance describes how the fitted model uses features. It does "
        "not establish that a feature causes academic risk."
    )
    st.warning(
        "This app currently loads the Random Forest model. XGBoost and ANN comparison "
        "charts require their saved evaluation results or model artifacts to be connected."
    )

# =====================================================
# 13. PAGE 5: REPORTS & DATA
# =====================================================
elif selected_page == "📁 Reports & Data":
    st.markdown('<div class="main-title">Reports & Data</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Review uploaded records, predictions and export results.</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Uploaded Records", total_students)
    c2.metric("Model Input Features", len(FEATURES))
    c3.metric("Missing Input Cells", missing_cells)

    st.markdown("### Prediction Report")
    st.dataframe(results, use_container_width=True, hide_index=True)

    csv_data = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Prediction Report",
        data=csv_data,
        file_name="edupulse_ai_prediction_report.csv",
        mime="text/csv"
    )

    st.divider()
    st.markdown("### Original Uploaded Dataset")
    st.dataframe(uploaded_df, use_container_width=True, hide_index=True)

    with st.expander("View Data Quality Details"):
        st.write("Total rows:", len(uploaded_df))
        st.write("Total columns:", len(uploaded_df.columns))
        st.write("Missing model input cells:", missing_cells)

        missing_df = X.isna().sum().reset_index()
        missing_df.columns = ["Feature", "Missing Values"]
        missing_df = missing_df[missing_df["Missing Values"] > 0]

        if not missing_df.empty:
            st.dataframe(missing_df, use_container_width=True, hide_index=True)
        else:
            st.success("No missing values found in model input columns.")

# =====================================================
# 14. FOOTER
# =====================================================
st.divider()
st.caption(
    "EduPulse AI | Predictive Student Analytics & Early Academic Intervention Engine"
)
st.caption(
    "Prototype trained using synthetic data. Predictions should be reviewed by "
    "an academic mentor and are not a substitute for human judgement."
)
