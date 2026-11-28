import datetime
from fpdf import FPDF
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

# Import backend modular pipelines
from src.explainability import get_single_student_explanation, run_shap_explainability
from src.models import train_and_evaluate_models
from src.preprocessing import preprocess_pipeline


# ---------------------------------------------------------
# PDF GENERATOR HELPER FUNCTIONS
# ---------------------------------------------------------
def clean_pdf_text(text: str) -> str:
  """Removes non-Latin1 characters (emojis/special symbols) to prevent FPDF Unicode errors."""
  if not isinstance(text, str):
    text = str(text)
  text = (
      text.replace("🚨", "[CRITICAL]")
      .replace("⚠️", "[WARNING]")
      .replace("✅", "[OK]")
      .replace("🟢", "[LOW RISK]")
      .replace("→", "->")
      .replace("≥", ">=")
      .replace("≤", "<=")
      .replace("—", "-")
      .replace("–", "-")
      .replace("•", "*")
      .replace("📈", "")
      .replace("🌟", "")
      .replace("📧", "")
      .replace("📊", "")
      .replace("💡", "")
      .replace("📅", "")
      .replace("📚", "")
      .replace("💳", "")
      .replace("🧪", "")
      .replace("✨", "")
  )
  return text.encode("latin-1", "replace").decode("latin-1")


def generate_student_pdf_report(
    student_idx,
    prob_risk,
    risk_category,
    dataset_name,
    student_raw,
    display_df,
    advisor_actions,
    advisor_notes,
    counterfactual_summary=None,
):
  pdf = FPDF()
  pdf.add_page()
  pdf.set_auto_page_break(auto=False)

  # Header Banner
  pdf.set_fill_color(15, 23, 42)  # Dark Slate (#0F172A)
  pdf.rect(0, 0, 210, 26, "F")

  pdf.set_xy(10, 4.5)
  pdf.set_font("Helvetica", "B", 14)
  pdf.set_text_color(255, 255, 255)
  pdf.cell(0, 7, "STUDENT SUCCESS & EARLY WARNING CASE REPORT", ln=True, align="L")

  pdf.set_xy(10, 13)
  pdf.set_font("Helvetica", "", 8.5)
  pdf.set_text_color(148, 163, 184)
  clean_cohort = clean_pdf_text(dataset_name)
  pdf.cell(
      0,
      5,
      f"Evaluation Cohort: {clean_cohort} | Generated:"
      f" {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}",
      ln=True,
      align="L",
  )

  # Executive Summary & KPI Grid
  pdf.set_xy(10, 30)
  pdf.set_draw_color(226, 232, 240)
  pdf.set_fill_color(248, 250, 252)
  pdf.rect(10, 30, 190, 20, "DF")

  # Col 1: Student Record ID
  pdf.set_xy(14, 32.5)
  pdf.set_font("Helvetica", "B", 7.5)
  pdf.set_text_color(100, 116, 139)
  pdf.cell(50, 3.5, "STUDENT PROFILE", ln=True)
  pdf.set_x(14)
  pdf.set_font("Helvetica", "B", 9.5)
  pdf.set_text_color(15, 23, 42)
  pdf.cell(50, 5, clean_pdf_text(f"Record #{student_idx}"), ln=False)

  # Col 2: Predicted Risk Category
  pdf.set_xy(75, 32.5)
  pdf.set_font("Helvetica", "B", 7.5)
  pdf.set_text_color(100, 116, 139)
  pdf.cell(60, 3.5, "PREDICTED RISK TIER", ln=True)
  pdf.set_x(75)
  pdf.set_font("Helvetica", "B", 9)
  clean_category = clean_pdf_text(risk_category)
  if prob_risk >= 0.70:
    pdf.set_text_color(220, 38, 38)
  elif prob_risk >= 0.50:
    pdf.set_text_color(217, 119, 6)
  else:
    pdf.set_text_color(22, 163, 74)
  pdf.cell(60, 5, clean_category[:32], ln=False)

  # Col 3: Calculated Probability
  pdf.set_xy(142, 32.5)
  pdf.set_font("Helvetica", "B", 7.5)
  pdf.set_text_color(100, 116, 139)
  pdf.cell(50, 3.5, "DROPOUT PROBABILITY", ln=True)
  pdf.set_x(142)
  pdf.set_font("Helvetica", "B", 10.5)
  pdf.set_text_color(15, 23, 42)
  pdf.cell(50, 5, f"{prob_risk * 100:.1f}%", ln=True)

  # Footer Note Bar inside KPI box
  pdf.set_xy(14, 43.5)
  pdf.set_font("Helvetica", "I", 7.2)
  pdf.set_text_color(100, 116, 139)
  pdf.cell(
      0,
      4,
      "Automated early decision-support report for academic advising protocols.",
      ln=True,
  )

  # Local SHAP Risk Drivers Table
  pdf.set_xy(10, 53.5)
  pdf.set_font("Helvetica", "B", 10)
  pdf.set_text_color(15, 23, 42)
  pdf.cell(0, 5.5, "Primary Outcome Drivers (Local Feature Impact)", ln=True)

  pdf.set_fill_color(241, 245, 249)
  pdf.set_font("Helvetica", "B", 8)
  pdf.set_text_color(51, 65, 85)
  pdf.cell(85, 5, " Feature Description", border=1, fill=True)
  pdf.cell(55, 5, " Recorded Student Value", border=1, fill=True)
  pdf.cell(50, 5, " SHAP Impact Weight", border=1, fill=True, ln=True)

  pdf.set_font("Helvetica", "", 8)
  for _, row in display_df.iterrows():
    feature_name = clean_pdf_text(str(row["Friendly_Feature"]))[:42]
    recorded_val = clean_pdf_text(str(row["Formatted_Value"]))[:28]
    shap_val = float(row["SHAP_Contribution"])

    pdf.set_text_color(30, 41, 59)
    pdf.cell(85, 4.6, f" {feature_name}", border=1)
    pdf.cell(55, 4.6, f" {recorded_val}", border=1)

    if shap_val > 0:
      pdf.set_text_color(220, 38, 38)
      pdf.cell(50, 4.6, f" +{shap_val:.3f} (Escalates Risk)", border=1, ln=True)
    else:
      pdf.set_text_color(22, 163, 74)
      pdf.cell(50, 4.6, f" {shap_val:.3f} (Protective)", border=1, ln=True)

  # Counterfactual Scenario Simulation Summary (Integrated)
  pdf.ln(2.5)
  pdf.set_font("Helvetica", "B", 10)
  pdf.set_text_color(15, 23, 42)
  pdf.cell(0, 5.5, "Advising 'What-If' Simulation Summary", ln=True)

  pdf.set_fill_color(248, 250, 252)
  pdf.set_draw_color(203, 213, 225)
  pdf.set_font("Helvetica", "", 8)
  pdf.set_text_color(30, 41, 59)

  if counterfactual_summary:
    cf_base_pct = counterfactual_summary.get("baseline_risk_pct", prob_risk * 100)
    cf_sim_pct = counterfactual_summary.get("simulated_risk_pct", prob_risk * 100)
    cf_delta_pp = counterfactual_summary.get("delta_pp", 0.0)
    cf_tier_clean = clean_pdf_text(
        counterfactual_summary.get("simulated_tier", risk_category)
    )
    cf_changes_str = clean_pdf_text(
        counterfactual_summary.get("changes_summary", "Baseline record")
    )

    cf_line_1 = (
        f"Baseline Risk: {cf_base_pct:.1f}% -> Simulated Risk: {cf_sim_pct:.1f}% "
        f"({cf_delta_pp:+.1f} pp) | Simulated Tier: {cf_tier_clean}"
    )
    cf_line_2 = f"Simulated Adjustments: {cf_changes_str[:115]}"
    pdf.multi_cell(
        190, 4.3, f" {cf_line_1}\n {cf_line_2}", border=1, fill=True
    )
  else:
    pdf.cell(
        190,
        4.8,
        " No active scenario overrides recorded (Baseline profile evaluated).",
        border=1,
        fill=True,
        ln=True,
    )

  # Advisor Actions Log & Notes
  pdf.ln(2.5)
  pdf.set_font("Helvetica", "B", 10)
  pdf.set_text_color(15, 23, 42)
  pdf.cell(0, 5.5, "Advisory Action Log & Consultation Notes", ln=True)

  pdf.set_font("Helvetica", "B", 8)
  pdf.set_text_color(51, 65, 85)
  pdf.cell(0, 4.5, "Initiated Action Steps:", ln=True)

  pdf.set_font("Helvetica", "", 8)
  pdf.set_text_color(30, 41, 59)
  if len(advisor_actions) > 0:
    for act in advisor_actions[:4]:
      clean_act = clean_pdf_text(act)
      pdf.cell(0, 4.2, f"  [X]  {clean_act}", ln=True)
  else:
    pdf.cell(
        0,
        4.2,
        "  [ ] No specific intervention checkboxes selected during session.",
        ln=True,
    )

  pdf.ln(2)
  pdf.set_font("Helvetica", "B", 8)
  pdf.set_text_color(51, 65, 85)
  pdf.cell(0, 4.5, "Advisor Session Notes:", ln=True)

  pdf.set_font("Helvetica", "I", 8)
  pdf.set_text_color(71, 85, 105)
  notes_text = (
      clean_pdf_text(advisor_notes.strip())
      if advisor_notes and advisor_notes.strip()
      else "No consultation notes recorded for this session."
  )
  pdf.multi_cell(190, 4.2, f'"{notes_text[:240]}"', border=1)

  # Footer
  pdf.set_y(-10)
  pdf.set_font("Helvetica", "", 7.2)
  pdf.set_text_color(148, 163, 184)
  pdf.cell(
      0,
      5,
      "Confidential - For Academic Advising & Institutional Decision-Support |"
      " Single Page Report",
      align="C",
  )

  return bytes(pdf.output())


# ---------------------------------------------------------
# FEATURE DICTIONARY & HUMAN-READABLE MAPS
# ---------------------------------------------------------
FEATURE_MAP = {
    "marital_status": "Marital Status",
    "application_mode": "Application Mode",
    "application_order": "Application Preference Order",
    "course": "Degree Course Program",
    "daytime/evening_attendance": "Attendance Mode",
    "previous_qualification": "Previous Education Qualification",
    "previous_qualification_(grade)": "Previous Qualification Grade",
    "nacionality": "Nationality",
    "mothers_qualification": "Mother's Education Level",
    "fathers_qualification": "Father's Education Level",
    "mothers_occupation": "Mother's Occupation",
    "fathers_occupation": "Father's Occupation",
    "admission_grade": "University Admission Grade",
    "displaced": "Displaced / Living Away from Home",
    "educational_special_needs": "Special Educational Needs",
    "debtor": "Tuition Fee Debtor Status",
    "tuition_fees_up_to_date": "Tuition Fees Paid Up-to-Date",
    "gender": "Gender",
    "scholarship_holder": "Scholarship Holder Status",
    "age_at_enrollment": "Age at Enrollment",
    "international": "International Student Status",
    "curricular_units_1st_sem_(credited)": "1st Sem Credited Modules",
    "curricular_units_1st_sem_(enrolled)": "1st Sem Enrolled Modules",
    "curricular_units_1st_sem_(evaluations)": "1st Sem Total Evaluations",
    "curricular_units_1st_sem_(approved)": "1st Sem Approved Modules",
    "curricular_units_1st_sem_(grade)": "1st Sem Average Grade",
    "curricular_units_1st_sem_(without_evaluations)": (
        "1st Sem Modules Without Eval"
    ),
    "unemployment_rate": "Regional Unemployment Rate",
    "inflation_rate": "Inflation Rate",
    "gdp": "GDP Growth Index",
    "code_module": "Course Module Code",
    "code_presentation": "Semester Presentation Code",
    "region": "Geographic Region",
    "highest_education": "Highest Entry Qualification Level",
    "imd_band": "Index of Multiple Deprivation (Socioeconomic Band)",
    "age_band": "Age Category",
    "num_of_prev_attempts": "Previous Course Attempts",
    "studied_credits": "Total Enrolled Study Credits",
    "disability": "Disability Declared Status",
    "date_registration": "Registration Offset (Days)",
    "module_presentation_length": "Module Presentation Length",
    "early_vle_clicks": "Early VLE Interactions",
    "early_active_days": "Active Online Study Days (First 30 Days)",
    "early_assessments_submitted": "Early Assessment Submissions",
    "early_avg_score": "Early Assessment Average Score",
}

BINARY_LABELS = {
    "tuition_fees_up_to_date": {
        1: "Yes (Fully Paid)",
        0: "No (Outstanding Arrears)",
    },
    "scholarship_holder": {
        1: "Yes (Scholarship Recipient)",
        0: "No (Self-Funded)",
    },
    "displaced": {1: "Yes (Relocated Student)", 0: "No (Local Student)"},
    "debtor": {1: "Yes (Financial Debtor)", 0: "No (Clear)"},
    "educational_special_needs": {1: "Yes", 0: "No"},
    "gender": {1: "Male", 0: "Female"},
    "international": {1: "Yes (International)", 0: "No (Domestic)"},
    "daytime/evening_attendance": {
        1: "Daytime Attendance",
        0: "Evening Attendance",
    },
    "disability": {
        1: "Yes (Declared Disability)",
        0: "No Disability Declared",
    },
}

MARITAL_MAP = {
    1: "Single",
    2: "Married",
    3: "Widowed",
    4: "Divorced",
    5: "Facto Union",
    6: "Legally Separated",
}

COURSE_MAP = {
    33: "Biofuel Production Tech",
    171: "Animation & Multimedia",
    8014: "Social Service",
    9003: "Agronomy",
    9070: "Communication Design",
    9085: "Veterinary Nursing",
    9119: "Informatics Engineering",
    9130: "Equiniculture",
    9147: "Management",
    9238: "Social Service (Evening)",
    9254: "Tourism",
    9500: "Nursing",
    9556: "Oral Hygiene",
    9670: "Advertising & Marketing",
    9773: "Journalism & Communication",
    9853: "Basic Education",
    9991: "Management (Evening)",
}

APPLICATION_MODE_MAP = {
    1: "1st Phase - General Contingent",
    2: "Ordinance No. 612/93",
    5: "1st Phase - Special Contingent (Azores)",
    7: "Holders of Other Higher Courses",
    10: "Ordinance No. 854-B/99",
    15: "International Student (Bachelor)",
    16: "1st Phase - Special Contingent (Madeira)",
    17: "2nd Phase - General Contingent",
    18: "3rd Phase - General Contingent",
    26: "Ordinance No. 533-A/99 Item b2",
    27: "Ordinance No. 533-A/99 Item b3",
    39: "Over 23 Years Old Entrance",
    42: "Transfer",
    43: "Course Change",
    44: "Technological Specialization Diploma",
    51: "Change of Institution/Course",
    53: "Short Cycle Diploma Holder",
    57: "Change of Institution/Course (International)",
}

OCCUPATION_MAP = {
    0: "Student",
    1: "Executive / Top Management",
    2: "Specialist / Professional Services",
    3: "Intermediate Technical Staff",
    4: "Administrative Staff",
    5: "Personal Services & Security",
    6: "Farmers & Agricultural Workers",
    7: "Skilled Industry Worker",
    8: "Machine Operators & Assemblers",
    9: "Unskilled Worker",
    10: "Armed Forces Officer",
    90: "Other Occupation",
    99: "Unemployed / Unknown",
}

QUALIFICATION_MAP = {
    1: "Secondary Education (High School)",
    2: "Higher Education - Bachelor's Degree",
    3: "Higher Education - Master's Degree",
    4: "Higher Education - Doctorate (PhD)",
    5: "Frequency of Higher Education",
    6: "12th Year of Schooling - Not Completed",
    9: "11th Year of Schooling - Not Completed",
    10: "10th Year of Schooling - Not Completed",
    12: "Basic Education 3rd Cycle (9th Year)",
    14: "Basic Education 2nd Cycle (6th Year)",
    19: "Basic Education 1st Cycle (4th Year)",
    38: "Basic Education 1st Cycle (4th Year)",
    39: "Technological Specialization Course",
    40: "Higher Education - Degree (1st Cycle)",
    41: "Specialized Higher Studies",
    42: "Professional Higher Technical Course",
    43: "Higher Education - Master (2nd Cycle)",
    44: "Higher Education - Doctorate (3rd Cycle)",
}


def clean_feature_display_name(feature_name: str) -> str:
  if feature_name in FEATURE_MAP:
    return FEATURE_MAP[feature_name]
  if feature_name.startswith("region_"):
    return f"Region ({feature_name.replace('region_', '').replace('_', ' ')})"
  if feature_name.startswith("highest_education_"):
    return (
        "Prior Education"
        f" ({feature_name.replace('highest_education_', '').replace('_', ' ')})"
    )
  if feature_name.startswith("code_module_"):
    return f"Enrolled Module ({feature_name.replace('code_module_', '')})"
  if feature_name.startswith("code_presentation_"):
    return f"Semester Cohort ({feature_name.replace('code_presentation_', '')})"
  if feature_name.startswith("imd_band_"):
    return (
        "Socioeconomic IMD Band"
        f" ({feature_name.replace('imd_band_', '').replace('_', ' ')})"
    )
  if feature_name.startswith("age_band_"):
    return f"Age Group ({feature_name.replace('age_band_', '').replace('_', ' ')})"
  return feature_name.replace("_", " ").title()


def format_recorded_value(feature_name: str, val) -> str:
  if isinstance(val, (bool, np.bool_)):
    val = 1 if val else 0
  try:
    val_num = float(val)
    val_int = int(round(val_num))
  except (ValueError, TypeError):
    return str(val)

  if "_" in feature_name and val_int in [0, 1]:
    return "Yes" if val_int == 1 else "No"
  if feature_name in BINARY_LABELS and val_int in BINARY_LABELS[feature_name]:
    return BINARY_LABELS[feature_name][val_int]
  if feature_name == "marital_status" and val_int in MARITAL_MAP:
    return MARITAL_MAP[val_int]
  if feature_name == "application_mode" and val_int in APPLICATION_MODE_MAP:
    return APPLICATION_MODE_MAP[val_int]
  if feature_name == "course" and val_int in COURSE_MAP:
    return COURSE_MAP[val_int]
  if (
      feature_name in ["mothers_occupation", "fathers_occupation"]
      and val_int in OCCUPATION_MAP
  ):
    return OCCUPATION_MAP[val_int]
  if (
      feature_name
      in [
          "previous_qualification",
          "mothers_qualification",
          "fathers_qualification",
      ]
      and val_int in QUALIFICATION_MAP
  ):
    return QUALIFICATION_MAP[val_int]
  if "score" in feature_name or "grade" in feature_name:
    return (
        f"{val_num:.1f} / 100" if val_num > 20 else f"{val_num:.1f} / 20.0"
    )
  if "clicks" in feature_name:
    return f"{val_int:,} Clicks"
  if "active_days" in feature_name:
    return f"{val_int} Days"
  if "length" in feature_name or "registration" in feature_name:
    return f"{val_int} Days"
  if "credits" in feature_name:
    return f"{val_int} Credits"
  if "age_at_enrollment" in feature_name:
    return f"{val_int} Years Old"
  if feature_name in ["unemployment_rate", "inflation_rate", "gdp"]:
    return f"{val_num:.1f}%"
  return f"{val_num:.1f}" if val_num % 1 != 0 else f"{val_int}"


def filter_cohort_data(df_raw, y_series, selected_school, selected_year):
  filtered_df = df_raw.copy()
  filtered_y = y_series.copy()

  if selected_school != "All Academic Faculties":
    if "course" in filtered_df.columns:
      course_reverse_map = {v: k for k, v in COURSE_MAP.items()}
      if selected_school in course_reverse_map:
        target_code = course_reverse_map[selected_school]
        mask = filtered_df["course"] == target_code
        filtered_df = filtered_df[mask]
        filtered_y = filtered_y[mask]
    elif "code_module" in filtered_df.columns:
      mask = filtered_df["code_module"] == selected_school
      filtered_df = filtered_df[mask]
      filtered_y = filtered_y[mask]

  if selected_year != "All Cohorts":
    if "code_presentation" in filtered_df.columns:
      mask = filtered_df["code_presentation"] == selected_year
      filtered_df = filtered_df[mask]
      filtered_y = filtered_y[mask]

  return filtered_df, filtered_y


def calculate_percentile(val, series):
  try:
    return float((series < val).mean() * 100)
  except Exception:
    return 50.0


def get_risk_tier(prob, threshold):
  if prob >= 0.70:
    return "🚨 High Risk (Critical Alert)", "kpi-value-high"
  elif prob >= threshold:
    return "⚠️ Moderate Risk (Watchlist)", "kpi-value-med"
  else:
    return "✅ Low Risk (On Track)", "kpi-value-low"


def build_counterfactual_model_input(
    base_model_row: pd.DataFrame,
    base_raw_row: pd.Series,
    overrides_raw: dict,
    scaler,
    features: list,
) -> pd.DataFrame:
  """
  Applies simulated raw-scale feature changes while preserving baseline feature
  alignment in the preprocessed model input space.
  """
  sim_model_df = base_model_row.copy()

  changed_overrides = {}
  for col, new_val in overrides_raw.items():
    if col in base_raw_row.index:
      base_val = base_raw_row[col]
      try:
        if abs(float(new_val) - float(base_val)) > 1e-6:
          changed_overrides[col] = new_val
      except (ValueError, TypeError):
        if str(new_val) != str(base_val):
          changed_overrides[col] = new_val
    elif col in sim_model_df.columns:
      changed_overrides[col] = new_val

  if not changed_overrides:
    return sim_model_df[features]

  if (
      scaler is not None
      and hasattr(scaler, "transform")
      and hasattr(scaler, "feature_names_in_")
      and hasattr(scaler, "mean_")
      and hasattr(scaler, "scale_")
  ):
    scaler_cols = list(scaler.feature_names_in_)
    for col, new_val in changed_overrides.items():
      if col in scaler_cols and col in sim_model_df.columns:
        idx = scaler_cols.index(col)
        scale_val = scaler.scale_[idx]
        mean_val = scaler.mean_[idx]
        if scale_val != 0:
          sim_model_df[col] = (float(new_val) - float(mean_val)) / float(
              scale_val
          )
        else:
          sim_model_df[col] = 0.0
      elif col in sim_model_df.columns:
        sim_model_df[col] = new_val
  else:
    for col, new_val in changed_overrides.items():
      if col in sim_model_df.columns:
        sim_model_df[col] = new_val

  return sim_model_df[features]


def compute_shap_delta_df(
    explainer,
    base_model_row: pd.DataFrame,
    sim_model_row: pd.DataFrame,
    features: list,
    top_n: int = 5,
) -> pd.DataFrame:
  """Computes baseline vs. simulated SHAP contributions and delta per feature."""
  base_sv = explainer.shap_values(base_model_row)
  sim_sv = explainer.shap_values(sim_model_row)

  if isinstance(base_sv, list):
    base_arr = np.asarray(base_sv[-1])[0]
    sim_arr = np.asarray(sim_sv[-1])[0]
  else:
    base_arr = np.asarray(base_sv)[0]
    sim_arr = np.asarray(sim_sv)[0]

  delta_arr = sim_arr - base_arr
  df_delta = pd.DataFrame({
      "Feature": features,
      "Friendly_Feature": [clean_feature_display_name(f) for f in features],
      "Baseline_SHAP": base_arr,
      "Simulated_SHAP": sim_arr,
      "Delta_SHAP": delta_arr,
      "Abs_Delta": np.abs(delta_arr),
  })
  df_delta = (
      df_delta.sort_values(by="Abs_Delta", ascending=False).head(top_n).copy()
  )
  return df_delta


# ---------------------------------------------------------
# PAGE CONFIG & PROFESSIONAL EXECUTIVE CSS
# ---------------------------------------------------------
st.set_page_config(
    page_title="Institutional Student Success Analytics Portal",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    /* Global Light App Background */
    .stApp { background-color: #F8FAFC; color: #0F172A; }

    /* Sidebar Toggle Button Overrides */
    [data-testid="stSidebarCollapseButton"] {
        position: absolute !important;
        top: 0.8rem !important;
        right: 0.8rem !important;
        background-color: #F1F5F9 !important;
        color: #475569 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 6px !important;
        padding: 4px 8px !important;
        box-shadow: none !important;
    }

    [data-testid="stSidebarExpandButton"],
    [data-testid="collapsedControl"] {
        position: fixed !important;
        top: 14px !important;
        left: 14px !important;
        z-index: 999999 !important;
        background-color: #0F172A !important;
        color: #FFFFFF !important;
        border: 1px solid #334155 !important;
        border-radius: 8px !important;
        padding: 6px 10px !important;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2) !important;
    }

    [data-testid="stSidebarCollapseButton"]:hover {
        background-color: #E2E8F0 !important;
        color: #0F172A !important;
    }

    [data-testid="stSidebarExpandButton"]:hover,
    [data-testid="collapsedControl"]:hover {
        background-color: #1E293B !important;
        color: #38BDF8 !important;
    }

    [data-testid="stSidebarExpandButton"] svg,
    [data-testid="collapsedControl"] svg {
        fill: #FFFFFF !important;
        color: #FFFFFF !important;
    }

    /* Executive Light Sidebar Styling */
    [data-testid="stSidebar"] {
        background-color: #F8FAFC !important;
        border-right: 1px solid #E2E8F0 !important;
        padding-top: 1rem;
    }

    .sb-section-title {
        font-size: 0.85rem;
        font-weight: 700;
        color: #0F172A;
        text-transform: uppercase;
        letter-spacing: 0.5px;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .sb-subtext {
        font-size: 0.78rem;
        color: #64748B;
        margin-bottom: 0.8rem;
    }

    .sb-status-badge {
        background-color: #DCFCE7;
        color: #15803D;
        font-size: 0.7rem;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 12px;
        border: 1px solid #86EFAC;
        display: inline-block;
    }

    /* Executive Floating Header Banner */
    .inst-header {
        background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: #FFFFFF;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.08);
        margin-bottom: 1.25rem;
    }
    .inst-title { font-size: 1.75rem; font-weight: 800; margin: 0; color: #FFFFFF; letter-spacing: -0.5px; }
    .inst-subtitle { font-size: 0.88rem; color: #94A3B8; margin-top: 0.35rem; }

    /* Tab Bar Overrides */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #FFFFFF;
        padding: 6px 12px;
        border-radius: 10px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        margin-bottom: 1.5rem;
    }
    .stTabs [data-baseweb="tab"] {
        height: 40px;
        background-color: transparent;
        border-radius: 6px;
        color: #64748B;
        font-weight: 600;
        font-size: 0.88rem;
        padding: 0 16px;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #F1F5F9 !important;
        color: #0F172A !important;
        font-weight: 700 !important;
    }

    /* Elegant KPI Cards */
    .card-green-light {
        background-color: #ECFDF5;
        border: 1.5px solid #A7F3D0;
        color: #065F46;
        padding: 1.15rem 1.35rem;
        border-radius: 12px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.02);
    }
    .card-red-light {
        background-color: #FEF2F2;
        border: 1.5px solid #FECACA;
        color: #991B1B;
        padding: 1.15rem 1.35rem;
        border-radius: 12px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.02);
    }
    .metric-num-light { font-size: 2.1rem; font-weight: 800; line-height: 1.15; margin: 0.25rem 0; }
    .metric-label-light { font-size: 0.82rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.4px; }

    .governance-footer { background-color: #EFF6FF; border-left: 4px solid #2563EB; padding: 1rem; border-radius: 4px; margin-top: 2rem; font-size: 0.85rem; color: #1E40AF; }

    /* Modern What-If Simulator Cards */
    .sim-panel {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        margin-bottom: 1rem;
    }
    .sim-panel-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 1rem;
        padding-bottom: 0.65rem;
        border-bottom: 1px solid #F1F5F9;
    }
    .sim-step-title {
        font-size: 0.78rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #334155;
    }
    .sim-pill-neutral {
        background: #F1F5F9;
        color: #475569;
        border: 1px solid #E2E8F0;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .sim-pill-active {
        background: #EEF2FF;
        color: #3730A3;
        border: 1px solid #C7D2FE;
        font-size: 0.72rem;
        font-weight: 700;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .sim-lever-card {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .sim-score-box {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
    }
    .sim-tier-pill {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        margin-top: 0.35rem;
    }
    .sim-meter-track {
        position: relative;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        margin: 0.55rem 0 0.25rem 0;
    }
    .sim-meter-base {
        position: absolute;
        top: 0;
        left: 0;
        height: 10px;
        border-radius: 999px;
        background: #94A3B8;
        opacity: 0.45;
    }
    .sim-meter-sim {
        position: absolute;
        top: 0;
        left: 0;
        height: 10px;
        border-radius: 999px;
        transition: width 0.2s ease;
    }
    .sim-meter-thresh {
        position: absolute;
        top: -4px;
        width: 2px;
        height: 18px;
        background: #0F172A;
        z-index: 3;
    }
    .sim-insight-banner {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #3B82F6;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        font-size: 0.84rem;
        color: #1E293B;
        margin-top: 0.85rem;
    }
    </style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# EXECUTIVE HEADER BANNER
# ---------------------------------------------------------
st.markdown(
    """
    <div class="inst-header">
        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
            <div class="inst-title">🏛️ Explainable AI (XAI) Decision-Support Platform for Early Student Dropout & Support</div>
        </div>
        <div class="inst-subtitle">Explainable AI Decision-Support for Academic Advising & Retention | Explainable Artificial Intelligence Platform</div>
    </div>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# SIDEBAR CONTROL PANEL
# ---------------------------------------------------------
with st.sidebar:
  with st.container(border=True):
    st.markdown(
        '<div class="sb-section-title">🏛️ University Administration</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sb-subtext">Academic Affairs & Student Success</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sb-status-badge">● System Online</div>',
        unsafe_allow_html=True,
    )
    st.caption("Version: `v1.2 Candidate` | Core: `XGBoost + SHAP`")

  with st.container(border=True):
    st.markdown(
        '<div class="sb-section-title">📁 Cohort Selection</div>',
        unsafe_allow_html=True,
    )
    dataset_options = [
        "XYZ Metropolitan University (N=4,424)",
        "ABC Open University (N=32,593)",
    ]
    selected_dataset = st.selectbox(
        "Evaluation Cohort:", dataset_options, label_visibility="collapsed"
    )
    dataset_path = (
        "data/dataset.csv"
        if "XYZ" in selected_dataset or "UCI" in selected_dataset
        else "data/oulad_processed.csv"
    )
    st.caption(f"Active Source: `{dataset_path}`")

  with st.container(border=True):
    st.markdown(
        '<div class="sb-section-title">⚙️ Sensitivity Threshold</div>',
        unsafe_allow_html=True,
    )
    risk_threshold = st.slider(
        "High-Risk Trigger Threshold:",
        min_value=0.20,
        max_value=0.80,
        value=0.50,
        step=0.05,
        help=(
            "Lower thresholds increase advisor sensitivity to catch vulnerable"
            " students earlier."
        ),
    )
    st.caption(
        f"Alert Boundary: **Probability $\ge$ {int(risk_threshold * 100)}%**"
    )

  with st.container(border=True):
    st.markdown(
        '<div class="sb-section-title">🔒 Governance</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Administrative decision-support tool. All AI predictions must be"
        " human-verified by qualified academic advisors."
    )


# ---------------------------------------------------------
# PIPELINE LOADING
# ---------------------------------------------------------
@st.cache_resource
def load_pipeline(path: str):
  X_train, X_test, X_test_raw, y_train, y_test, scaler, features = (
      preprocess_pipeline(path)
  )
  results_df, trained_models = train_and_evaluate_models(
      X_train, X_test, y_train, y_test
  )

  X_test_raw = X_test_raw.loc[X_test.index].reset_index(drop=True)
  X_test = X_test.reset_index(drop=True)
  y_test = y_test.reset_index(drop=True)

  best_model = trained_models["XGBoost"]
  explainer, shap_values, mean_abs_shap = run_shap_explainability(
      best_model, X_train, X_test, features
  )

  mean_abs_shap["Friendly_Feature"] = mean_abs_shap["Feature"].map(
      clean_feature_display_name
  )

  return (
      X_train,
      X_test,
      X_test_raw,
      y_train,
      y_test,
      scaler,
      features,
      results_df,
      best_model,
      explainer,
      shap_values,
      mean_abs_shap,
  )


with st.spinner(f"Loading and processing {selected_dataset}..."):
  (
      X_train,
      X_test,
      X_test_raw,
      y_train,
      y_test,
      scaler,
      features,
      results_df,
      model,
      explainer,
      shap_values,
      mean_abs_shap,
  ) = load_pipeline(dataset_path)

# Modernized Tab Navigation
tab1, tab3 = st.tabs(
    ["📊 Institutional Overview", "👤 Individual Case Inspection"]
)

# ---------------------------------------------------------
# TAB 1: INSTITUTIONAL OVERVIEW
# ---------------------------------------------------------
with tab1:
  selected_school, selected_year = "All Academic Faculties", "All Cohorts"
  df_filtered, y_filtered = filter_cohort_data(
      X_test_raw, y_test, selected_school, selected_year
  )

  if len(df_filtered) == 0:
    st.warning(
        "⚠️ No student records match the selected Department/Cohort combination."
        " Showing full cohort statistics."
    )
    df_filtered, y_filtered = X_test_raw, y_test

  # Case-insensitive column lookup helper for X_test_raw
  col_lookup = {
      c.lower()
      .replace("(", "")
      .replace(")", "")
      .replace("[", "")
      .replace("]", "")
      .replace(" ", "_"): c
      for c in df_filtered.columns
  }

  def get_cohort_col(key: str):
    if key in df_filtered.columns:
      return df_filtered[key]
    norm = (
        key.lower()
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
        .replace(" ", "_")
    )
    if norm in col_lookup:
      return df_filtered[col_lookup[norm]]
    return None

  total_eval = len(y_filtered)
  dropout_cnt = int(y_filtered.sum())
  retained_cnt = total_eval - dropout_cnt
  retention_rate = (retained_cnt / total_eval) * 100 if total_eval > 0 else 0.0
  dropout_rate = (dropout_cnt / total_eval) * 100 if total_eval > 0 else 0.0

  # ---------------------------------------------------------
  # OVERVIEW HEADER, KPI ROW & DROPOUT-BY-GROUP ANALYSIS (REDESIGNED)
  # ---------------------------------------------------------
  st.markdown(
      """
      <style>
      .ov-head { display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:1rem 1.3rem; margin-bottom:1rem; box-shadow:0 1px 3px rgba(15,23,42,0.04); }
      .ov-eyebrow { font-size:0.72rem; font-weight:700; letter-spacing:0.07em; text-transform:uppercase; color:#64748B; }
      .ov-title { font-size:1.15rem; font-weight:800; color:#0F172A; margin-top:2px; }
      .ov-chips { display:flex; gap:8px; flex-wrap:wrap; }
      .ov-chip-info { background:#EFF6FF; color:#1E40AF; border:1px solid #BFDBFE; font-size:0.74rem; font-weight:700; padding:4px 12px; border-radius:999px; white-space:nowrap; }
      .ov-kpi { background:#FFFFFF; border:1px solid #E2E8F0; border-top:4px solid var(--accent, #64748B); border-radius:12px; padding:1rem 1.2rem; min-height:134px; box-sizing:border-box; box-shadow:0 1px 3px rgba(15,23,42,0.04); }
      .ov-kpi-label { font-size:0.73rem; font-weight:700; letter-spacing:0.06em; text-transform:uppercase; color:#64748B; }
      .ov-kpi-value { font-size:2.1rem; font-weight:800; line-height:1.15; color:#0F172A; margin:0.3rem 0 0.2rem 0; }
      .ov-kpi-sub { font-size:0.8rem; color:#475569; font-weight:500; line-height:1.35; }
      .ov-split { display:flex; height:14px; border-radius:999px; overflow:hidden; background:#E2E8F0; margin:1.1rem 0 0.4rem 0; }
      .ov-split-ret { background:#10B981; }
      .ov-split-drop { background:#EF4444; }
      .ov-split-legend { display:flex; justify-content:space-between; font-size:0.76rem; color:#475569; font-weight:600; }
      .ov-section { font-size:1.15rem; font-weight:800; color:#0F172A; margin:1.7rem 0 0.1rem 0; }
      .ov-section-sub { font-size:0.86rem; color:#64748B; margin-bottom:0.85rem; }
      .ov-seg { background:#FFFFFF; border:1px solid #E2E8F0; border-radius:12px; padding:1rem 1.2rem; min-height:270px; box-sizing:border-box; box-shadow:0 1px 3px rgba(15,23,42,0.04); }
      .ov-seg-title { font-size:0.74rem; font-weight:800; letter-spacing:0.07em; text-transform:uppercase; color:#334155; padding-bottom:0.6rem; border-bottom:1px solid #F1F5F9; }
      .ov-seg-row { padding:0.8rem 0; }
      .ov-seg-row + .ov-seg-row { border-top:1px solid #F1F5F9; }
      .ov-seg-top { display:flex; justify-content:space-between; align-items:baseline; gap:8px; }
      .ov-seg-name { font-size:0.88rem; font-weight:600; color:#1E293B; }
      .ov-seg-rate { font-size:1.45rem; font-weight:800; color:#0F172A; }
      .ov-bar { position:relative; height:8px; background:#EEF2F7; border-radius:999px; margin:0.45rem 0 0.4rem 0; }
      .ov-bar-fill { height:8px; border-radius:999px; }
      .ov-bar-mark { position:absolute; top:-4px; width:2px; height:16px; background:#0F172A; }
      .ov-seg-meta { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; font-size:0.76rem; color:#64748B; font-weight:500; }
      .ov-chip { display:inline-block; font-size:0.72rem; font-weight:700; padding:2px 9px; border-radius:999px; white-space:nowrap; }
      .ov-chip-bad { background:#FEE2E2; color:#991B1B; }
      .ov-chip-good { background:#DCFCE7; color:#166534; }
      .ov-chip-flat { background:#F1F5F9; color:#475569; }
      .ov-seg-foot { font-size:0.74rem; color:#94A3B8; padding-top:0.55rem; border-top:1px solid #F1F5F9; }
      .ov-insight { background:#F8FAFC; border:1px solid #E2E8F0; border-left:4px solid #3B82F6; border-radius:10px; padding:0.8rem 1rem; font-size:0.86rem; color:#1E293B; margin-top:0.9rem; }
      </style>
      """,
      unsafe_allow_html=True,
  )

  def _ov_html(markup: str) -> str:
    """Collapses indented HTML so Markdown never renders it as a code block."""
    return "".join(line.strip() for line in markup.strip().splitlines())

  # Model-flagged students (same cohort subset the risk charts below use)
  _ov_idx = df_filtered.index
  _ov_subset = (
      X_test.loc[_ov_idx]
      if (not _ov_idx.empty and _ov_idx.isin(X_test.index).all())
      else X_test
  )
  _ov_probs = model.predict_proba(_ov_subset)[:, 1]
  _ov_flagged = _ov_probs >= risk_threshold
  flagged_cnt = int(_ov_flagged.sum())
  flagged_pct = (flagged_cnt / len(_ov_probs) * 100) if len(_ov_probs) else 0.0
  _ov_y = np.asarray(y_filtered) == 1
  caught_cnt = (
      int((_ov_flagged & _ov_y).sum()) if len(_ov_y) == len(_ov_probs) else None
  )

  # ---- Cohort header ----
  st.markdown(
      _ov_html(f"""
      <div class="ov-head">
          <div>
              <div class="ov-eyebrow">Active evaluation cohort</div>
              <div class="ov-title">{selected_dataset}</div>
          </div>
          <div class="ov-chips">
              <span class="ov-chip-info">Held-out test split · N = {total_eval:,} students</span>
              <span class="ov-chip-info">Alert threshold · {int(risk_threshold * 100)}%</span>
          </div>
      </div>
      """),
      unsafe_allow_html=True,
  )

  # ---- KPI row ----
  def _ov_kpi(label, value, sub, accent):
    return _ov_html(f"""
        <div class="ov-kpi" style="--accent:{accent};">
            <div class="ov-kpi-label">{label}</div>
            <div class="ov-kpi-value">{value}</div>
            <div class="ov-kpi-sub">{sub}</div>
        </div>
        """)

  flagged_sub = f"{flagged_pct:.1f}% of students"
  if caught_cnt is not None:
    flagged_sub += f" · catches {caught_cnt:,} of {dropout_cnt:,} dropouts"

  k1, k2, k3, k4 = st.columns(4, gap="medium")
  with k1:
    st.markdown(
        _ov_kpi("Students evaluated", f"{total_eval:,}", "Held-out test students", "#64748B"),
        unsafe_allow_html=True,
    )
  with k2:
    st.markdown(
        _ov_kpi("Retained", f"{retained_cnt:,}", f"{retention_rate:.1f}% of students", "#10B981"),
        unsafe_allow_html=True,
    )
  with k3:
    st.markdown(
        _ov_kpi("Dropped out", f"{dropout_cnt:,}", f"{dropout_rate:.1f}% of students", "#EF4444"),
        unsafe_allow_html=True,
    )
  with k4:
    st.markdown(
        _ov_kpi(
            f"Flagged high-risk (≥ {int(risk_threshold * 100)}%)",
            f"{flagged_cnt:,}",
            flagged_sub,
            "#3B82F6",
        ),
        unsafe_allow_html=True,
    )

  # ---- Retained vs dropout split bar ----
  st.markdown(
      _ov_html(f"""
      <div class="ov-split">
          <div class="ov-split-ret" style="width:{retention_rate:.1f}%;"></div>
          <div class="ov-split-drop" style="width:{dropout_rate:.1f}%;"></div>
      </div>
      <div class="ov-split-legend">
          <span>Retained {retention_rate:.1f}%</span>
          <span>Dropped out {dropout_rate:.1f}%</span>
      </div>
      """),
      unsafe_allow_html=True,
  )

  # ---- Who is dropping out? (dropout rate within each group) ----
  st.markdown(
      _ov_html("""
      <div class="ov-section">Who is dropping out?</div>
      <div class="ov-section-sub">Dropout rate within each group of the held-out cohort. The dark tick on each bar marks the overall rate.</div>
      """),
      unsafe_allow_html=True,
  )

  OV_MIN_N = 30  # groups smaller than this are flagged as unreliable
  OV_SIG_PP = 3.0  # gap (percentage points) before a group is highlighted

  def _ov_series(key):
    s = get_cohort_col(key)
    return None if s is None else s.reset_index(drop=True)

  _ov_dimensions = []  # (title, [(label, mask), ...], unknown_count)

  g_s = _ov_series("gender")
  if g_s is not None:
    known = g_s.notna().to_numpy()
    male = g_s.isin([1, "1", "M", "Male", "male"]).to_numpy()
    _ov_dimensions.append((
        "Gender",
        [("Female students", known & ~male), ("Male students", known & male)],
        int((~known).sum()),
    ))

  a_s = _ov_series("age_at_enrollment")
  b_s = _ov_series("age_band")
  if a_s is not None:
    a_num = pd.to_numeric(a_s, errors="coerce")
    known = a_num.notna().to_numpy()
    trad = (a_num <= 21).to_numpy()
    _ov_dimensions.append((
        "Age at enrollment",
        [("Traditional (≤ 21 yrs)", known & trad), ("Mature (> 21 yrs)", known & ~trad)],
        int((~known).sum()),
    ))
  elif b_s is not None:
    known = b_s.notna().to_numpy()
    under = b_s.astype(str).str.contains("0-35", na=False).to_numpy()
    _ov_dimensions.append((
        "Age band",
        [("Under 35", known & under), ("35 and over", known & ~under)],
        int((~known).sum()),
    ))

  i_s = _ov_series("international")
  r_s = _ov_series("region")
  if i_s is not None:
    known = i_s.notna().to_numpy()
    intl = i_s.isin([1, "1", True, "Yes", "yes"]).to_numpy()
    _ov_dimensions.append((
        "Residency",
        [("Domestic students", known & ~intl), ("International students", known & intl)],
        int((~known).sum()),
    ))
  elif r_s is not None:
    known = r_s.notna().to_numpy()
    irl = r_s.astype(str).str.contains("Ireland", case=False, na=False).to_numpy()
    _ov_dimensions.append((
        "Region",
        [("Domestic (UK regions)", known & ~irl), ("Non-UK (Ireland)", known & irl)],
        int((~known).sum()),
    ))

  if not _ov_dimensions or len(_ov_y) != len(df_filtered):
    st.info(
        "Group breakdowns are unavailable: the cohort data has no recognizable"
        " gender, age or residency columns.",
        icon="ℹ️",
    )
  else:
    # Pre-compute every row so all bars can share one scale.
    _ov_cards = []
    _ov_all_rates = []
    for title, groups, unknown_n in _ov_dimensions:
      rows = []
      for label, mask in groups:
        n = int(mask.sum())
        drops = int((mask & _ov_y).sum())
        rate = (drops / n * 100) if n else None
        rows.append({"label": label, "n": n, "drops": drops, "rate": rate})
        if rate is not None:
          _ov_all_rates.append(rate)
      _ov_cards.append((title, rows, unknown_n))

    scale_max = float(
        min(100, max(40, int(np.ceil(max(_ov_all_rates + [dropout_rate]) / 10.0) * 10)))
    )
    overall_pos = dropout_rate / scale_max * 100

    def _ov_segment_card(title, rows, unknown_n):
      body = ""
      for row in rows:
        n, drops, rate = row["n"], row["drops"], row["rate"]
        if rate is None:
          body += _ov_html(f"""
              <div class="ov-seg-row">
                  <div class="ov-seg-top"><span class="ov-seg-name">{row['label']}</span><span class="ov-seg-rate">—</span></div>
                  <div class="ov-seg-meta"><span>No students in this group</span></div>
              </div>
              """)
          continue
        diff = rate - dropout_rate
        if n < OV_MIN_N:
          fill, chip = "#CBD5E1", '<span class="ov-chip ov-chip-flat">small group</span>'
        elif diff >= OV_SIG_PP:
          fill = "#EF4444"
          chip = f'<span class="ov-chip ov-chip-bad">▲ {diff:.1f} pp vs overall</span>'
        elif diff <= -OV_SIG_PP:
          fill = "#10B981"
          chip = f'<span class="ov-chip ov-chip-good">▼ {abs(diff):.1f} pp vs overall</span>'
        else:
          fill, chip = "#64748B", '<span class="ov-chip ov-chip-flat">≈ overall</span>'
        fill_w = min(100.0, rate / scale_max * 100)
        body += _ov_html(f"""
            <div class="ov-seg-row">
                <div class="ov-seg-top"><span class="ov-seg-name">{row['label']}</span><span class="ov-seg-rate">{rate:.1f}%</span></div>
                <div class="ov-bar">
                    <div class="ov-bar-fill" style="width:{fill_w:.1f}%; background:{fill};"></div>
                    <div class="ov-bar-mark" style="left:{overall_pos:.1f}%;"></div>
                </div>
                <div class="ov-seg-meta"><span>{drops:,} of {n:,} dropped out</span>{chip}</div>
            </div>
            """)
      foot = (
          f'<div class="ov-seg-foot">{unknown_n:,} students with no recorded value are excluded.</div>'
          if unknown_n
          else ""
      )
      return _ov_html(f'<div class="ov-seg"><div class="ov-seg-title">{title}</div>') + body + foot + "</div>"

    seg_cols = st.columns(len(_ov_cards), gap="medium")
    for col, (title, rows, unknown_n) in zip(seg_cols, _ov_cards):
      with col:
        st.markdown(_ov_segment_card(title, rows, unknown_n), unsafe_allow_html=True)

    # One-line takeaway among groups large enough to compare
    _ov_candidates = [
        (row["rate"], row["label"], title)
        for title, rows, _ in _ov_cards
        for row in rows
        if row["rate"] is not None and row["n"] >= OV_MIN_N
    ]
    if _ov_candidates:
      top_rate, top_label, top_title = max(_ov_candidates)
      gap = top_rate - dropout_rate
      if gap >= OV_SIG_PP:
        takeaway = (
            f"Highest dropout rate: <b>{top_label}</b> at <b>{top_rate:.1f}%</b>"
            f" ({gap:+.1f} pp vs the overall {dropout_rate:.1f}%)."
        )
      else:
        takeaway = (
            f"No group with at least {OV_MIN_N} students differs from the"
            f" overall dropout rate ({dropout_rate:.1f}%) by more than"
            f" {OV_SIG_PP:.0f} pp."
        )
      st.markdown(
          f'<div class="ov-insight">{takeaway}<br><span style="font-size:0.76rem; color:#64748B;">Descriptive comparison on the held-out sample; it does not show that a group characteristic causes dropout.</span></div>',
          unsafe_allow_html=True,
      )

  # ---------------------------------------------------------
  # RISK STRATIFICATION (REDESIGNED)
  # tiers -> probability distribution + model performance -> priority list
  # ---------------------------------------------------------
  st.markdown(
      """
      <style>
      .rs-tier-range { font-size:0.76rem; font-weight:700; color:#334155; margin-top:0.65rem; }
      .rs-tier-action { font-size:0.76rem; color:#64748B; margin-top:0.15rem; line-height:1.35; }
      .rs-note { font-size:0.76rem; color:#64748B; margin-top:0.6rem; }
      </style>
      """,
      unsafe_allow_html=True,
  )

  RS_CRITICAL_CUTOFF = 0.70  # single source of truth for the "High" tier

  if len(_ov_probs) > 0:
    rs_probs = np.asarray(_ov_probs, dtype=float)
    rs_n = len(rs_probs)
    rs_aligned = len(_ov_y) == rs_n

    # Tier boundaries: High starts at the critical cutoff, or at the alert
    # threshold if the sidebar slider is set higher, so tiers and counts
    # can never contradict each other.
    rs_alert = float(risk_threshold)
    rs_crit = max(RS_CRITICAL_CUTOFF, rs_alert)
    rs_high = rs_probs >= rs_crit
    rs_mod = (rs_probs >= rs_alert) & ~rs_high
    rs_low = rs_probs < rs_alert

    low_cnt, mod_cnt, high_cnt = int(rs_low.sum()), int(rs_mod.sum()), int(rs_high.sum())
    low_pct, mod_pct, high_pct = (c / rs_n * 100 for c in (low_cnt, mod_cnt, high_cnt))
    alert_txt = f"{rs_alert * 100:.0f}%"
    crit_txt = f"{rs_crit * 100:.0f}%"

    st.markdown(
        _ov_html(f"""
        <div class="ov-section">Risk stratification</div>
        <div class="ov-section-sub">Model predictions across the held-out cohort (N = {total_eval:,}). Alert threshold {alert_txt} · critical cutoff {crit_txt}.</div>
        """),
        unsafe_allow_html=True,
    )

    # ---- Tier proportion bar ----
    st.markdown(
        _ov_html(f"""
        <div class="ov-split" style="margin-top:0.2rem;">
            <div style="width:{low_pct:.2f}%; background:#10B981;"></div>
            <div style="width:{mod_pct:.2f}%; background:#F59E0B;"></div>
            <div style="width:{high_pct:.2f}%; background:#EF4444;"></div>
        </div>
        <div class="ov-split-legend">
            <span>Low {low_pct:.1f}%</span>
            <span>Moderate {mod_pct:.1f}%</span>
            <span>High {high_pct:.1f}%</span>
        </div>
        """),
        unsafe_allow_html=True,
    )

    # ---- Tier cards ----
    def _rs_tier_card(label, count, pct, range_txt, action, accent):
      return _ov_html(f"""
          <div class="ov-kpi" style="--accent:{accent}; min-height:178px;">
              <div class="ov-kpi-label">{label}</div>
              <div class="ov-kpi-value">{count:,}</div>
              <div class="ov-kpi-sub">{pct:.1f}% of students</div>
              <div class="rs-tier-range">{range_txt}</div>
              <div class="rs-tier-action">Suggested handling: {action}</div>
          </div>
          """)

    mod_range = (
        f"{alert_txt} to under {crit_txt}"
        if rs_crit > rs_alert
        else "No moderate band at this threshold"
    )
    st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)
    t1, t2, t3 = st.columns(3, gap="medium")
    with t1:
      st.markdown(
          _rs_tier_card("Low risk · on track", low_cnt, low_pct,
                        f"Below {alert_txt}", "routine monitoring", "#10B981"),
          unsafe_allow_html=True,
      )
    with t2:
      st.markdown(
          _rs_tier_card("Moderate risk · watchlist", mod_cnt, mod_pct,
                        mod_range, "advisor check-in", "#F59E0B"),
          unsafe_allow_html=True,
      )
    with t3:
      st.markdown(
          _rs_tier_card("High risk · critical", high_cnt, high_pct,
                        f"{crit_txt} and above", "priority outreach", "#EF4444"),
          unsafe_allow_html=True,
      )
    st.markdown(
        '<div class="rs-note">Suggested handling is a prompt for advisor'
        " judgment, not an automated decision.</div>",
        unsafe_allow_html=True,
    )

    # ---- Distribution + performance ----
    st.markdown(
        _ov_html("""
        <div class="ov-section">Predicted probability distribution</div>
        <div class="ov-section-sub">Each bar counts students by predicted dropout probability, colored by what actually happened. A well-separated model has red bars mostly to the right of the alert line.</div>
        """),
        unsafe_allow_html=True,
    )

    d_col, p_col = st.columns([1.6, 1], gap="large")

    with d_col:
      rs_bins = dict(start=0.0, end=1.0, size=0.05)
      fig_hist = go.Figure()
      if rs_aligned:
        fig_hist.add_trace(go.Histogram(
            x=rs_probs[~_ov_y], name="Retained", marker_color="#10B981", xbins=rs_bins,
        ))
        fig_hist.add_trace(go.Histogram(
            x=rs_probs[_ov_y], name="Dropped out", marker_color="#EF4444", xbins=rs_bins,
        ))
      else:
        fig_hist.add_trace(go.Histogram(
            x=rs_probs, name="All students", marker_color="#64748B", xbins=rs_bins,
        ))

      fig_hist.add_shape(
          type="line", x0=rs_alert, x1=rs_alert, y0=0, y1=1, yref="paper",
          line=dict(color="#0F172A", width=2, dash="dash"),
      )
      fig_hist.add_annotation(
          x=rs_alert, y=1, yref="paper", text=f"Alert {alert_txt}",
          showarrow=False, xanchor="left", yanchor="bottom",
          font=dict(size=11, color="#0F172A"),
      )
      if rs_crit > rs_alert:
        fig_hist.add_shape(
            type="line", x0=rs_crit, x1=rs_crit, y0=0, y1=1, yref="paper",
            line=dict(color="#B91C1C", width=1.5, dash="dot"),
        )
        fig_hist.add_annotation(
            x=rs_crit, y=1, yref="paper", text=f"Critical {crit_txt}",
            showarrow=False, xanchor="left", yanchor="bottom",
            font=dict(size=11, color="#B91C1C"),
        )
      fig_hist.update_layout(
          barmode="stack",
          bargap=0.05,
          height=330,
          margin=dict(l=10, r=10, t=30, b=10),
          paper_bgcolor="rgba(0,0,0,0)",
          plot_bgcolor="rgba(0,0,0,0)",
          legend=dict(orientation="h", yanchor="bottom", y=-0.32, xanchor="left", x=0),
          xaxis=dict(title="Predicted dropout probability", tickformat=".0%",
                     range=[0, 1], showgrid=False),
          yaxis=dict(title="Students", gridcolor="#F1F5F9"),
          font=dict(size=12, color="#334155"),
      )
      st.plotly_chart(fig_hist, use_container_width=True, config={"displayModeBar": False})

    with p_col:
      flagged_n = int((rs_probs >= rs_alert).sum())
      if rs_aligned and flagged_n > 0 and dropout_cnt > 0:
        tp = int(((rs_probs >= rs_alert) & _ov_y).sum())
        precision = tp / flagged_n * 100
        recall = tp / dropout_cnt * 100
        missed, false_alarms = dropout_cnt - tp, flagged_n - tp
        prec_txt, rec_txt = f"{precision:.1f}%", f"{recall:.1f}%"
        prec_w, rec_w = precision, recall
        prec_meta = f"{tp:,} of {flagged_n:,} flagged students dropped out"
        rec_meta = f"{tp:,} of {dropout_cnt:,} actual dropouts were flagged"
        foot = f"Missed dropouts: <b>{missed:,}</b> · False alarms: <b>{false_alarms:,}</b>"
      else:
        prec_txt = rec_txt = "—"
        prec_w = rec_w = 0.0
        prec_meta = rec_meta = "Not available for this selection"
        foot = "Not enough data to compute performance."

      def _rs_metric_row(name, value_txt, width, meta):
        return _ov_html(f"""
            <div class="ov-seg-row">
                <div class="ov-seg-top"><span class="ov-seg-name">{name}</span><span class="ov-seg-rate">{value_txt}</span></div>
                <div class="ov-bar"><div class="ov-bar-fill" style="width:{width:.1f}%; background:#3B82F6;"></div></div>
                <div class="ov-seg-meta"><span>{meta}</span></div>
            </div>
            """)

      st.markdown(
          _ov_html(f'<div class="ov-seg" style="min-height:0;"><div class="ov-seg-title">Model performance at {alert_txt} threshold</div>')
          + _rs_metric_row("Precision", prec_txt, prec_w, prec_meta)
          + _rs_metric_row("Recall", rec_txt, rec_w, rec_meta)
          + f'<div class="ov-seg-foot">{foot}</div></div>'
          + '<div class="rs-note">Lowering the threshold catches more dropouts'
          " (higher recall) at the cost of more false alarms (lower"
          " precision).</div>",
          unsafe_allow_html=True,
      )

    # ---- Priority list ----
    rs_order = np.argsort(-rs_probs, kind="stable")
    rs_tier_lbl = np.select([rs_high, rs_mod], ["High", "Moderate"], default="Low")
    rs_df = pd.DataFrame({
        "Student #": np.asarray(_ov_subset.index)[rs_order],
        "Predicted risk (%)": np.round(rs_probs[rs_order] * 100, 1),
        "Tier": rs_tier_lbl[rs_order],
        "Actual outcome": (
            np.where(_ov_y[rs_order], "Dropped out", "Retained")
            if rs_aligned
            else "n/a"
        ),
    })
    rs_flagged_df = rs_df[rs_probs[rs_order] >= rs_alert]

    st.markdown(
        _ov_html("""
        <div class="ov-section">Priority list</div>
        <div class="ov-section-sub">Highest predicted risk in the held-out cohort. Student # matches the number used in Case Inspection.</div>
        """),
        unsafe_allow_html=True,
    )
    st.dataframe(
        rs_df.head(10),
        hide_index=True,
        use_container_width=True,
        column_config={
            "Predicted risk (%)": st.column_config.ProgressColumn(
                "Predicted risk", min_value=0.0, max_value=100.0, format="%.1f%%"
            ),
        },
    )
    l_col, r_col = st.columns([3, 1.4], gap="medium", vertical_alignment="center")
    with l_col:
      st.caption(
          f"Showing the top {min(10, len(rs_df))} of {len(rs_flagged_df):,}"
          f" students flagged at the {alert_txt} threshold."
      )
    with r_col:
      st.download_button(
          "Download flagged students (CSV)",
          data=rs_flagged_df.to_csv(index=False).encode("utf-8"),
          file_name="flagged_students.csv",
          mime="text/csv",
          key="rs_flagged_csv",
          use_container_width=True,
          disabled=len(rs_flagged_df) == 0,
      )

# ---------------------------------------------------------
# TAB 3: INDIVIDUAL CASE INSPECTION & SEARCH
# ---------------------------------------------------------
with tab3:
  raw_cols = {
      c.lower()
      .replace("(", "")
      .replace(")", "")
      .replace("[", "")
      .replace("]", "")
      .replace(" ", "_"): c
      for c in X_test_raw.columns
  }

  def get_raw_col(target_key, default_val=0, student_raw=None):
    if student_raw is not None and target_key in student_raw:
      return student_raw[target_key]
    cleaned_target = (
        target_key.lower()
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
        .replace(" ", "_")
    )
    if cleaned_target in raw_cols and student_raw is not None:
      return student_raw[raw_cols[cleaned_target]]
    return default_val

  def get_raw_series(target_key):
    if target_key in X_test_raw.columns:
      return X_test_raw[target_key]
    cleaned_target = (
        target_key.lower()
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
        .replace(" ", "_")
    )
    if cleaned_target in raw_cols:
      return X_test_raw[raw_cols[cleaned_target]]
    return pd.Series([0] * len(X_test_raw))

  if "current_student_idx" not in st.session_state:
    st.session_state["current_student_idx"] = 0

  max_idx = len(X_test) - 1

  if st.session_state["current_student_idx"] > max_idx:
    st.session_state["current_student_idx"] = 0
  elif st.session_state["current_student_idx"] < 0:
    st.session_state["current_student_idx"] = max_idx

  def go_prev():
    current = st.session_state.get("current_student_idx", 0)
    new_idx = max(0, current - 1)
    st.session_state["current_student_idx"] = new_idx
    st.session_state["student_search_text_input"] = str(new_idx)

  def go_next():
    current = st.session_state.get("current_student_idx", 0)
    new_idx = min(max_idx, current + 1)
    st.session_state["current_student_idx"] = new_idx
    st.session_state["student_search_text_input"] = str(new_idx)

  def on_text_input_change():
    val = st.session_state.get("student_search_text_input", "").strip()
    if val.isdigit():
      idx_num = int(val)
      if 0 <= idx_num <= max_idx:
        st.session_state["current_student_idx"] = idx_num
      else:
        st.session_state["student_search_text_input"] = str(
            st.session_state["current_student_idx"]
        )
    else:
      st.session_state["student_search_text_input"] = str(
          st.session_state["current_student_idx"]
      )

  if "student_search_text_input" not in st.session_state:
    st.session_state["student_search_text_input"] = str(
        st.session_state["current_student_idx"]
    )

  st.session_state["student_search_text_input"] = str(
      st.session_state["current_student_idx"]
  )

  # Header & Search Control Suite
  st.markdown(
      """
        <div style="
            background-color: #FFFFFF; 
            border: 1px solid #E2E8F0; 
            border-radius: 10px; 
            padding: 1.25rem 1.5rem; 
            margin-bottom: 1.2rem; 
            box-shadow: 0 2px 4px rgba(0,0,0,0.03);
        ">
            <div style="font-size: 1.3rem; font-weight: 700; color: #0F172A; margin-bottom: 0.2rem;">
                👤 Individual Student Case Inspection
            </div>
            <div style="font-size: 0.88rem; color: #64748B; margin-bottom: 1rem;">
                Select a student record from the active <b>{}</b> cohort to analyze risk drivers, benchmarks, and intervention scenarios.
            </div>
        </div>
    """.format(selected_dataset),
      unsafe_allow_html=True,
  )

  c_search_box, c_prev, c_next = st.columns([2.5, 1.0, 1.0])

  with c_search_box:
    st.text_input(
        f"🔍 Enter Student Record ID (0 to {max_idx}):",
        key="student_search_text_input",
        on_change=on_text_input_change,
        help="Type an ID number and press Enter to switch records immediately.",
    )

  with c_prev:
    st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
    st.button(
        "◀️ Prev Record",
        on_click=go_prev,
        use_container_width=True,
        help="Load previous student record",
    )

  with c_next:
    st.markdown("<div style='margin-top: 28px;'></div>", unsafe_allow_html=True)
    st.button(
        "Next Record ▶️",
        on_click=go_next,
        use_container_width=True,
        help="Load next student record",
    )

  student_idx = st.session_state["current_student_idx"]
  student_data = X_test.iloc[[student_idx]].copy()
  student_raw = X_test_raw.iloc[student_idx]
  prob_risk = float(model.predict_proba(student_data)[0][1])
  actual_class = y_test.iloc[student_idx]

  st.markdown("<br>", unsafe_allow_html=True)

  # Executive Risk Summary KPI Cards
  risk_category, _ = get_risk_tier(prob_risk, risk_threshold)

  if prob_risk >= 0.70:
    badge_label = "CRITICAL ALERT"
    bg_color = "#FEF2F2"
    border_color = "#FCA5A5"
    accent_color = "#DC2626"
    icon = "🚨"
  elif prob_risk >= risk_threshold:
    badge_label = "MODERATE WATCHLIST"
    bg_color = "#FFFBEB"
    border_color = "#FDE68A"
    accent_color = "#D97706"
    icon = "⚠️"
  else:
    badge_label = "ON TRACK"
    bg_color = "#F0FDF4"
    border_color = "#86EFAC"
    accent_color = "#16A34A"
    icon = "🟢"

  col_kpi1, col_kpi2, col_kpi3 = st.columns(3)

  with col_kpi1:
    st.markdown(
        f"""
            <div style="
                background-color: {bg_color}; 
                border: 1.5px solid {border_color}; 
                padding: 1.25rem 1rem; 
                border-radius: 10px; 
                text-align: center; 
                box-shadow: 0 2px 4px rgba(0,0,0,0.04);
            ">
                <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px;">
                    Predicted Risk Classification
                </div>
                <div style="font-size: 1.25rem; font-weight: 800; color: {accent_color}; margin: 0.4rem 0 0.2rem 0;">
                    {icon} {risk_category.split('(')[0].replace('🚨', '').replace('⚠️', '').replace('✅', '').strip()}
                </div>
                <div style="font-size: 0.75rem; color: #475569; font-weight: 600;">
                    Status Tier: <span style="background-color: {accent_color}; color: white; padding: 2px 8px; border-radius: 12px; font-size: 0.68rem;">{badge_label}</span>
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

  with col_kpi2:
    st.markdown(
        f"""
            <div style="
                background-color: #FFFFFF; 
                border: 1.5px solid #E2E8F0; 
                padding: 1.25rem 1rem; 
                border-radius: 10px; 
                text-align: center; 
                box-shadow: 0 2px 4px rgba(0,0,0,0.04);
            ">
                <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px;">
                    Predicted Dropout Risk Score
                </div>
                <div style="font-size: 1.8rem; font-weight: 800; color: #0F172A; margin: 0.1rem 0;">
                    {prob_risk * 100:.1f}%
                </div>
                <div style="font-size: 0.75rem; color: #64748B;">
                    Model Confidence | Trigger Threshold: <b>{int(risk_threshold * 100)}%</b>
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

  with col_kpi3:
    status_title = (
        "At-Risk / Incomplete" if actual_class == 1 else "Graduated / Retained"
    )
    status_color = "#DC2626" if actual_class == 1 else "#16A34A"
    st.markdown(
        f"""
            <div style="
                background-color: #FFFFFF; 
                border: 1.5px solid #E2E8F0; 
                padding: 1.25rem 1rem; 
                border-radius: 10px; 
                text-align: center; 
                box-shadow: 0 2px 4px rgba(0,0,0,0.04);
            ">
                <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px;">
                    Historical Actual Outcome
                </div>
                <div style="font-size: 1.25rem; font-weight: 800; color: {status_color}; margin: 0.4rem 0 0.2rem 0;">
                    {status_title}
                </div>
                <div style="font-size: 0.75rem; color: #64748B;">
                    Dataset Ground Truth Classification
                </div>
            </div>
        """,
        unsafe_allow_html=True,
    )

  st.markdown("<br>", unsafe_allow_html=True)

  # Peer Cohort Benchmarks & Interaction Profile
  st.markdown("#### 📊 Peer Cohort Benchmarks & Interaction Profile")
  st.caption(
      "Student performance metrics evaluated against institutional cohort"
      " distributions."
  )

  if "XYZ" in selected_dataset or "UCI" in selected_dataset:
    grade_series = get_raw_series("curricular_units_1st_sem_(grade)")
    grade_val = float(
        get_raw_col("curricular_units_1st_sem_(grade)", 0, student_raw)
    )
    grade_pct = calculate_percentile(grade_val, grade_series)
    grade_mean = grade_series.mean() if len(grade_series) > 0 else 11.5

    eval_series = get_raw_series("curricular_units_1st_sem_(evaluations)")
    eval_val = float(
        get_raw_col("curricular_units_1st_sem_(evaluations)", 0, student_raw)
    )
    eval_pct = calculate_percentile(eval_val, eval_series)
    eval_mean = eval_series.mean() if len(eval_series) > 0 else 6.0

    tuition_val = get_raw_col("tuition_fees_up_to_date", 1, student_raw)
    tuition_is_paid = tuition_val in [1, "1", True]
    tuition_status = (
        "Paid Up-to-Date" if tuition_is_paid else "Arrears Outstanding"
    )

    age_val = get_raw_col("age_at_enrollment", 20, student_raw)

    def get_pct_badge(pct):
      if pct < 25:
        return (
            '<span style="background:#FEE2E2; color:#DC2626; padding:2px 8px;'
            ' border-radius:12px; font-weight:700; font-size:0.72rem;">🚨'
            f" Bottom {pct:.0f}% of Class</span>"
        )
      elif pct < 50:
        return (
            '<span style="background:#FEF3C7; color:#D97706; padding:2px 8px;'
            ' border-radius:12px; font-weight:700; font-size:0.72rem;">⚠️'
            f" Below Average ({pct:.0f}th)</span>"
        )
      else:
        return (
            '<span style="background:#DCFCE7; color:#16A34A; padding:2px 8px;'
            ' border-radius:12px; font-weight:700; font-size:0.72rem;">🟢 Top'
            f" {100-pct:.0f}% of Class</span>"
        )

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)

    with p_col1:
      st.markdown(
          f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase;">1st Sem Avg Grade</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0;">{grade_val:.1f} / 20</div>
                    <div style="margin-bottom: 0.4rem;">{get_pct_badge(grade_pct)}</div>
                    <div style="font-size: 0.72rem; color: #94A3B8;">Cohort Mean: {grade_mean:.1f} / 20</div>
                </div>
            """,
          unsafe_allow_html=True,
      )

    with p_col2:
      st.markdown(
          f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Evaluations Taken</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0;">{int(eval_val)} Exams</div>
                    <div style="margin-bottom: 0.4rem;">{get_pct_badge(eval_pct)}</div>
                    <div style="font-size: 0.72rem; color: #94A3B8;">Cohort Mean: {eval_mean:.1f} Exams</div>
                </div>
            """,
          unsafe_allow_html=True,
      )

    with p_col3:
      t_bg = "#F0FDF4" if tuition_is_paid else "#FEF2F2"
      t_border = "#86EFAC" if tuition_is_paid else "#FCA5A5"
      t_text = "#16A34A" if tuition_is_paid else "#DC2626"
      t_badge = "CLEAR" if tuition_is_paid else "ALERT: UNPAID"

      st.markdown(
          f"""
                <div style="background-color: {t_bg}; border: 1px solid {t_border}; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Tuition Status</div>
                    <div style="font-size: 1.15rem; font-weight: 800; color: {t_text}; margin: 0.4rem 0;">{tuition_status}</div>
                    <div style="margin-bottom: 0.2rem;">
                        <span style="background-color: {t_text}; color: white; padding: 2px 8px; border-radius: 12px; font-weight: 700; font-size: 0.68rem;">{t_badge}</span>
                    </div>
                    <div style="font-size: 0.72rem; color: #64748B; margin-top:0.3rem;">Bursar Clearance Verified</div>
                </div>
            """,
          unsafe_allow_html=True,
      )

    with p_col4:
      st.markdown(
          f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Enrollment Age</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0;">{int(age_val)} Yrs</div>
                    <div style="margin-bottom: 0.4rem;">
                        <span style="background:#F1F5F9; color:#475569; padding:2px 8px; border-radius:12px; font-weight:700; font-size:0.72rem;">Mature Student</span>
                    </div>
                    <div style="font-size: 0.72rem; color: #94A3B8;">Age Band Analysis</div>
                </div>
            """,
          unsafe_allow_html=True,
      )
  else:
    vle_series = get_raw_series("early_vle_clicks")
    vle_val = float(get_raw_col("early_vle_clicks", 0, student_raw))
    vle_pct = calculate_percentile(vle_val, vle_series)

    days_series = get_raw_series("early_active_days")
    days_val = float(get_raw_col("early_active_days", 0, student_raw))
    days_pct = calculate_percentile(days_val, days_series)

    score_series = get_raw_series("early_avg_score")
    score_val = float(get_raw_col("early_avg_score", 0, student_raw))
    score_pct = calculate_percentile(score_val, score_series)

    attempts_val = get_raw_col("num_of_prev_attempts", 0, student_raw)

    def get_pct_badge(pct):
      if pct < 25:
        return (
            '<span style="background:#FEE2E2; color:#DC2626; padding:2px 8px;'
            ' border-radius:12px; font-weight:700; font-size:0.72rem;">🚨'
            f" Bottom {pct:.0f}%</span>"
        )
      elif pct < 50:
        return (
            '<span style="background:#FEF3C7; color:#D97706; padding:2px 8px;'
            ' border-radius:12px; font-weight:700; font-size:0.72rem;">⚠️'
            f" Below Avg ({pct:.0f}th)</span>"
        )
      else:
        return (
            '<span style="background:#DCFCE7; color:#16A34A; padding:2px 8px;'
            ' border-radius:12px; font-weight:700; font-size:0.72rem;">🟢 Top'
            f" {100-pct:.0f}%</span>"
        )

    p_col1, p_col2, p_col3, p_col4 = st.columns(4)

    with p_col1:
      st.markdown(
          f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase;">VLE Interactions</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0;">{int(vle_val):,} Clicks</div>
                    <div>{get_pct_badge(vle_pct)}</div>
                </div>
            """,
          unsafe_allow_html=True,
      )

    with p_col2:
      st.markdown(
          f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Active Days (Wk 1-4)</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0;">{int(days_val)} Days</div>
                    <div>{get_pct_badge(days_pct)}</div>
                </div>
            """,
          unsafe_allow_html=True,
      )

    with p_col3:
      st.markdown(
          f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Early Assessment Avg</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0;">{score_val:.1f} / 100</div>
                    <div>{get_pct_badge(score_pct)}</div>
                </div>
            """,
          unsafe_allow_html=True,
      )

    with p_col4:
      st.markdown(
          f"""
                <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 1rem; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center;">
                    <div style="font-size: 0.75rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Previous Attempts</div>
                    <div style="font-size: 1.6rem; font-weight: 800; color: #0F172A; margin: 0.2rem 0;">{int(attempts_val)} Attempts</div>
                    <div><span style="background:#F1F5F9; color:#475569; padding:2px 8px; border-radius:12px; font-weight:700; font-size:0.72rem;">Course History</span></div>
                </div>
            """,
          unsafe_allow_html=True,
      )

  st.markdown("<br>", unsafe_allow_html=True)

  col_table, col_action = st.columns([1.6, 1])

  with col_table:
    st.markdown("#### 🎯 Primary Drivers of Predicted Outcome")
    st.caption(
        "Top underlying factors contributing to this student's risk assessment."
    )

    local_exp = get_single_student_explanation(
        explainer, shap_values, X_test, X_test_raw, student_idx
    )
    local_exp["Friendly_Feature"] = local_exp["Feature"].map(
        clean_feature_display_name
    )

    display_df = local_exp[
        ["Friendly_Feature", "Feature", "Raw_Value", "SHAP_Contribution"]
    ].head(6).copy()
    display_df["Formatted_Value"] = display_df.apply(
        lambda row: format_recorded_value(row["Feature"], row["Raw_Value"]),
        axis=1,
    )

    plot_df = display_df.sort_values(by="SHAP_Contribution", ascending=True)
    text_labels = [
        f" {row['Formatted_Value']} ({row['SHAP_Contribution']:+.2f})"
        for _, row in plot_df.iterrows()
    ]
    bar_colors = [
        "#EF4444" if val > 0 else "#10B981"
        for val in plot_df["SHAP_Contribution"]
    ]

    fig_shap = go.Figure(
        go.Bar(
            x=plot_df["SHAP_Contribution"],
            y=plot_df["Friendly_Feature"],
            orientation="h",
            marker=dict(color=bar_colors),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
        )
    )

    fig_shap.update_layout(
        title=dict(
            text=(
                "<b>Factor Impact Direction</b> (⬅️ Reduces Risk | Increases Risk"
                " ➡️)"
            ),
            font=dict(size=12, color="#475569"),
        ),
        xaxis=dict(
            title="Calculated SHAP Impact Score",
            zeroline=True,
            zerolinewidth=2,
            zerolinecolor="#64748B",
            showgrid=True,
            gridcolor="#F1F5F9",
            range=[
                plot_df["SHAP_Contribution"].min() - 0.8,
                plot_df["SHAP_Contribution"].max() + 0.8,
            ],
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=11, color="#1E293B")),
        height=280,
        margin=dict(l=10, r=90, t=35, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig_shap, use_container_width=True)

    risk_accelerators = display_df[display_df["SHAP_Contribution"] > 0].head(3)
    risk_mitigators = display_df[display_df["SHAP_Contribution"] <= 0].head(3)

    c_risk, c_safe = st.columns(2)

    with c_risk:
      st.markdown(
          """
                <div style="background-color: #FEF2F2; border-left: 4px solid #EF4444; padding: 0.85rem; border-radius: 6px; margin-bottom: 0.5rem;">
                    <div style="font-weight: 700; color: #991B1B; font-size: 0.9rem; margin-bottom: 0.4rem;">
                        🚨 Key Risk Escalation Factors
                    </div>
            """,
          unsafe_allow_html=True,
      )

      if len(risk_accelerators) > 0:
        for _, row in risk_accelerators.iterrows():
          st.markdown(
              f"<div style='font-size:0.83rem; margin-bottom:0.3rem;"
              f" color:#1E293B;'>• <b>{row['Friendly_Feature']}</b>:"
              " <span style='background:#FEE2E2; color:#991B1B; padding:2px"
              f" 6px; border-radius:4px; font-weight:600;'>{row['Formatted_Value']}</span></div>",
              unsafe_allow_html=True,
          )
      else:
        st.markdown(
            "<div style='font-size:0.83rem; color:#64748B;'>No major risk"
            " factors identified.</div>",
            unsafe_allow_html=True,
        )

      st.markdown("</div>", unsafe_allow_html=True)

    with c_safe:
      st.markdown(
          """
                <div style="background-color: #F0FDF4; border-left: 4px solid #10B981; padding: 0.85rem; border-radius: 6px; margin-bottom: 0.5rem;">
                    <div style="font-weight: 700; color: #166534; font-size: 0.9rem; margin-bottom: 0.4rem;">
                        🛡️ Key Protective Indicators
                    </div>
            """,
          unsafe_allow_html=True,
      )

      if len(risk_mitigators) > 0:
        for _, row in risk_mitigators.iterrows():
          st.markdown(
              f"<div style='font-size:0.83rem; margin-bottom:0.3rem;"
              f" color:#1E293B;'>• <b>{row['Friendly_Feature']}</b>:"
              " <span style='background:#DCFCE7; color:#166534; padding:2px"
              f" 6px; border-radius:4px; font-weight:600;'>{row['Formatted_Value']}</span></div>",
              unsafe_allow_html=True,
          )
      else:
        st.markdown(
            "<div style='font-size:0.83rem; color:#64748B;'>No major"
            " protective indicators found.</div>",
            unsafe_allow_html=True,
        )

      st.markdown("</div>", unsafe_allow_html=True)

  with col_action:
    st.markdown("#### 📋 Recommended Advisory Actions")
    st.caption(
        "Actionable intervention steps based on predicted student risk tier."
    )

    advisor_actions_logged = []

    if prob_risk >= 0.70:
      st.error("🚨 **CRITICAL RISK (Immediate Action Required)**")
      if st.checkbox(
          "🚨 **Send Alert** to Academic Success Advisor",
          value=True,
          key=f"act1_{student_idx}",
      ):
        advisor_actions_logged.append("Send Alert to Academic Success Advisor")
      if st.checkbox(
          "📅 **Schedule Meeting** with Student (within 3 days)",
          value=False,
          key=f"act2_{student_idx}",
      ):
        advisor_actions_logged.append(
            "Schedule Meeting with Student (within 3 days)"
        )
      if st.checkbox(
          "📚 **Assign Peer Tutor** for Core Subjects",
          value=False,
          key=f"act3_{student_idx}",
      ):
        advisor_actions_logged.append("Assign Peer Tutor for Core Subjects")
      if st.checkbox(
          "💳 **Contact Financial Aid** regarding Tuition Status",
          value=False,
          key=f"act4_{student_idx}",
      ):
        advisor_actions_logged.append(
            "Contact Financial Aid regarding Tuition Status"
        )
    elif prob_risk >= risk_threshold:
      st.warning("⚠️ **MODERATE RISK (Watchlist)**")
      if st.checkbox(
          "📧 **Send Check-in Email** to Student",
          value=True,
          key=f"act1_{student_idx}",
      ):
        advisor_actions_logged.append("Send Check-in Email to Student")
      if st.checkbox(
          "📊 **Flag Profile** for Mid-Term Review",
          value=False,
          key=f"act2_{student_idx}",
      ):
        advisor_actions_logged.append("Flag Profile for Mid-Term Review")
      if st.checkbox(
          "💡 **Recommend Study Skills** & Writing Workshop",
          value=False,
          key=f"act3_{student_idx}",
      ):
        advisor_actions_logged.append(
            "Recommend Study Skills & Writing Workshop"
        )
    else:
      st.success("🟢 **LOW RISK (On Track)**")
      if st.checkbox(
          "📈 **Routine Check** at End of Term",
          value=True,
          key=f"act1_{student_idx}",
      ):
        advisor_actions_logged.append("Routine Check at End of Term")
      if st.checkbox(
          "🌟 **Invite to Mentorship** / Leadership Program",
          value=False,
          key=f"act2_{student_idx}",
      ):
        advisor_actions_logged.append(
            "Invite to Mentorship / Leadership Program"
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("**Advisor Consultation Notes:**")
    notes_key = f"notes_input_{student_idx}"
    advisor_notes = st.text_area(
        "Record session notes:",
        placeholder=(
            "e.g., Student agreed to attend peer tutoring on Tuesdays at 2 PM..."
        ),
        height=90,
        key=notes_key,
        help=(
            "Press Ctrl+Enter or click 'Save / Apply Notes to Report' before"
            " exporting the PDF."
        ),
    )

    current_notes = st.session_state.get(notes_key, advisor_notes) or ""
    if st.button(
        "💾 Save / Apply Notes to Report",
        key=f"save_notes_{student_idx}",
        use_container_width=True,
    ):
      st.toast("Notes saved to PDF report.")

    st.markdown("<br>", unsafe_allow_html=True)
    pdf_download_slot = st.empty()

  # ---------------------------------------------------------
  # WHAT-IF SCENARIO SIMULATOR (REDESIGNED)
  # Layout: header -> quick scenarios -> levers (left) | impact (right)
  #         -> driver shifts (ΔSHAP)
  # ---------------------------------------------------------
  cf_pdf_payload = st.session_state.get(f"cf_pdf_payload_{student_idx}")

  st.markdown(
      """
      <style>
      .wi-head { display:flex; justify-content:space-between; align-items:flex-start; gap:12px; flex-wrap:wrap; margin-bottom:0.35rem; }
      .wi-title { font-size:1.2rem; font-weight:800; color:#0F172A; letter-spacing:-0.01em; }
      .wi-sub { font-size:0.86rem; color:#64748B; margin-top:2px; }
      .wi-pill { display:inline-block; background:#F1F5F9; color:#475569; border:1px solid #E2E8F0; font-size:0.74rem; font-weight:700; padding:4px 12px; border-radius:999px; white-space:nowrap; }
      .wi-pill-on { background:#EFF6FF; color:#1D4ED8; border-color:#BFDBFE; }
      .wi-label { font-size:0.72rem; font-weight:800; letter-spacing:0.07em; text-transform:uppercase; color:#64748B; margin:0.7rem 0 0.4rem 0; }
      .wi-result { border:1px solid; border-radius:14px; padding:1.1rem 1.3rem; }
      .wi-result-top { display:flex; justify-content:space-between; align-items:center; gap:10px; flex-wrap:wrap; }
      .wi-result-cap { font-size:0.74rem; font-weight:700; text-transform:uppercase; letter-spacing:0.05em; opacity:0.85; }
      .wi-big { font-size:2.8rem; font-weight:800; line-height:1.05; margin:0.2rem 0 0.4rem 0; }
      .wi-chip { display:inline-block; font-size:0.78rem; font-weight:700; padding:3px 10px; border-radius:999px; }
      .wi-chip-good { background:#DCFCE7; color:#166534; }
      .wi-chip-bad { background:#FEE2E2; color:#991B1B; }
      .wi-chip-flat { background:#E2E8F0; color:#475569; }
      .wi-tier { display:inline-block; font-size:0.8rem; font-weight:700; padding:4px 11px; border-radius:999px; background:rgba(255,255,255,0.75); border:1px solid currentColor; }
      .wi-meter { position:relative; height:12px; background:rgba(15,23,42,0.08); border-radius:999px; margin:1.1rem 0 0.55rem 0; }
      .wi-meter-base { position:absolute; top:0; left:0; height:12px; border-radius:999px; background:#94A3B8; opacity:0.5; }
      .wi-meter-sim { position:absolute; top:0; left:0; height:12px; border-radius:999px; transition:width 0.25s ease; }
      .wi-meter-th { position:absolute; top:-5px; width:2px; height:22px; background:#0F172A; }
      .wi-legend { display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; font-size:0.74rem; color:#475569; font-weight:600; }
      .wi-insight { background:#F8FAFC; border:1px solid #E2E8F0; border-left:4px solid #3B82F6; border-radius:10px; padding:0.75rem 0.95rem; font-size:0.84rem; color:#1E293B; margin-top:0.8rem; }
      </style>
      """,
      unsafe_allow_html=True,
  )

  def _wi_html(markup: str) -> str:
    """Collapses indented HTML so Markdown never renders it as a code block."""
    return "".join(line.strip() for line in markup.strip().splitlines())

  is_xyz_cohort = "XYZ" in selected_dataset or "UCI" in selected_dataset
  wi_token = f"{dataset_path}_{student_idx}"

  def _wi_key(lever_id):
    return f"wi_{lever_id}_{wi_token}"

  # ---- Cohort-specific levers & quick scenarios (single shared UI below) ----
  if is_xyz_cohort:
    wi_base_tuition = bool(
        get_raw_col("tuition_fees_up_to_date", 1, student_raw) in [1, "1", True]
    )
    wi_base_grade = round(
        float(
            np.clip(
                float(
                    get_raw_col(
                        "curricular_units_1st_sem_(grade)", 10.0, student_raw
                    )
                ),
                0.0,
                20.0,
            )
        ),
        2,
    )
    wi_intro = "tuition status and academic performance"
    wi_levers = [
        {
            "id": "tuition",
            "raw": "tuition_fees_up_to_date",
            "hint": ["tuition"],
            "kind": "toggle",
            "label": "Tuition fees paid up to date",
            "short": "Tuition",
            "base": wi_base_tuition,
            "fmt": lambda v: "Paid up to date" if v else "In arrears",
            "dfmt": lambda v: "changed",
            "cast": lambda v: int(bool(v)),
            "help": "Turn on if tuition is fully paid. Off simulates outstanding arrears.",
        },
        {
            "id": "grade",
            "raw": "curricular_units_1st_sem_(grade)",
            "hint": ["grade"],
            "kind": "slider",
            "label": "1st semester average grade (0–20)",
            "short": "1st Sem Grade",
            "base": wi_base_grade,
            "min": 0.0,
            "max": 20.0,
            "step": 0.25,
            "tol": 0.01,
            "fmt": lambda v: f"{float(v):.2f}",
            "dfmt": lambda v, b=wi_base_grade: f"{float(v) - b:+.2f} pts",
            "cast": float,
            "help": "Average grade across 1st semester modules, on the 0–20 scale.",
        },
    ]
    wi_grade_up = round(min(20.0, wi_base_grade + 2.0), 2)
    wi_presets = [
        {
            "label": "Tuition paid",
            "help": "Mark tuition as paid up to date.",
            "set": {"tuition": True},
        },
        {
            "label": "Tuition unpaid",
            "help": "Simulate outstanding fee arrears.",
            "set": {"tuition": False},
        },
        {
            "label": "Grade +2.0",
            "help": "Raise the 1st semester grade by 2.0 points.",
            "set": {"grade": wi_grade_up},
        },
        {
            "label": "Combined support",
            "help": "Tuition paid and grade +2.0 points.",
            "set": {"tuition": True, "grade": wi_grade_up},
        },
    ]
  else:
    wi_base_clicks = int(
        np.clip(int(get_raw_col("early_vle_clicks", 100, student_raw)), 0, 3000)
    )
    wi_base_score = round(
        float(
            np.clip(
                float(get_raw_col("early_avg_score", 50.0, student_raw)),
                0.0,
                100.0,
            )
        ),
        1,
    )
    wi_intro = "online engagement and early assessment performance"
    wi_levers = [
        {
            "id": "clicks",
            "raw": "early_vle_clicks",
            "hint": ["vle", "click"],
            "kind": "slider",
            "label": "Early VLE interactions (clicks)",
            "short": "VLE Clicks",
            "base": wi_base_clicks,
            "min": 0,
            "max": 3000,
            "step": 50,
            "tol": 1,
            "fmt": lambda v: f"{int(v):,}",
            "dfmt": lambda v, b=wi_base_clicks: f"{int(v) - b:+,} clicks",
            "cast": int,
            "help": "Early interactions with the virtual learning environment.",
        },
        {
            "id": "score",
            "raw": "early_avg_score",
            "hint": ["score"],
            "kind": "slider",
            "label": "Early assessment average score (0–100)",
            "short": "Early Score",
            "base": wi_base_score,
            "min": 0.0,
            "max": 100.0,
            "step": 1.0,
            "tol": 0.1,
            "fmt": lambda v: f"{float(v):.1f}",
            "dfmt": lambda v, b=wi_base_score: f"{float(v) - b:+.1f} pts",
            "cast": float,
            "help": "Average score on early assessments, on the 0–100 scale.",
        },
    ]
    wi_clicks_up = min(3000, wi_base_clicks + 250)
    wi_score_up = round(min(100.0, wi_base_score + 10.0), 1)
    wi_presets = [
        {
            "label": "VLE +250 clicks",
            "help": "Add 250 early VLE interactions.",
            "set": {"clicks": wi_clicks_up},
        },
        {
            "label": "Score +10",
            "help": "Raise the early assessment score by 10 points.",
            "set": {"score": wi_score_up},
        },
        {
            "label": "Combined support",
            "help": "VLE +250 clicks and score +10 points.",
            "set": {"clicks": wi_clicks_up, "score": wi_score_up},
        },
    ]

  wi_by_id = {lv["id"]: lv for lv in wi_levers}
  for _lv in wi_levers:
    st.session_state.setdefault(_wi_key(_lv["id"]), _lv["base"])

  def _wi_matches(lever, value, target):
    if lever["kind"] == "toggle":
      return bool(value) == bool(target)
    return abs(float(value) - float(target)) < lever["tol"]

  def _wi_apply(values):
    for lever_id, target in values.items():
      st.session_state[_wi_key(lever_id)] = target

  def _wi_reset():
    for lever in wi_levers:
      st.session_state[_wi_key(lever["id"])] = lever["base"]

  wi_current = {lv["id"]: st.session_state[_wi_key(lv["id"])] for lv in wi_levers}
  wi_modified = any(
      not _wi_matches(lv, wi_current[lv["id"]], lv["base"]) for lv in wi_levers
  )

  # ---- Prediction under the current lever settings ----
  overrides_raw = {
      lv["raw"]: lv["cast"](wi_current[lv["id"]]) for lv in wi_levers
  }
  changes_list = [
      f"{lv['short']}: {lv['fmt'](lv['base'])} -> {lv['fmt'](wi_current[lv['id']])}"
      for lv in wi_levers
      if not _wi_matches(lv, wi_current[lv["id"]], lv["base"])
  ]

  def _wi_norm(name):
    return (
        str(name)
        .lower()
        .replace("(", "")
        .replace(")", "")
        .replace("[", "")
        .replace("]", "")
        .replace(" ", "_")
    )

  def _wi_build_sim_input():
    """Builds the simulated model row, matching columns by normalized name.

    Returns (sim_df, applied_labels, unmapped_levers).
    """
    sim_df = student_data.copy()
    model_cols = {_wi_norm(c): c for c in student_data.columns}
    scaler_idx = {}
    if (
        scaler is not None
        and hasattr(scaler, "feature_names_in_")
        and hasattr(scaler, "mean_")
        and hasattr(scaler, "scale_")
    ):
      scaler_idx = {
          _wi_norm(c): i for i, c in enumerate(list(scaler.feature_names_in_))
      }
    applied, unmapped = [], []
    for lever in wi_levers:
      new_val = lever["cast"](wi_current[lever["id"]])
      if _wi_matches(lever, new_val, lever["base"]):
        continue
      key = _wi_norm(lever["raw"])
      model_col = model_cols.get(key)
      if model_col is None:
        unmapped.append(lever)
        continue
      if key in scaler_idx:
        i = scaler_idx[key]
        scale_val = float(scaler.scale_[i])
        sim_df[model_col] = (
            (float(new_val) - float(scaler.mean_[i])) / scale_val
            if scale_val != 0
            else 0.0
        )
      else:
        sim_df[model_col] = new_val
      applied.append(lever["label"])
    return sim_df[features], applied, unmapped

  wi_unmapped = []
  if wi_modified:
    sim_model_df, _wi_applied, wi_unmapped = _wi_build_sim_input()
    sim_prob = float(model.predict_proba(sim_model_df)[0][1])
  else:
    sim_model_df = None
    sim_prob = float(prob_risk)

  prob_diff = sim_prob - prob_risk
  has_delta = round(prob_diff * 100, 1) != 0.0
  sim_tier, _ = get_risk_tier(sim_prob, risk_threshold)

  cf_pdf_payload = {
      "baseline_risk_pct": prob_risk * 100,
      "simulated_risk_pct": sim_prob * 100,
      "delta_pp": prob_diff * 100 if has_delta else 0.0,
      "simulated_tier": sim_tier,
      "changes_summary": (
          "; ".join(changes_list) if changes_list else "No lever changes"
      ),
  }
  st.session_state[f"cf_pdf_payload_{student_idx}"] = cf_pdf_payload

  # ---------------------------------------------------------
  # RENDER
  # ---------------------------------------------------------
  st.markdown("<br>", unsafe_allow_html=True)
  # Collapsed by default; the label is static on purpose (a changing label
  # would make Streamlit treat it as a new element and collapse it again).
  with st.expander("🔮 What-If Scenario Simulator", expanded=False):
    # Header
    wi_pill = (
        '<span class="wi-pill wi-pill-on">● Scenario active</span>'
        if wi_modified
        else '<span class="wi-pill">○ Baseline · no changes</span>'
    )
    st.markdown(
        _wi_html(f"""
        <div class="wi-head">
            <div>
                <div class="wi-sub">Explore how changes in {wi_intro} could shift Student #{student_idx}'s predicted dropout risk.</div>
            </div>
            {wi_pill}
        </div>
        """),
        unsafe_allow_html=True,
    )

    # Quick scenarios (one-click presets)
    st.markdown(
        '<div class="wi-label">Quick scenarios</div>', unsafe_allow_html=True
    )
    wi_btn_cols = st.columns(len(wi_presets) + 1, gap="small")
    for i, preset in enumerate(wi_presets):
      already_set = all(
          _wi_matches(wi_by_id[lid], wi_current[lid], target)
          for lid, target in preset["set"].items()
      )
      with wi_btn_cols[i]:
        st.button(
            preset["label"],
            key=f"wi_preset_{i}_{wi_token}",
            on_click=_wi_apply,
            args=(preset["set"],),
            help=(
                "Already applied to this student."
                if already_set
                else preset["help"]
            ),
            disabled=already_set,
            use_container_width=True,
        )
    with wi_btn_cols[-1]:
      st.button(
          "↺ Reset",
          key=f"wi_reset_{wi_token}",
          on_click=_wi_reset,
          help="Return all levers to the student's recorded values.",
          disabled=not wi_modified,
          use_container_width=True,
      )

    left_col, right_col = st.columns([1, 1.1], gap="large")

    # ---- LEFT: levers ----
    with left_col:
      st.markdown(
          '<div class="wi-label">Adjust levers</div>', unsafe_allow_html=True
      )
      for lever in wi_levers:
        lever_key = _wi_key(lever["id"])
        with st.container(border=True):
          if lever["kind"] == "toggle":
            st.toggle(lever["label"], key=lever_key, help=lever["help"])
          else:
            st.slider(
                lever["label"],
                min_value=lever["min"],
                max_value=lever["max"],
                step=lever["step"],
                key=lever_key,
                help=lever["help"],
            )
          lever_val = st.session_state[lever_key]
          base_txt = lever["fmt"](lever["base"])
          if _wi_matches(lever, lever_val, lever["base"]):
            st.caption(f"Baseline **{base_txt}** · no change")
          else:
            st.caption(
                f"Baseline **{base_txt}** → Scenario"
                f" **{lever['fmt'](lever_val)}** ·"
                f" :blue[{lever['dfmt'](lever_val)}]"
            )

    # ---- RIGHT: projected impact ----
    with right_col:
      st.markdown(
          '<div class="wi-label">Projected impact</div>', unsafe_allow_html=True
      )
      if sim_prob >= 0.70:
        r_bg, r_bd, r_fg, bar_hex = "#FEF2F2", "#FECACA", "#991B1B", "#EF4444"
      elif sim_prob >= risk_threshold:
        r_bg, r_bd, r_fg, bar_hex = "#FFFBEB", "#FDE68A", "#92400E", "#F59E0B"
      else:
        r_bg, r_bd, r_fg, bar_hex = "#ECFDF5", "#A7F3D0", "#065F46", "#10B981"

      if not wi_modified:
        chip_html = '<span class="wi-chip wi-chip-flat">Baseline</span>'
        big_caption = "Current predicted risk"
      elif not has_delta:
        chip_html = '<span class="wi-chip wi-chip-flat">No measurable change</span>'
        big_caption = "Simulated risk"
      elif prob_diff < 0:
        chip_html = (
            f'<span class="wi-chip wi-chip-good">▼ {abs(prob_diff) * 100:.1f} pp'
            " lower</span>"
        )
        big_caption = "Simulated risk"
      else:
        chip_html = (
            f'<span class="wi-chip wi-chip-bad">▲ {prob_diff * 100:.1f} pp'
            " higher</span>"
        )
        big_caption = "Simulated risk"

      base_w = float(np.clip(prob_risk * 100, 0.0, 100.0))
      sim_w = float(np.clip(sim_prob * 100, 0.0, 100.0))
      th_w = float(np.clip(risk_threshold * 100, 0.0, 100.0))

      st.markdown(
          _wi_html(f"""
          <div class="wi-result" style="background:{r_bg}; border-color:{r_bd}; color:{r_fg};">
              <div class="wi-result-top">
                  <span class="wi-result-cap">{big_caption}</span>
                  {chip_html}
              </div>
              <div class="wi-big">{sim_prob * 100:.1f}%</div>
              <span class="wi-tier">{sim_tier}</span>
              <div class="wi-meter">
                  <div class="wi-meter-base" style="width:{base_w:.1f}%;"></div>
                  <div class="wi-meter-sim" style="width:{sim_w:.1f}%; background:{bar_hex};"></div>
                  <div class="wi-meter-th" style="left:{th_w:.1f}%;"></div>
              </div>
              <div class="wi-legend">
                  <span>Baseline <b>{prob_risk * 100:.1f}%</b></span>
                  <span>Alert threshold <b>{int(risk_threshold * 100)}%</b></span>
              </div>
          </div>
          """),
          unsafe_allow_html=True,
      )

      crossed_down = (prob_risk >= risk_threshold) and (
          sim_prob < risk_threshold
      )
      crossed_up = (prob_risk < risk_threshold) and (sim_prob >= risk_threshold)
      thr_pct = int(risk_threshold * 100)
      if not wi_modified:
        summary_msg = (
            "Pick a quick scenario or adjust a lever to see how the predicted"
            " risk responds."
        )
      elif crossed_down:
        summary_msg = (
            f"These changes bring risk <b>below the {thr_pct}% alert"
            f" threshold</b> ({prob_risk * 100:.1f}% → {sim_prob * 100:.1f}%)."
        )
      elif crossed_up:
        summary_msg = (
            f"These changes push risk <b>to or above the {thr_pct}% alert"
            f" threshold</b> ({prob_risk * 100:.1f}% → {sim_prob * 100:.1f}%)."
        )
      elif not has_delta:
        summary_msg = (
            "These levers produce little change in the risk score for this"
            " student."
        )
      elif prob_diff < 0:
        summary_msg = (
            f"Estimated risk drops by <b>{abs(prob_diff) * 100:.1f} percentage"
            f" points</b> ({prob_risk * 100:.1f}% → {sim_prob * 100:.1f}%)."
        )
      else:
        summary_msg = (
            f"Estimated risk rises by <b>{prob_diff * 100:.1f} percentage"
            f" points</b> ({prob_risk * 100:.1f}% → {sim_prob * 100:.1f}%)."
        )
      st.markdown(
          f'<div class="wi-insight">{summary_msg}</div>',
          unsafe_allow_html=True,
      )

      if wi_modified and wi_unmapped:
        for lever in wi_unmapped:
          near = [
              c
              for c in features
              if any(h in _wi_norm(c) for h in lever.get("hint", []))
          ]
          st.warning(
              f"**{lever['label']}** could not be matched to a model feature,"
              " so changing it has no effect on the prediction."
              + (f" Similar model columns: {', '.join(near[:6])}." if near else ""),
              icon="⚠️",
          )

    # ---- BOTTOM: which model drivers moved ----
    st.markdown(
        '<div class="wi-label">Which factors moved? (ΔSHAP)</div>',
        unsafe_allow_html=True,
    )
    if not wi_modified:
      st.info(
          "Change a lever or choose a quick scenario to see which model"
          " drivers shift.",
          icon="💡",
      )
    else:
      shap_delta_df = compute_shap_delta_df(
          explainer=explainer,
          base_model_row=student_data,
          sim_model_row=sim_model_df,
          features=features,
          top_n=5,
      )
      if len(shap_delta_df) == 0:
        st.caption("No driver shifts to display for this scenario.")
      else:
        st.caption(
            "ΔSHAP = Simulated − Baseline. Green bars lower the risk"
            " contribution; red bars raise it."
        )
        delta_plot_df = shap_delta_df.sort_values(
            by="Delta_SHAP", ascending=True
        )
        delta_colors = [
            "#EF4444" if d > 0 else "#10B981" for d in delta_plot_df["Delta_SHAP"]
        ]
        delta_labels = [f" {d:+.3f}" for d in delta_plot_df["Delta_SHAP"]]
        fig_delta = go.Figure(
            go.Bar(
                x=delta_plot_df["Delta_SHAP"],
                y=delta_plot_df["Friendly_Feature"],
                orientation="h",
                marker=dict(color=delta_colors),
                text=delta_labels,
                textposition="outside",
                cliponaxis=False,
            )
        )
        x_min_d = min(float(delta_plot_df["Delta_SHAP"].min()), -0.15) - 0.45
        x_max_d = max(float(delta_plot_df["Delta_SHAP"].max()), 0.15) + 0.45
        fig_delta.update_layout(
            xaxis=dict(
                zeroline=True,
                zerolinewidth=1.5,
                zerolinecolor="#94A3B8",
                showgrid=True,
                gridcolor="#F1F5F9",
                range=[x_min_d, x_max_d],
            ),
            yaxis=dict(showgrid=False, tickfont=dict(size=11, color="#1E293B")),
            height=230,
            margin=dict(l=8, r=70, t=8, b=15),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_delta, use_container_width=True)

    st.caption(
        "Sensitivity preview on a cloned record for advising planning; it does"
        " not imply guaranteed outcomes or causal effects."
    )

  # Render PDF download button with latest simulated counterfactual state
  pdf_bytes = generate_student_pdf_report(
      student_idx=student_idx,
      prob_risk=prob_risk,
      risk_category=risk_category,
      dataset_name=selected_dataset,
      student_raw=student_raw,
      display_df=display_df,
      advisor_actions=advisor_actions_logged,
      advisor_notes=current_notes,
      counterfactual_summary=cf_pdf_payload,
  )
  with pdf_download_slot:
    st.download_button(
        label="📄 Export Case Report & Log (PDF)",
        data=pdf_bytes,
        file_name=f"student_record_{student_idx}_case_report.pdf",
        mime="application/pdf",
        use_container_width=True,
        help=(
            "Generate and download a single-page PDF case summary, simulation"
            " summary, and advising log."
        ),
    )

# Governance Footer
st.markdown(
    """
    <div class="governance-footer">
        <strong>Governance & Responsible AI Notice:</strong> This prototype is developed for educational decision-support under strict ethical guidelines. Decisions regarding academic progression or administrative intervention must be made by authorized human personnel.
    </div>
""",
    unsafe_allow_html=True,
)