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
  pdf.cell(0, 5.5, "Counterfactual 'What-If' Simulation Summary", ln=True)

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
        " No active counterfactual scenario overrides recorded (Baseline profile evaluated).",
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
  Applies simulated raw-scale feature changes cleanly and transforms into the
  exact feature space expected by the trained XGBoost model.
  """
  sim_model_df = base_model_row.copy()

  if scaler is not None and hasattr(scaler, "transform"):
    try:
      if hasattr(scaler, "feature_names_in_"):
        scaler_cols = list(scaler.feature_names_in_)
        raw_for_scaler = pd.DataFrame(
            [
                {
                    col: (
                        overrides_raw[col]
                        if col in overrides_raw
                        else (
                            base_raw_row[col]
                            if col in base_raw_row.index
                            else 0.0
                        )
                    )
                    for col in scaler_cols
                }
            ],
            columns=scaler_cols,
        )
        for col in scaler_cols:
          raw_for_scaler[col] = pd.to_numeric(
              raw_for_scaler[col], errors="coerce"
          ).fillna(0.0)

        scaled_vals = scaler.transform(raw_for_scaler)[0]
        for col, scaled_v in zip(scaler_cols, scaled_vals):
          if col in sim_model_df.columns:
            sim_model_df[col] = scaled_v
      else:
        for col, val in overrides_raw.items():
          if col in sim_model_df.columns:
            sim_model_df[col] = val
    except Exception:
      for col, val in overrides_raw.items():
        if col in sim_model_df.columns:
          sim_model_df[col] = val
  else:
    for col, val in overrides_raw.items():
      if col in sim_model_df.columns:
        sim_model_df[col] = val

  return sim_model_df[features]


def compute_shap_delta_df(
    explainer,
    base_model_row: pd.DataFrame,
    sim_model_row: pd.DataFrame,
    features: list,
    top_n: int = 6,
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

    /* Executive What-If Simulator Styling */
    .cf-header-strip {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.75rem 1rem;
        margin-bottom: 0.9rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
    }
    .cf-mod-badge-active {
        font-size: 0.72rem;
        font-weight: 700;
        color: #1D4ED8;
        background: #DBEAFE;
        border: 1px solid #93C5FD;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .cf-mod-badge-idle {
        font-size: 0.72rem;
        font-weight: 700;
        color: #475569;
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        padding: 3px 10px;
        border-radius: 999px;
    }
    .cf-section-label {
        font-size: 0.76rem;
        font-weight: 800;
        color: #0F172A;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-bottom: 0.55rem;
    }
    .cf-band-card {
        padding: 0.8rem 1rem;
        border-radius: 10px;
        line-height: 1.35;
        height: 100%;
    }
    .cf-bar-wrap {
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-top: 0.85rem;
    }
    .cf-bar-track {
        position: relative;
        height: 10px;
        background: #E2E8F0;
        border-radius: 999px;
        overflow: visible;
        margin: 0.45rem 0 0.35rem 0;
    }
    .cf-bar-fill-base {
        position: absolute;
        top: 0;
        left: 0;
        height: 10px;
        border-radius: 999px;
        background: #64748B;
        opacity: 0.45;
    }
    .cf-bar-fill-sim {
        position: absolute;
        top: 0;
        left: 0;
        height: 10px;
        border-radius: 999px;
    }
    .cf-thresh-marker {
        position: absolute;
        top: -4px;
        width: 2px;
        height: 18px;
        background: #0F172A;
        z-index: 3;
    }
    .cf-note-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        font-size: 0.82rem;
        color: #334155;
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

  # Top Cohort Context Banner
  st.markdown(
      f"""
      <div style="background-color: #FFFFFF; border: 1px solid #E2E8F0; padding: 0.95rem 1.25rem; border-radius: 10px; margin-bottom: 1rem; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;">
          <div>
              <div style="font-size: 0.72rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px;">Active Evaluation Cohort</div>
              <div style="font-size: 1.08rem; font-weight: 800; color: #0F172A;">{selected_dataset}</div>
          </div>
          <span style="background-color: #EFF6FF; color: #1E40AF; padding: 5px 12px; border-radius: 999px; font-size: 0.75rem; font-weight: 700; border: 1px solid #BFDBFE;">
              📊 Held-Out Test Split: N = {total_eval:,} Students (20% Evaluation Sample)
          </span>
      </div>
      """,
      unsafe_allow_html=True,
  )

  # 3-Column Executive KPI Cards (Uniform Height & Alignment)
  kpi_card_style = (
      "display: flex; flex-direction: column; justify-content: space-between;"
      " min-height: 138px; height: 100%; padding: 1.15rem 1.35rem;"
      " border-radius: 12px; box-sizing: border-box;"
  )

  m_col1, m_col2, m_col3 = st.columns(3, gap="medium")
  with m_col1:
    st.markdown(
        f"""
        <div class="card-green-light" style="{kpi_card_style}">
            <div class="metric-label-light">🎓 Retained (Actual)</div>
            <div class="metric-num-light">{retained_cnt:,}</div>
            <div style="font-size: 0.78rem; font-weight: 600; color: #047857;">{retention_rate:.1f}% Historical Retention (of {total_eval:,})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  with m_col2:
    st.markdown(
        f"""
        <div class="card-red-light" style="{kpi_card_style}">
            <div class="metric-label-light">⚠️ Dropout (Actual)</div>
            <div class="metric-num-light">{dropout_cnt:,}</div>
            <div style="font-size: 0.78rem; font-weight: 600; color: #B91C1C;">{dropout_rate:.1f}% Historical Attrition (of {total_eval:,})</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  with m_col3:
    st.markdown(
        f"""
        <div style="background-color: #EFF6FF; border: 1.5px solid #BFDBFE; color: #1E40AF; box-shadow: 0 2px 4px rgba(0,0,0,0.02); {kpi_card_style}">
            <div class="metric-label-light" style="color: #1E40AF;">📈 AI Alert Threshold</div>
            <div class="metric-num-light" style="color: #1D4ED8;">{int(risk_threshold * 100)}%</div>
            <div style="font-size: 0.78rem; font-weight: 600; color: #2563EB;">Active Risk Classification Boundary</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

  # 3-Column Symmetric Demographic & Residency Section
  active_mask = y_filtered == 0
  active_students_df = df_filtered[active_mask]
  active_cnt_dem = len(active_students_df)

  st.markdown(f"#### 👥 Retained Cohort Profile (N = {active_cnt_dem:,})")
  st.caption(
      f"Breakdown of the {active_cnt_dem:,} retained students in the held-out"
      f" evaluation cohort (N = {total_eval:,})."
  )

  dem_card_base = (
      "background: #FFFFFF; border: 1px solid #E2E8F0; padding: 1.15rem"
      " 1.25rem; border-radius: 10px; box-shadow: 0 1px 3px rgba(0,0,0,0.02);"
      " display: flex; flex-direction: column; justify-content: space-between;"
      " min-height: 184px; box-sizing: border-box;"
  )

  b_col1, b_col2, b_col3 = st.columns(3, gap="medium")

  # --- COLUMN 1: GENDER ---
  gender_series = get_cohort_col("gender")
  if gender_series is not None and active_cnt_dem > 0:
    g_active = gender_series.loc[active_students_df.index]
    male_cnt = int(g_active.isin([1, "1", "M", "Male", "male"]).sum())
    female_cnt = active_cnt_dem - male_cnt
  else:
    male_cnt, female_cnt = 0, 0

  male_pct = (male_cnt / active_cnt_dem) * 100 if active_cnt_dem > 0 else 0.0
  female_pct = (female_cnt / active_cnt_dem) * 100 if active_cnt_dem > 0 else 0.0

  with b_col1:
    st.markdown("#### Active by Gender")
    st.markdown(
        f"""<div style="{dem_card_base} border-left: 5px solid #3B82F6;">
<div>
    <div style="font-size: 0.74rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.2rem;">👩 Female Students</div>
    <div style="font-size: 1.45rem; font-weight: 800; color: #0F172A;">{female_cnt:,} <span style="font-size: 1.0rem; font-weight: 700; color: #EC4899;">({female_pct:.1f}%)</span></div>
</div>
<div style="border-top: 1px solid #F1F5F9; padding-top: 0.75rem; margin-top: 0.6rem;">
    <div style="font-size: 0.74rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.2rem;">👨 Male Students</div>
    <div style="font-size: 1.45rem; font-weight: 800; color: #0F172A;">{male_cnt:,} <span style="font-size: 1.0rem; font-weight: 700; color: #3B82F6;">({male_pct:.1f}%)</span></div>
</div>
</div>""",
        unsafe_allow_html=True,
    )

  # --- COLUMN 2: AGE COHORT ---
  age_series = get_cohort_col("age_at_enrollment")
  age_band_series = get_cohort_col("age_band")

  with b_col2:
    st.markdown("#### Active by Age Cohort")
    if age_series is not None and active_cnt_dem > 0:
      age_active = pd.to_numeric(
          age_series.loc[active_students_df.index], errors="coerce"
      ).fillna(20)
      trad_cnt = int((age_active <= 21).sum())
      mature_cnt = active_cnt_dem - trad_cnt
      lbl_top, lbl_bot = "🎓 Traditional (≤ 21 Yrs)", "💼 Mature (> 21 Yrs)"
    elif age_band_series is not None and active_cnt_dem > 0:
      band_active = age_band_series.loc[active_students_df.index].astype(str)
      trad_cnt = int(band_active.str.contains("0-35", na=False).sum())
      mature_cnt = active_cnt_dem - trad_cnt
      lbl_top, lbl_bot = "🎓 Under 35 Cohort", "💼 35+ Adult Learners"
    else:
      trad_cnt, mature_cnt = 0, 0
      lbl_top, lbl_bot = "🎓 Traditional Entry", "💼 Mature Learners"

    trad_pct = (trad_cnt / active_cnt_dem) * 100 if active_cnt_dem > 0 else 0.0
    mature_pct = (
        (mature_cnt / active_cnt_dem) * 100 if active_cnt_dem > 0 else 0.0
    )

    st.markdown(
        f"""<div style="{dem_card_base} border-left: 5px solid #6366F1;">
<div>
    <div style="font-size: 0.74rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.2rem;">{lbl_top}</div>
    <div style="font-size: 1.45rem; font-weight: 800; color: #0F172A;">{trad_cnt:,} <span style="font-size: 1.0rem; font-weight: 700; color: #4F46E5;">({trad_pct:.1f}%)</span></div>
</div>
<div style="border-top: 1px solid #F1F5F9; padding-top: 0.75rem; margin-top: 0.6rem;">
    <div style="font-size: 0.74rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.2rem;">{lbl_bot}</div>
    <div style="font-size: 1.45rem; font-weight: 800; color: #0F172A;">{mature_cnt:,} <span style="font-size: 1.0rem; font-weight: 700; color: #0D9488;">({mature_pct:.1f}%)</span></div>
</div>
</div>""",
        unsafe_allow_html=True,
    )

  # --- COLUMN 3: DOMESTIC VS. INTERNATIONAL STUDENTS ---
  intl_series = get_cohort_col("international")
  region_series = get_cohort_col("region")

  with b_col3:
    st.markdown("#### Active by Residency")
    if intl_series is not None and active_cnt_dem > 0:
      intl_active = intl_series.loc[active_students_df.index]
      intl_cnt = int(intl_active.isin([1, "1", True, "Yes", "yes"]).sum())
      dom_cnt = active_cnt_dem - intl_cnt
      res_top, res_bot = "🏠 Domestic Students", "🌍 International Students"
    elif region_series is not None and active_cnt_dem > 0:
      reg_active = region_series.loc[active_students_df.index].astype(str)
      intl_cnt = int(reg_active.str.contains("Ireland", case=False, na=False).sum())
      dom_cnt = active_cnt_dem - intl_cnt
      res_top, res_bot = "🏠 Domestic (UK Regions)", "🌍 Non-UK (Ireland)"
    else:
      dom_cnt, intl_cnt = 0, 0
      res_top, res_bot = "🏠 Domestic Students", "🌍 International Students"

    dom_pct = (dom_cnt / active_cnt_dem) * 100 if active_cnt_dem > 0 else 0.0
    intl_pct = (intl_cnt / active_cnt_dem) * 100 if active_cnt_dem > 0 else 0.0

    st.markdown(
        f"""<div style="{dem_card_base} border-left: 5px solid #0EA5E9;">
<div>
    <div style="font-size: 0.74rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.2rem;">{res_top}</div>
    <div style="font-size: 1.45rem; font-weight: 800; color: #0F172A;">{dom_cnt:,} <span style="font-size: 1.0rem; font-weight: 700; color: #0284C7;">({dom_pct:.1f}%)</span></div>
</div>
<div style="border-top: 1px solid #F1F5F9; padding-top: 0.75rem; margin-top: 0.6rem;">
    <div style="font-size: 0.74rem; font-weight: 700; color: #64748B; text-transform: uppercase; letter-spacing: 0.5px; margin-bottom: 0.2rem;">{res_bot}</div>
    <div style="font-size: 1.45rem; font-weight: 800; color: #0F172A;">{intl_cnt:,} <span style="font-size: 1.0rem; font-weight: 700; color: #8B5CF6;">({intl_pct:.1f}%)</span></div>
</div>
</div>""",
        unsafe_allow_html=True,
    )

  st.markdown("<br>", unsafe_allow_html=True)
  st.markdown(
      "#### 🎯 AI Model Risk Stratification & Predicted Probability Distribution"
  )
  st.caption(
      "XGBoost model predictions evaluated across the held-out cohort"
      f" (N = {total_eval:,}) at the {int(risk_threshold * 100)}% alert boundary."
  )

  if len(df_filtered) > 0:
    filtered_indices = df_filtered.index
    subset_X_test = (
        X_test.loc[filtered_indices].copy()
        if not filtered_indices.empty
        and filtered_indices.isin(X_test.index).all()
        else X_test.copy()
    )

    cohort_probs = model.predict_proba(subset_X_test)[:, 1]

    tiers = []
    for p in cohort_probs:
      if p >= 0.70:
        tiers.append("🚨 High Risk (Critical)")
      elif p >= risk_threshold:
        tiers.append("⚠️ Moderate Risk (Watchlist)")
      else:
        tiers.append("🟢 Low Risk (On Track)")

    tier_df = pd.DataFrame({"Probability": cohort_probs, "Risk_Tier": tiers})

    c_chart1, c_chart2 = st.columns(2)

    with c_chart1:
      st.markdown(
          "<div style='font-size: 0.85rem; font-weight: 700; color:"
          " #0F172A; text-align: center; margin-bottom: 0.2rem;'>Risk Tier"
          " Population Breakdown</div>",
          unsafe_allow_html=True,
      )
      tier_counts = tier_df["Risk_Tier"].value_counts().reset_index()
      tier_counts.columns = ["Risk_Tier", "Count"]

      fig_donut = px.pie(
          tier_counts,
          names="Risk_Tier",
          values="Count",
          color="Risk_Tier",
          color_discrete_map={
              "🟢 Low Risk (On Track)": "#10B981",
              "⚠️ Moderate Risk (Watchlist)": "#F59E0B",
              "🚨 High Risk (Critical)": "#EF4444",
          },
          hole=0.6,
      )
      fig_donut.update_traces(
          textinfo="percent",
          textfont_size=12,
          hovertemplate=(
              "<b>%{label}</b><br>Count: %{value:,} students<br>Percentage:"
              " %{percent}<extra></extra>"
          ),
      )
      fig_donut.update_layout(
          margin=dict(t=20, b=20, l=10, r=10),
          height=300,
          paper_bgcolor="rgba(0,0,0,0)",
          legend=dict(
              orientation="h",
              yanchor="bottom",
              y=-0.25,
              xanchor="center",
              x=0.5,
          ),
      )
      st.plotly_chart(fig_donut, use_container_width=True)

    with c_chart2:
      st.markdown(
          "<div style='font-size: 0.88rem; font-weight: 700; color:"
          " #0F172A; text-align: center; margin-bottom: 0.75rem;'>Cohort"
          " Actionable Summary</div>",
          unsafe_allow_html=True,
      )

      total_students = len(tier_df)
      safe_count = len(tier_df[tier_df["Probability"] < risk_threshold])
      risk_count = len(tier_df[tier_df["Probability"] >= risk_threshold])

      safe_pct = (safe_count / total_students) * 100 if total_students > 0 else 0
      risk_pct = (risk_count / total_students) * 100 if total_students > 0 else 0

      st.markdown(
          f"""
                <div style="
                    background: #F0FDF4; 
                    border: 1px solid #A7F3D0; 
                    border-left: 5px solid #10B981;
                    padding: 1rem 1.25rem; 
                    border-radius: 10px; 
                    margin-bottom: 0.85rem;
                    box-shadow: 0 1px 3px rgba(0,0,0,0.02);
                ">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <div style="font-size: 0.75rem; font-weight: 700; color: #047857; text-transform: uppercase; letter-spacing: 0.5px;">🟢 Safe / On Track Cohort</div>
                            <div style="font-size: 1.6rem; font-weight: 800; color: #065F46; margin-top: 0.15rem;">{safe_count:,} <span style="font-size: 1.1rem; font-weight: 700; color: #047857;">({safe_pct:.1f}%)</span></div>
                        </div>
                    </div>
                    <div style="background: #D1FAE5; border-radius: 4px; height: 6px; width: 100%; margin-top: 0.75rem; overflow: hidden;">
                        <div style="background: #10B981; height: 100%; width: {safe_pct}%; border-radius: 4px;"></div>
                    </div>
                </div>
            """,
          unsafe_allow_html=True,
      )

      st.markdown(
          f"""
                <div style="
                    background: #FEF2F2; 
                    border: 1px solid #FECACA; 
                    border-left: 5px solid #EF4444;
                    padding: 1rem 1.25rem; 
                    border-radius: 10px; 
                    margin-bottom: 0.5rem;
                    box-shadow: 0 1px 3px rgba(0,0,0,0.02);
                ">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <div style="font-size: 0.75rem; font-weight: 700; color: #B91C1C; text-transform: uppercase; letter-spacing: 0.5px;">🔴 At-Risk / Intervention Required</div>
                            <div style="font-size: 1.6rem; font-weight: 800; color: #991B1B; margin-top: 0.15rem;">{risk_count:,} <span style="font-size: 1.1rem; font-weight: 700; color: #B91C1C;">({risk_pct:.1f}%)</span></div>
                        </div>
                    </div>
                    <div style="background: #FEE2E2; border-radius: 4px; height: 6px; width: 100%; margin-top: 0.75rem; overflow: hidden;">
                        <div style="background: #EF4444; height: 100%; width: {risk_pct}%; border-radius: 4px;"></div>
                    </div>
                </div>
            """,
          unsafe_allow_html=True,
      )

      st.markdown(
          f"<div style='font-size: 0.75rem; color: #64748B; text-align: center;"
          f" margin-top: 0.6rem;'>Threshold boundary dynamically set to"
          f" <b>{int(risk_threshold*100)}%</b>.</div>",
          unsafe_allow_html=True,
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
  # COUNTERFACTUAL SIMULATOR + SHAP DELTA + PDF INTEGRATION
  # ---------------------------------------------------------
  st.markdown("<br>", unsafe_allow_html=True)
  with st.expander(
      "🧪 Interactive 'What-If' Scenario Simulator (Counterfactual Analysis)",
      expanded=False,
  ):
    is_xyz_cohort = "XYZ" in selected_dataset or "UCI" in selected_dataset
    cf_owner_key = "cf_active_student_key"
    current_cf_token = f"{dataset_path}_{student_idx}"

    if is_xyz_cohort:
      base_tuition_int = (
          1
          if get_raw_col("tuition_fees_up_to_date", 1, student_raw)
          in [1, "1", True]
          else 0
      )
      base_grade_val = float(
          np.clip(
              float(
                  get_raw_col(
                      "curricular_units_1st_sem_(grade)", 10.0, student_raw
                  )
              ),
              0.0,
              20.0,
          )
      )

      tuition_state_key = f"cf_tuition_val_{current_cf_token}"
      grade_state_key = f"cf_grade_val_{current_cf_token}"
      preset_state_key = f"cf_preset_val_{current_cf_token}"

      if st.session_state.get(cf_owner_key) != current_cf_token:
        st.session_state[cf_owner_key] = current_cf_token
        st.session_state[tuition_state_key] = base_tuition_int
        st.session_state[grade_state_key] = round(base_grade_val, 2)
        st.session_state[preset_state_key] = "Custom / Manual"

      if tuition_state_key not in st.session_state:
        st.session_state[tuition_state_key] = base_tuition_int
      if grade_state_key not in st.session_state:
        st.session_state[grade_state_key] = round(base_grade_val, 2)

      def _on_xyz_preset_change():
        choice = st.session_state.get(preset_state_key)
        if choice == "Baseline (Current Record)":
          st.session_state[tuition_state_key] = base_tuition_int
          st.session_state[grade_state_key] = round(base_grade_val, 2)
        elif choice == "Tuition Cleared (Paid Up-to-Date)":
          st.session_state[tuition_state_key] = 1
        elif choice == "Tuition in Arrears (Unpaid)":
          st.session_state[tuition_state_key] = 0
        elif choice == "Grade Improvement (+2.0 pts)":
          st.session_state[grade_state_key] = round(
              min(20.0, base_grade_val + 2.0), 2
          )
        elif choice == "Combined Support (Paid + Grade Boost)":
          st.session_state[tuition_state_key] = 1
          st.session_state[grade_state_key] = round(
              min(20.0, max(14.0, base_grade_val + 2.5)), 2
          )

      def _reset_xyz_baseline():
        st.session_state[tuition_state_key] = base_tuition_int
        st.session_state[grade_state_key] = round(base_grade_val, 2)
        st.session_state[preset_state_key] = "Baseline (Current Record)"

      cur_t_val = st.session_state.get(tuition_state_key, base_tuition_int)
      cur_g_val = st.session_state.get(grade_state_key, round(base_grade_val, 2))
      has_active_overrides = (int(cur_t_val) != base_tuition_int) or (
          abs(float(cur_g_val) - base_grade_val) >= 0.01
      )
      mode_badge_html = (
          '<span class="cf-mod-badge-active">● Active Scenario Overrides</span>'
          if has_active_overrides
          else '<span class="cf-mod-badge-idle">○ Baseline State</span>'
      )

      st.markdown(
          f"""
          <div class="cf-header-strip">
              <span style="font-size:0.82rem; color:#475569;">
                  Modify actionable student indicators below to preview risk and SHAP shifts.
              </span>
              {mode_badge_html}
          </div>
          """,
          unsafe_allow_html=True,
      )

      with st.container(border=True):
        st.markdown(
            '<div class="cf-section-label">Scenario Preset &amp; Actionable Levers</div>',
            unsafe_allow_html=True,
        )
        p_col, r_col = st.columns([3.6, 1.2], vertical_alignment="bottom")
        with p_col:
          st.selectbox(
              "Preset Scenario",
              options=[
                  "Custom / Manual",
                  "Baseline (Current Record)",
                  "Tuition Cleared (Paid Up-to-Date)",
                  "Tuition in Arrears (Unpaid)",
                  "Grade Improvement (+2.0 pts)",
                  "Combined Support (Paid + Grade Boost)",
              ],
              key=preset_state_key,
              on_change=_on_xyz_preset_change,
          )
        with r_col:
          st.button(
              "↺ Reset Baseline",
              key=f"cf_reset_btn_{current_cf_token}",
              on_click=_reset_xyz_baseline,
              use_container_width=True,
          )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")
        with c1:
          with st.container(border=True):
            sim_tuition = st.radio(
                "Lever 1 — Tuition Fee Status",
                options=[1, 0],
                format_func=lambda v: (
                    "✅ Paid Up-to-Date (1)"
                    if v == 1
                    else "🚨 Outstanding Arrears (0)"
                ),
                key=tuition_state_key,
            )
            base_t_label = (
                "Paid Up-to-Date (1)" if base_tuition_int == 1 else "Arrears (0)"
            )
            st.caption(f"Baseline: **{base_t_label}**")

        with c2:
          with st.container(border=True):
            sim_grade = st.slider(
                "Lever 2 — 1st Sem Average Grade (0.0–20.0)",
                min_value=0.0,
                max_value=20.0,
                step=0.25,
                key=grade_state_key,
            )
            st.caption(
                f"Baseline: **{base_grade_val:.2f} / 20.00** &nbsp;|&nbsp; Delta:"
                f" **{float(sim_grade) - base_grade_val:+.2f} pts**"
            )

      overrides_raw = {
          "tuition_fees_up_to_date": int(sim_tuition),
          "curricular_units_1st_sem_(grade)": float(sim_grade),
      }
      sim_t_label = (
          "Paid Up-to-Date (1)" if int(sim_tuition) == 1 else "Arrears (0)"
      )
      comparison_rows = [
          {
              "Indicator": "Tuition Fee Status",
              "Baseline": base_t_label,
              "Simulated": sim_t_label,
              "Delta": (
                  "Changed"
                  if int(sim_tuition) != base_tuition_int
                  else "Unchanged"
              ),
          },
          {
              "Indicator": "1st Sem Average Grade",
              "Baseline": f"{base_grade_val:.2f} / 20.00",
              "Simulated": f"{float(sim_grade):.2f} / 20.00",
              "Delta": (
                  f"{float(sim_grade) - base_grade_val:+.2f} pts"
                  if abs(float(sim_grade) - base_grade_val) >= 0.01
                  else "Unchanged"
              ),
          },
      ]
      changes_list = []
      if int(sim_tuition) != base_tuition_int:
        changes_list.append(f"Tuition: {base_t_label} -> {sim_t_label}")
      if abs(float(sim_grade) - base_grade_val) >= 0.01:
        changes_list.append(
            f"1st Sem Grade: {base_grade_val:.2f} -> {float(sim_grade):.2f}"
        )

    else:
      base_clicks_val = int(
          np.clip(
              int(get_raw_col("early_vle_clicks", 100, student_raw)), 0, 3000
          )
      )
      base_score_val = float(
          np.clip(
              float(get_raw_col("early_avg_score", 50.0, student_raw)),
              0.0,
              100.0,
          )
      )

      clicks_state_key = f"cf_clicks_val_{current_cf_token}"
      score_state_key = f"cf_score_val_{current_cf_token}"
      preset_state_key = f"cf_preset_val_{current_cf_token}"

      if st.session_state.get(cf_owner_key) != current_cf_token:
        st.session_state[cf_owner_key] = current_cf_token
        st.session_state[clicks_state_key] = base_clicks_val
        st.session_state[score_state_key] = round(base_score_val, 1)
        st.session_state[preset_state_key] = "Custom / Manual"

      if clicks_state_key not in st.session_state:
        st.session_state[clicks_state_key] = base_clicks_val
      if score_state_key not in st.session_state:
        st.session_state[score_state_key] = round(base_score_val, 1)

      def _on_oulad_preset_change():
        choice = st.session_state.get(preset_state_key)
        if choice == "Baseline (Current Record)":
          st.session_state[clicks_state_key] = base_clicks_val
          st.session_state[score_state_key] = round(base_score_val, 1)
        elif choice == "VLE Engagement Boost (+250 clicks)":
          st.session_state[clicks_state_key] = min(3000, base_clicks_val + 250)
        elif choice == "Assessment Score Gain (+10 pts)":
          st.session_state[score_state_key] = round(
              min(100.0, base_score_val + 10.0), 1
          )
        elif choice == "Combined Support (VLE + Score Boost)":
          st.session_state[clicks_state_key] = min(
              3000, max(600, base_clicks_val + 300)
          )
          st.session_state[score_state_key] = round(
              min(100.0, max(70.0, base_score_val + 12.0)), 1
          )

      def _reset_oulad_baseline():
        st.session_state[clicks_state_key] = base_clicks_val
        st.session_state[score_state_key] = round(base_score_val, 1)
        st.session_state[preset_state_key] = "Baseline (Current Record)"

      cur_c_val = st.session_state.get(clicks_state_key, base_clicks_val)
      cur_s_val = st.session_state.get(score_state_key, round(base_score_val, 1))
      has_active_overrides = (int(cur_c_val) != base_clicks_val) or (
          abs(float(cur_s_val) - base_score_val) >= 0.1
      )
      mode_badge_html = (
          '<span class="cf-mod-badge-active">● Active Scenario Overrides</span>'
          if has_active_overrides
          else '<span class="cf-mod-badge-idle">○ Baseline State</span>'
      )

      st.markdown(
          f"""
          <div class="cf-header-strip">
              <span style="font-size:0.82rem; color:#475569;">
                  Modify actionable student indicators below to preview risk and SHAP shifts.
              </span>
              {mode_badge_html}
          </div>
          """,
          unsafe_allow_html=True,
      )

      with st.container(border=True):
        st.markdown(
            '<div class="cf-section-label">Scenario Preset &amp; Actionable Levers</div>',
            unsafe_allow_html=True,
        )
        p_col, r_col = st.columns([3.6, 1.2], vertical_alignment="bottom")
        with p_col:
          st.selectbox(
              "Preset Scenario",
              options=[
                  "Custom / Manual",
                  "Baseline (Current Record)",
                  "VLE Engagement Boost (+250 clicks)",
                  "Assessment Score Gain (+10 pts)",
                  "Combined Support (VLE + Score Boost)",
              ],
              key=preset_state_key,
              on_change=_on_oulad_preset_change,
          )
        with r_col:
          st.button(
              "↺ Reset Baseline",
              key=f"cf_reset_btn_{current_cf_token}",
              on_click=_reset_oulad_baseline,
              use_container_width=True,
          )

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")
        with c1:
          with st.container(border=True):
            sim_clicks = st.slider(
                "Lever 1 — Early VLE Interactions (Clicks)",
                min_value=0,
                max_value=3000,
                step=50,
                key=clicks_state_key,
            )
            st.caption(
                f"Baseline: **{base_clicks_val:,} clicks** &nbsp;|&nbsp; Delta:"
                f" **{int(sim_clicks) - base_clicks_val:+,}**"
            )

        with c2:
          with st.container(border=True):
            sim_score = st.slider(
                "Lever 2 — Early Assessment Avg Score (0–100)",
                min_value=0.0,
                max_value=100.0,
                step=1.0,
                key=score_state_key,
            )
            st.caption(
                f"Baseline: **{base_score_val:.1f} / 100.0** &nbsp;|&nbsp; Delta:"
                f" **{float(sim_score) - base_score_val:+.1f} pts**"
            )

      overrides_raw = {
          "early_vle_clicks": int(sim_clicks),
          "early_avg_score": float(sim_score),
      }
      comparison_rows = [
          {
              "Indicator": "Early VLE Interactions",
              "Baseline": f"{base_clicks_val:,} Clicks",
              "Simulated": f"{int(sim_clicks):,} Clicks",
              "Delta": (
                  f"{int(sim_clicks) - base_clicks_val:+,} clicks"
                  if int(sim_clicks) != base_clicks_val
                  else "Unchanged"
              ),
          },
          {
              "Indicator": "Early Assessment Avg Score",
              "Baseline": f"{base_score_val:.1f} / 100.0",
              "Simulated": f"{float(sim_score):.1f} / 100.0",
              "Delta": (
                  f"{float(sim_score) - base_score_val:+.1f} pts"
                  if abs(float(sim_score) - base_score_val) >= 0.1
                  else "Unchanged"
              ),
          },
      ]
      changes_list = []
      if int(sim_clicks) != base_clicks_val:
        changes_list.append(
            f"VLE Clicks: {base_clicks_val:,} -> {int(sim_clicks):,}"
        )
      if abs(float(sim_score) - base_score_val) >= 0.1:
        changes_list.append(
            f"Early Score: {base_score_val:.1f} -> {float(sim_score):.1f}"
        )

    # Compute counterfactual prediction
    sim_model_df = build_counterfactual_model_input(
        base_model_row=student_data,
        base_raw_row=student_raw,
        overrides_raw=overrides_raw,
        scaler=scaler,
        features=features,
    )
    sim_prob = float(model.predict_proba(sim_model_df)[0][1])
    prob_diff = sim_prob - prob_risk
    sim_tier, _ = get_risk_tier(sim_prob, risk_threshold)

    cf_pdf_payload = {
        "baseline_risk_pct": prob_risk * 100,
        "simulated_risk_pct": sim_prob * 100,
        "delta_pp": prob_diff * 100,
        "simulated_tier": sim_tier,
        "changes_summary": (
            "; ".join(changes_list)
            if changes_list
            else "No lever changes from baseline"
        ),
    }
    st.session_state[f"cf_pdf_payload_{student_idx}"] = cf_pdf_payload

    # --- STEP 2: SIMULATED RISK IMPACT ---
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
      st.markdown(
          '<div class="cf-section-label">Simulated Risk Outcome</div>',
          unsafe_allow_html=True,
      )

      m_a, m_b, m_c = st.columns([1, 1, 1.2], gap="medium")
      with m_a:
        st.metric(
            label="Baseline Risk",
            value=f"{prob_risk * 100:.1f}%",
            help="Original model dropout probability for this student.",
        )
      with m_b:
        st.metric(
            label="Simulated Risk",
            value=f"{sim_prob * 100:.1f}%",
            delta=f"{prob_diff * 100:+.1f} pp",
            delta_color="inverse",
            help="Percentage-point shift relative to baseline risk.",
        )
      with m_c:
        if sim_prob >= 0.70:
          b_bg, b_bd, b_fg, sim_bar_hex = (
              "#FEF2F2",
              "#FCA5A5",
              "#991B1B",
              "#EF4444",
          )
        elif sim_prob >= risk_threshold:
          b_bg, b_bd, b_fg, sim_bar_hex = (
              "#FFFBEB",
              "#FDE68A",
              "#92400E",
              "#F59E0B",
          )
        else:
          b_bg, b_bd, b_fg, sim_bar_hex = (
              "#ECFDF5",
              "#A7F3D0",
              "#065F46",
              "#10B981",
          )

        thresh_note = (
            f"Above {int(risk_threshold * 100)}% trigger line"
            if sim_prob >= risk_threshold
            else f"Below {int(risk_threshold * 100)}% trigger line"
        )
        st.markdown(
            f"""
            <div class="cf-band-card" style="background-color:{b_bg}; border:1px solid {b_bd}; color:{b_fg};">
                <div style="font-size:0.69rem; font-weight:700; text-transform:uppercase; opacity:0.85;">Simulated Risk Tier</div>
                <div style="font-size:0.96rem; font-weight:800; margin-top:2px;">{sim_tier}</div>
                <div style="font-size:0.73rem; font-weight:600; margin-top:4px; opacity:0.92;">{thresh_note}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

      base_pct_clamped = float(np.clip(prob_risk * 100, 0.0, 100.0))
      sim_pct_clamped = float(np.clip(sim_prob * 100, 0.0, 100.0))
      thresh_pct_clamped = float(np.clip(risk_threshold * 100, 0.0, 100.0))

      st.markdown(
          f"""
          <div class="cf-bar-wrap">
              <div style="display:flex; justify-content:space-between; font-size:0.74rem; font-weight:600; color:#475569;">
                  <span>Baseline: <b>{prob_risk * 100:.1f}%</b> &nbsp;→&nbsp; Simulated: <b style="color:{sim_bar_hex};">{sim_prob * 100:.1f}%</b></span>
                  <span>Alert Threshold: <b>{int(risk_threshold * 100)}%</b></span>
              </div>
              <div class="cf-bar-track">
                  <div class="cf-bar-fill-base" style="width:{base_pct_clamped:.1f}%;"></div>
                  <div class="cf-bar-fill-sim" style="width:{sim_pct_clamped:.1f}%; background:{sim_bar_hex};"></div>
                  <div class="cf-thresh-marker" style="left:{thresh_pct_clamped:.1f}%;" title="Alert Threshold ({int(risk_threshold * 100)}%)"></div>
              </div>
          </div>
          """,
          unsafe_allow_html=True,
      )

      comparison_rows.append({
          "Indicator": "Predicted Dropout Probability",
          "Baseline": f"{prob_risk * 100:.1f}%",
          "Simulated": f"{sim_prob * 100:.1f}%",
          "Delta": f"{prob_diff * 100:+.1f} pp",
      })
      st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
      st.dataframe(
          pd.DataFrame(comparison_rows),
          use_container_width=True,
          hide_index=True,
      )

    # --- STEP 3: SHAP DELTA COMPARISON ---
    st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
    with st.container(border=True):
      st.markdown(
          '<div class="cf-section-label">Feature Attribution Shift (ΔSHAP)</div>',
          unsafe_allow_html=True,
      )
      st.caption(
          "Top features ranked by absolute SHAP change (green = reduces risk "
          "contribution; red = increases risk contribution)."
      )

      shap_delta_df = compute_shap_delta_df(
          explainer=explainer,
          base_model_row=student_data,
          sim_model_row=sim_model_df,
          features=features,
          top_n=6,
      )

      chart_col, tbl_col = st.columns([1.25, 1.0], gap="medium")

      with chart_col:
        delta_plot_df = shap_delta_df.sort_values(by="Delta_SHAP", ascending=True)
        delta_colors = [
            "#EF4444" if d > 0 else "#10B981"
            for d in delta_plot_df["Delta_SHAP"]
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
        x_min_d = min(float(delta_plot_df["Delta_SHAP"].min()), -0.20) - 0.45
        x_max_d = max(float(delta_plot_df["Delta_SHAP"].max()), 0.20) + 0.45
        fig_delta.update_layout(
            xaxis=dict(
                title="ΔSHAP (Simulated − Baseline)",
                zeroline=True,
                zerolinewidth=2,
                zerolinecolor="#64748B",
                showgrid=True,
                gridcolor="#F1F5F9",
                range=[x_min_d, x_max_d],
            ),
            yaxis=dict(showgrid=False, tickfont=dict(size=11, color="#1E293B")),
            height=245,
            margin=dict(l=8, r=70, t=12, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_delta, use_container_width=True)

      with tbl_col:
        delta_table_df = shap_delta_df[
            [
                "Friendly_Feature",
                "Baseline_SHAP",
                "Simulated_SHAP",
                "Delta_SHAP",
            ]
        ].rename(
            columns={
                "Friendly_Feature": "Feature",
                "Baseline_SHAP": "Base",
                "Simulated_SHAP": "Sim",
                "Delta_SHAP": "ΔSHAP",
            }
        )
        st.dataframe(
            delta_table_df.style.format({
                "Base": "{:+.2f}",
                "Sim": "{:+.2f}",
                "ΔSHAP": "{:+.3f}",
            }),
            use_container_width=True,
            hide_index=True,
            height=245,
        )

    if abs(prob_diff) < 0.0005:
      interp_summary = (
          f"Simulated inputs show no measurable change ({prob_risk * 100:.1f}% "
          f"→ {sim_prob * 100:.1f}%) for Student #{student_idx}."
      )
    elif prob_diff < 0:
      interp_summary = (
          f"Simulated adjustments lower estimated dropout risk for Student "
          f"#{student_idx} by <b>{abs(prob_diff) * 100:.1f} percentage points</b> "
          f"({prob_risk * 100:.1f}% → {sim_prob * 100:.1f}%)."
      )
    else:
      interp_summary = (
          f"Simulated adjustments raise estimated dropout risk for Student "
          f"#{student_idx} by <b>+{prob_diff * 100:.1f} percentage points</b> "
          f"({prob_risk * 100:.1f}% → {sim_prob * 100:.1f}%)."
      )

    st.markdown(
        f"""
        <div class="cf-note-box">
            <strong>Takeaway:</strong> {interp_summary}<br>
            <span style="color:#64748B;"><strong>Note:</strong> Counterfactual and ΔSHAP results illustrate model sensitivity to indicator changes on a cloned record and are intended to guide advising discussions rather than infer causal effects.</span>
        </div>
        """,
        unsafe_allow_html=True,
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