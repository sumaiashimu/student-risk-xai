import pandas as pd
import numpy as np
import os

def process_full_oulad_data(data_dir="oulad_data", output_path="data/oulad_processed.csv", early_cutoff_days=30):
    """
    Ingests all 7 relational OULAD CSV tables, aggregates early VLE engagement,
    early assessment submissions, course information, and demographic profiles
    into a single ML-ready dataset without temporal data leakage.
    """
    print("📦 Ingesting all 7 OULAD CSV tables...")
    
    student_info = pd.read_csv(os.path.join(data_dir, "studentInfo.csv"))
    student_reg = pd.read_csv(os.path.join(data_dir, "studentRegistration.csv"))
    student_vle = pd.read_csv(os.path.join(data_dir, "studentVle.csv"))
    vle = pd.read_csv(os.path.join(data_dir, "vle.csv"))
    assessments = pd.read_csv(os.path.join(data_dir, "assessments.csv"))
    student_assessment = pd.read_csv(os.path.join(data_dir, "studentAssessment.csv"))
    courses = pd.read_csv(os.path.join(data_dir, "courses.csv"))

    # Determine correct click column name in studentVle.csv
    click_col = 'sum_click' if 'sum_click' in student_vle.columns else 'sum_clicks'

    # 1. ENCODE BINARY TARGET RISK (1 = Withdrawn/Fail, 0 = Pass/Distinction)
    print("🎯 Encoding target variable: 1 (Withdrawn/Fail) vs 0 (Pass/Distinction)...")
    student_info['risk_target'] = student_info['final_result'].apply(
        lambda x: 1 if x in ['Withdrawn', 'Fail'] else 0
    )

    # 2. AGGREGATE VLE ENGAGEMENT (FIRST N DAYS ONLY)
    print(f"⏳ Extracting early VLE interactions (First {early_cutoff_days} days)...")
    early_vle = student_vle[student_vle['date'] <= early_cutoff_days]
    
    vle_summary = early_vle.groupby(['id_student', 'code_module', 'code_presentation']).agg(
        early_vle_clicks=(click_col, 'sum'),
        early_active_days=('date', 'nunique')
    ).reset_index()

    # 3. AGGREGATE EARLY ASSESSMENT PERFORMANCE
    print(f"📝 Extracting early assessment submissions (Due on/before Day {early_cutoff_days})...")
    merged_assessments = pd.merge(student_assessment, assessments, on='id_assessment', how='inner')
    
    # Ensure numeric types
    merged_assessments['date_submitted'] = pd.to_numeric(merged_assessments['date_submitted'], errors='coerce')
    merged_assessments['score'] = pd.to_numeric(merged_assessments['score'], errors='coerce')
    
    early_assess = merged_assessments[merged_assessments['date_submitted'] <= early_cutoff_days]
    
    assess_summary = early_assess.groupby(['id_student', 'code_module', 'code_presentation']).agg(
        early_avg_score=('score', 'mean'),
        early_assessments_submitted=('id_assessment', 'count')
    ).reset_index()

    # 4. MERGE TABLES INTO SINGLE DATASET
    print("🔗 Merging student, course, assessment, and engagement features...")
    df = pd.merge(student_info, student_reg, on=['id_student', 'code_module', 'code_presentation'], how='left')
    df = pd.merge(df, courses, on=['code_module', 'code_presentation'], how='left')
    df = pd.merge(df, vle_summary, on=['id_student', 'code_module', 'code_presentation'], how='left')
    df = pd.merge(df, assess_summary, on=['id_student', 'code_module', 'code_presentation'], how='left')

    # 5. IMPUTATION & CLEANING
    df['early_vle_clicks'] = df['early_vle_clicks'].fillna(0)
    df['early_active_days'] = df['early_active_days'].fillna(0)
    df['early_assessments_submitted'] = df['early_assessments_submitted'].fillna(0)
    df['early_avg_score'] = df['early_avg_score'].fillna(0)
    
    if 'date_registration' in df.columns:
        df['date_registration'] = pd.to_numeric(df['date_registration'], errors='coerce')
        df['date_registration'] = df['date_registration'].fillna(df['date_registration'].median())

    cols_to_keep = [
        'code_module', 'code_presentation', 'gender', 'region', 
        'highest_education', 'imd_band', 'age_band', 'num_of_prev_attempts', 
        'studied_credits', 'disability', 'date_registration', 
        'module_presentation_length', 'early_vle_clicks', 'early_active_days', 
        'early_assessments_submitted', 'early_avg_score', 'risk_target'
    ]
    
    clean_df = df[cols_to_keep].copy()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    clean_df.to_csv(output_path, index=False)
    
    print(f"\n✅ Processing complete! OULAD dataset saved to '{output_path}'.")
    print(f"📊 Dataset Dimensions: {clean_df.shape[0]} rows × {clean_df.shape[1]} columns.")
    print(f"⚖️ Risk Class Balance: At-Risk ({clean_df['risk_target'].sum()}) | Safe ({(clean_df['risk_target'] == 0).sum()})")

if __name__ == "__main__":
    process_full_oulad_data()