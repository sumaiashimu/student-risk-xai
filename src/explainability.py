import shap
import pandas as pd
import numpy as np

def run_shap_explainability(model, X_train, X_test, feature_names):
    """
    Computes SHAP values using TreeExplainer and calculates global mean absolute SHAP importances.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)

    # Handle multi-class / 3D output arrays safely for mean calculation
    vals = shap_values.values
    if vals.ndim == 3:
        vals = vals[:, :, 1]  # Extract positive class (At-Risk / Dropout = 1)

    mean_abs_shap = pd.DataFrame({
        'Feature': feature_names,
        'Mean_SHAP_Value': pd.Series(np.abs(vals).mean(axis=0))
    }).sort_values(by='Mean_SHAP_Value', ascending=False)

    return explainer, shap_values, mean_abs_shap


def get_single_student_explanation(explainer, shap_values, X_test, X_test_raw, student_index=0):
    """
    Pairs raw unscaled student values with SHAP impact scores for individual case inspection.
    Enforces shape alignment between feature names, raw values, and SHAP array dimensions.
    """
    # 1. Safely extract single student SHAP array
    student_shap = shap_values[student_index]
    shap_contribs = student_shap.values

    # Handle 2D single-sample output (e.g., shape (features, classes))
    if shap_contribs.ndim > 1:
        shap_contribs = shap_contribs[:, 1]  # Extract positive class (At-Risk)

    # 2. Retrieve unencoded raw student record
    raw_student_data = X_test_raw.iloc[student_index]
    
    # 3. Map raw values aligned with processed feature columns (X_test)
    raw_values = []
    for col in X_test.columns:
        if col in raw_student_data:
            raw_values.append(raw_student_data[col])
        else:
            # Fallback mapping for dummy/one-hot encoded features
            base_col = col.rsplit('_', 1)[0] if '_' in col else col
            if base_col in raw_student_data:
                raw_values.append(raw_student_data[base_col])
            else:
                raw_values.append(X_test.iloc[student_index][col])

    # 4. Length Verification & Defensive Alignment
    n_features = len(X_test.columns)
    
    if len(raw_values) != n_features:
        raw_values = raw_values[:n_features]
        
    if len(shap_contribs) != n_features:
        # Fallback: recalculate individual sample if cached matrix size shifted
        shap_contribs = explainer(X_test.iloc[[student_index]]).values
        if shap_contribs.ndim > 1:
            shap_contribs = shap_contribs.squeeze()
            if shap_contribs.ndim > 1:
                shap_contribs = shap_contribs[:, 1]

    # 5. Build final structured local explanation DataFrame
    explanation_df = pd.DataFrame({
        'Feature': X_test.columns,
        'Raw_Value': raw_values,
        'SHAP_Contribution': shap_contribs
    }).sort_values(by='SHAP_Contribution', key=abs, ascending=False)

    return explanation_df