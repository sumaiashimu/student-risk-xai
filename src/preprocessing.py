import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def clean_feature_names(columns):
    """Sanitize column names for XGBoost compatibility."""
    return [str(col).replace('[', '').replace(']', '').replace('<', '').replace(' ', '_') for col in columns]

def preprocess_pipeline(filepath, target_col='Target', test_size=0.2, random_state=42):
    # 1. Read CSV (automatically detect semicolon or comma delimiter)
    delimiter = ";" if ";" in open(filepath, errors="ignore").readline() else ","
    df_raw = pd.read_csv(filepath, sep=delimiter)

    # Clean header spaces
    df_raw.columns = df_raw.columns.str.strip()

    # 2. Locate Target Column Dynamically
    actual_target_col = None
    for col in df_raw.columns:
        if col.lower() in ['target', 'status', 'dropout', 'output']:
            actual_target_col = col
            break

    if not actual_target_col:
        actual_target_col = df_raw.columns[-1]

    # 3. Safely Map Target Values (Dropout -> 1, Graduate/Enrolled -> 0)
    target_series = df_raw[actual_target_col]
    
    if target_series.dtype == 'object' or isinstance(target_series.iloc[0], str):
        # Convert text labels ('Dropout', 'Graduate', etc.) to 1 or 0
        y = target_series.astype(str).str.strip().str.lower().map(
            lambda x: 1 if x in ['dropout', '1', 'at-risk', 'true'] else 0
        ).astype(int)
    else:
        # If target is already numerical (e.g. 0, 1, 2)
        y = target_series.map(lambda x: 1 if x == 1 else 0).astype(int)

    # 4. Separate Identification / Metadata Columns (e.g. Name, Student_ID)
    id_cols = [c for c in df_raw.columns if c.lower() in ['name', 'student_name', 'id', 'student_id', 'id_student']]

    # 5. Build ML Feature Matrix X
    X = df_raw.drop(columns=id_cols + [actual_target_col], errors='ignore')

    # 6. One-Hot Encode Categorical Features (excluding Name/ID metadata)
    categorical_cols = X.select_dtypes(include=['object', 'category']).columns
    if len(categorical_cols) > 0:
        X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)

    # Impute missing values with median
    X = X.fillna(X.median(numeric_only=True))
    X.columns = clean_feature_names(X.columns)

    # 7. Stratified Split on Dataset Indices to synchronize metadata
    train_idx, test_idx = train_test_split(
        df_raw.index, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train = X.loc[train_idx].reset_index(drop=True)
    X_test = X.loc[test_idx].reset_index(drop=True)
    
    # Keep original un-encoded metadata in X_test_raw for Streamlit display/search
    X_test_raw = df_raw.loc[test_idx].reset_index(drop=True)

    y_train = y.loc[train_idx].reset_index(drop=True)
    y_test = y.loc[test_idx].reset_index(drop=True)

    # 8. Feature Scaling
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train), columns=X.columns)
    X_test_scaled = pd.DataFrame(scaler.transform(X_test), columns=X.columns)

    return X_train_scaled, X_test_scaled, X_test_raw, y_train, y_test, scaler, X.columns.tolist()