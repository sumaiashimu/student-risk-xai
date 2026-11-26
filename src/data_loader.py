import pandas as pd

def load_and_clean_uci_data(data_path: str) -> pd.DataFrame:
    """
    Loads the UCI Student dataset, normalizes column names,
    and removes 2nd-semester features to avoid temporal data leakage.
    """
    # Read the dataset (UCI uses semicolon ';' separators)
    df = pd.read_csv(data_path, sep=';')
    
    # Standardize column names (lowercase, replace spaces/quotes with underscores)
    df.columns = df.columns.str.strip().str.replace('"', '').str.replace("'", '')
    df.columns = df.columns.str.replace(' ', '_').str.lower()
    
    # Find all 2nd semester columns that cause temporal leakage
    leakage_columns = [col for col in df.columns if '2nd_sem' in col]
    
    print(f"[INFO] Raw dataset shape: {df.shape}")
    print(f"[INFO] Removing {len(leakage_columns)} leakage columns to simulate early-stage prediction.")
    
    # Drop second semester features
    df_early = df.drop(columns=leakage_columns)
    print(f"[INFO] Early-stage dataset shape: {df_early.shape}")
    
    return df_early

def prepare_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    """
    Reformulates target:
      - 'Dropout'  -> 1 (At-Risk)
      - 'Graduate' -> 0 (Not At-Risk)
    Excludes 'Enrolled' for binary benchmark.
    """
    df_filtered = df[df['target'].isin(['Dropout', 'Graduate'])].copy()
    
    # Map target
    target_map = {'Dropout': 1, 'Graduate': 0}
    df_filtered['risk_target'] = df_filtered['target'].map(target_map)
    df_filtered = df_filtered.drop(columns=['target'])
    
    print("\n[INFO] Cleaned Target Distribution:")
    print(df_filtered['risk_target'].value_counts(normalize=True))
    
    return df_filtered

if __name__ == "__main__":
    path = "data/dataset.csv"
    try:
        raw_data = load_and_clean_uci_data(path)
        clean_data = prepare_binary_target(raw_data)
        print("\n✅ Success! Your data loader works perfectly.")
    except FileNotFoundError:
        print("\n❌ File not found! Please check that 'dataset.csv' is inside the 'data/' folder.")