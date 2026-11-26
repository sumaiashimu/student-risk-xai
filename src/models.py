import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from src.preprocessing import preprocess_pipeline

def train_and_evaluate_models(X_train, X_test, y_train, y_test):
    """
    Trains Baseline Logistic Regression, Random Forest, and XGBoost models.
    Evaluates each model using comprehensive classification metrics.
    """
    # Define candidate models
    models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost": XGBClassifier(n_estimators=100, learning_rate=0.1, random_state=42, eval_metric='logloss')
    }
    
    results = []
    trained_models = {}

    for name, model in models.items():
        print(f"\n[INFO] Training {name}...")
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Calculate evaluation metrics
        acc = accuracy_score(y_test, y_pred)
        bal_acc = balanced_accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)  # Recall for At-Risk class (1)
        macro_f1 = f1_score(y_test, y_pred, average='macro')
        auc = roc_auc_score(y_test, y_prob) if y_prob is not None else np.nan
        
        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Balanced Accuracy": round(bal_acc, 4),
            "Precision (At-Risk)": round(prec, 4),
            "Recall (At-Risk)": round(rec, 4),
            "Macro F1-Score": round(macro_f1, 4),
            "ROC-AUC": round(auc, 4)
        })
        
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    return results_df, trained_models

if __name__ == "__main__":
    path = "data/dataset.csv"
    
    # Run preprocessing pipeline
    X_train, X_test, y_train, y_test, scaler, features = preprocess_pipeline(path)
    
    # Train models and display evaluation metrics
    results_df, trained_models = train_and_evaluate_models(X_train, X_test, y_train, y_test)
    
    print("\n========================================================")
    print("             STAGE 6: MODEL COMPARISON RESULTS          ")
    print("========================================================")
    print(results_df.to_string(index=False))