import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    auc,
    confusion_matrix
)
from xgboost import XGBClassifier
import joblib

# Configuration
FEATURES_PATH = "data/processed/features.csv"
MODELS_DIR = "models"
MODEL_OUTPUT_PATH = f"{MODELS_DIR}/xgb_fraud_model.json"

def load_data(file_path):
    """Loads the precomputed feature matrix."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Feature matrix not found at {file_path}. Run features.py first.")
        
    df = pd.read_csv(file_path)
    print(f"[INFO] Loaded feature matrix from {file_path}")
    print(f"[INFO] Shape: {df.shape}")
    return df

def prepare_data(df):
    """Prepares features and target variable, separating IDs and targets."""
    # Define features and label
    target_col = 'is_fraud'
    ignore_cols = ['user_id', 'name', target_col]
    
    # Feature columns list
    feature_cols = [col for col in df.columns if col not in ignore_cols]
    
    X = df[feature_cols]
    y = df[target_col]
    
    print(f"[INFO] Features count: {len(feature_cols)}")
    print(f"[INFO] Selected Features: {feature_cols}")
    
    return X, y, feature_cols

def train_and_evaluate(X, y, feature_names):
    """Splits, trains XGBoost, evaluates and prints detailed metrics."""
    # 1. Stratified Train-Test Split (80-20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    
    print(f"[INFO] Training set size: {X_train.shape[0]} samples")
    print(f"[INFO] Test set size: {X_test.shape[0]} samples")
    print(f"[INFO] Training class distribution: {np.bincount(y_train)}")
    print(f"[INFO] Test class distribution: {np.bincount(y_test)}")
    
    # 2. Calculate scale_pos_weight for class imbalance
    num_neg = np.sum(y_train == 0)
    num_pos = np.sum(y_train == 1)
    scale_pos_weight = num_neg / num_pos
    print(f"[INFO] Imbalance ratio (Negative/Positive): {scale_pos_weight:.4f}")
    print(f"[INFO] Using cost-sensitive learning (scale_pos_weight={scale_pos_weight:.4f})")
    
    # 3. Train XGBoost Classifier
    print("[INFO] Training cost-sensitive XGBoost classifier...")
    model = XGBClassifier(
        n_estimators=150,
        max_depth=5,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        eval_metric='aucpr',
        use_label_encoder=False
    )
    model.fit(X_train, y_train)
    
    # 4. Predictions & Probability
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # 5. Calculate Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    # PR-AUC Calculation
    precisions, recalls, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recalls, precisions)
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    # Print stunning text report
    print("\n" + "="*50)
    print("      PHASE 2 MODEL EVALUATION REPORT")
    print("="*50)
    print(f"Model Type:               XGBoost Classifier (Cost-Sensitive)")
    print(f"Test Accuracy:            {accuracy:.4f}")
    print(f"Test Precision:           {precision:.4f} (Flagged users that were actual fraud)")
    print(f"Test Recall (Sensitivity): {recall:.4f} (Actual fraudsters successfully caught)")
    print(f"Test F1 Score:            {f1:.4f}")
    print(f"ROC-AUC:                  {roc_auc:.4f}")
    print(f"PR-AUC (Primary Metric):  {pr_auc:.4f}")
    print("-"*50)
    print("CONFUSION MATRIX:")
    print(f"                  Predicted Benign   Predicted Fraud")
    print(f"Actual Benign           {tn:<15}   {fp:<15}")
    print(f"Actual Fraud            {fn:<15}   {tp:<15}")
    print("-"*50)
    print("METRIC INTERPRETATION:")
    if precision > 0.85 and recall > 0.85:
        print("[EXCELLENT] High Precision & High Recall. Extremely reliable detection with low false alarm rate.")
    elif precision < 0.60:
        print("[WARNING] Low Precision. Model generates high false alarms. Consider increasing classification threshold.")
    elif recall < 0.60:
        print("[WARNING] Low Recall. Sophisticated fraudulent accounts are leaking past the model. Engineer more graph features.")
    else:
        print("[GOOD] Stable performance across both Precision and Recall.")
    print("="*50)
    
    # 6. Feature Importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n[INFO] FEATURE IMPORTANCE RANKINGS:")
    print(f"{'Rank':<5} | {'Feature Name':<25} | {'Gini Importance':<15}")
    print("-"*53)
    for r in range(len(indices)):
        idx = indices[r]
        print(f"{r+1:<5} | {feature_names[idx]:<25} | {importances[idx]:.6f}")
    print("-"*53)
    
    return model

def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    try:
        # 1. Load feature matrix
        df = load_data(FEATURES_PATH)
        
        # 2. Separate features & target
        X, y, feature_names = prepare_data(df)
        
        # 3. Train & Evaluate
        model = train_and_evaluate(X, y, feature_names)
        
        # 4. Save trained model
        print(f"\n[INFO] Saving model to {MODEL_OUTPUT_PATH}...")
        model.save_model(MODEL_OUTPUT_PATH)
        
        # Also save feature names list for easier inferences
        joblib.dump(feature_names, f"{MODELS_DIR}/feature_names.pkl")
        
        print("[SUCCESS] Training pipeline completed successfully.")
        
    except Exception as e:
        print(f"[ERROR] Failed model training: {e}")

if __name__ == "__main__":
    main()
