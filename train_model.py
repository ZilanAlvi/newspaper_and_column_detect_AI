import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib
import os

# All paths are relative to this project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths
DATASET_CSV = os.path.join(BASE_DIR, "newspaper_dataset.csv")
MODEL_PATH = os.path.join(BASE_DIR, "newspaper_classifier.json")
TEST_RESULTS_CSV = os.path.join(BASE_DIR, "test_results.csv")

def train():
    if not os.path.exists(DATASET_CSV):
        print(f"Error: Dataset {DATASET_CSV} not found.")
        return

    # Load data
    df = pd.read_csv(DATASET_CSV)
    
    # Features and Labels
    # We keep 'source' for the split but drop it during model.fit
    X = df.drop(columns=["label"])
    y = df["label"]
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns used for training: {list(X.columns)}")

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # Separate features and source for training
    X_train_features = X_train.drop(columns=["source"])
    X_test_features = X_test.drop(columns=["source"])
    
    # Initialize XGBoost
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    # Train
    print("Training model...")
    model.fit(X_train_features, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_features)
    probs = model.predict_proba(X_test_features)
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n--- Model Evaluation ---")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    
    # Save model
    model.save_model(MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")

    # Create a detailed results DataFrame
    X_test_reset = X_test.reset_index(drop=True)
    y_test_reset = y_test.reset_index(drop=True)
    
    results_df = X_test_reset.copy()
    results_df["actual_label"] = y_test_reset
    results_df["predicted_label"] = y_pred
    results_df["confidence"] = [probs[i][y_pred[i]] for i in range(len(y_pred))]
    
    # Mark if Correct
    results_df["is_correct"] = results_df["actual_label"] == results_df["predicted_label"]
    
    # Save to CSV
    results_df.to_csv(TEST_RESULTS_CSV, index=False)
    print(f"Detailed test results saved to {TEST_RESULTS_CSV}")
    
    # Feature Importance
    importances = model.feature_importances_
    feat_imp = pd.Series(importances, index=X_train_features.columns).sort_values(ascending=False)
    print("\n--- Feature Importance ---")
    print(feat_imp)

if __name__ == "__main__":
    train()
