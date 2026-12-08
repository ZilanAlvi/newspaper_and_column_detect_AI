import os
import json
import xgboost as xgb
import pandas as pd
from features import get_layout_features

# All paths are relative to this project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

print("Inference script started...", flush=True)

# Paths
MODEL_PATH = os.path.join(BASE_DIR, "newspaper_classifier.json")

class NewspaperDetector:
    def __init__(self, model_path):
        self.model = xgb.XGBClassifier()
        self.model.load_model(model_path)
        
    def predict(self, json_data, jsonl_data):
        # Extract features
        features = get_layout_features(json_data, jsonl_data)
        
        # Convert to DataFrame for prediction (XGBoost needs feature names if trained with them)
        # Note: We must drop metadata labels like 'label' and 'source' used in training
        df = pd.DataFrame([features])
        
        # Get probability
        probs = self.model.predict_proba(df)[0]
        prediction = self.model.predict(df)[0]
        confidence = probs[prediction]
        
        # logic for "Newspaper"
        is_newspaper = bool(prediction == 1)
        
        return {
            "is_newspaper": is_newspaper,
            "confidence": float(confidence),
            "features": features
        }

def run_test(target_path):
    print(f"Loading detector from {MODEL_PATH}...", flush=True)
    detector = NewspaperDetector(MODEL_PATH)
    print("Detector loaded.", flush=True)
    
    # Check if target_path is a single directory or a parent directory
    print(f"Checking path: {target_path}", flush=True)
    folders_to_test = []
    if os.path.isdir(target_path):
        # Check if it's a leaf folder containing json/jsonl
        has_metadata = any(f.endswith(".jsonl") for f in os.listdir(target_path))
        if has_metadata:
            folders_to_test.append(target_path)
        else:
            # It's a parent folder, find all subfolders
            for sub in os.listdir(target_path):
                sub_path = os.path.join(target_path, sub)
                if os.path.isdir(sub_path):
                    folders_to_test.append(sub_path)

    for folder in folders_to_test:
        json_file = None
        jsonl_file = None
        for file in os.listdir(folder):
            if file.endswith(".json") and not file.endswith("_page_0.json"):
                json_file = os.path.join(folder, file)
            if file.endswith(".jsonl"):
                jsonl_file = os.path.join(folder, file)
        
        if json_file and jsonl_file:
            with open(json_file, 'r', encoding='utf-8') as f:
                j_data = json.load(f)
            with open(jsonl_file, 'r', encoding='utf-8') as f:
                jl_data = json.loads(f.readline())
            
            result = detector.predict(j_data, jl_data)
            print(f"\n--- Results for {os.path.basename(folder)} ---")
            print(f"Prediction: {'NEWSPAPER' if result['is_newspaper'] else 'NOT NEWSPAPER'}")
            print(f"Confidence: {result['confidence']:.4f}")
            print("Features Profile:")
            for k, v in result['features'].items():
                print(f"  {k}: {v}")
        else:
            print(f"Skipping {folder}: Missing json or jsonl")

if __name__ == "__main__":
    import sys
    test_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "test", "newspaper", "signal-2025-11-28-234821")
    run_test(test_path)
