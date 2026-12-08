import os
import json
import csv
import pandas as pd
from typing import List, Dict, Any
from features import get_layout_features

# All paths are relative to this project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Paths
NEWSPAPER_DIRS = [
    os.path.join(BASE_DIR, "data_example"),
    os.path.join(BASE_DIR, "test", "newspaper")
]
NON_NEWSPAPER_DIRS = [
    os.path.join(BASE_DIR, "non_newspaper_data_example"),
    os.path.join(BASE_DIR, "test", "not newspaper")
]
OUTPUT_CSV = os.path.join(BASE_DIR, "newspaper_dataset.csv")

def process_newspaper_data():
    dataset = []
    for dir_path in NEWSPAPER_DIRS:
        if not os.path.exists(dir_path):
            continue
            
        print(f"Processing newspaper directory: {dir_path}")
        
        # Check if dir_path itself contains json/jsonl (leaf) or subfolders
        has_metadata = any(f.endswith(".jsonl") for f in os.listdir(dir_path))
        folders = [dir_path] if has_metadata else [os.path.join(dir_path, d) for d in os.listdir(dir_path) if os.path.isdir(os.path.join(dir_path, d))]

        for folder in folders:
            # Find JSON and JSONL
            json_file = None
            jsonl_file = None
            for file in os.listdir(folder):
                if file.endswith(".json") and not file.endswith("_page_0.json"):
                    json_file = os.path.join(folder, file)
                if file.endswith(".jsonl"):
                    jsonl_file = os.path.join(folder, file)
            
            if json_file and jsonl_file:
                try:
                    with open(json_file, 'r', encoding='utf-8') as f:
                        j_data = json.load(f)
                    with open(jsonl_file, 'r', encoding='utf-8') as f:
                        jl_data = json.loads(f.readline())
                    
                    features = get_layout_features(j_data, jl_data)
                    features["label"] = 1 # Newspaper
                    features["source"] = os.path.basename(folder)
                    dataset.append(features)
                except Exception as e:
                    print(f"Error processing {folder}: {e}")
    return dataset

def process_non_newspaper_data():
    dataset = []
    for directory in NON_NEWSPAPER_DIRS:
        if not os.path.exists(directory):
            continue
            
        print(f"Processing non-newspaper directory: {directory}")
        
        # Check for nested folders first (like in test/not newspaper)
        subdirs = [os.path.join(directory, d) for d in os.listdir(directory) if os.path.isdir(os.path.join(directory, d))]
        
        folders_to_process = subdirs if subdirs else [directory]
        
        for folder in folders_to_process:
            files = [f for f in os.listdir(folder) if f.endswith(".json") or f.endswith(".jsonl")]
            bases = {}
            for f in files:
                base = os.path.splitext(f)[0]
                if base not in bases:
                    bases[base] = {"json": None, "jsonl": None}
                if f.endswith(".json") and not f.endswith("_page_0.json"):
                    bases[base]["json"] = os.path.join(folder, f)
                elif f.endswith(".jsonl"):
                    bases[base]["jsonl"] = os.path.join(folder, f)

            for base, paths in bases.items():
                if paths["json"] and paths["jsonl"]:
                    try:
                        with open(paths["json"], 'r', encoding='utf-8') as f:
                            j_data = json.load(f)
                        with open(paths["jsonl"], 'r', encoding='utf-8') as f:
                            jl_data = json.loads(f.readline())
                        
                        if not isinstance(j_data, list):
                            continue
                            
                        features = get_layout_features(j_data, jl_data)
                        features["label"] = 0 # Non-Newspaper
                        features["source"] = f"{os.path.basename(directory)}_{base}"
                        dataset.append(features)
                    except Exception as e:
                        pass
    return dataset

def main():
    print("Collecting Newspaper data...")
    newspaper_data = process_newspaper_data()
    print(f"Found {len(newspaper_data)} newspaper samples.")
    
    print("Collecting Non-Newspaper data...")
    non_newspaper_data = process_non_newspaper_data()
    print(f"Found {len(non_newspaper_data)} non-newspaper samples.")
    
    # Balance or at least combine
    full_dataset = newspaper_data + non_newspaper_data
    df = pd.DataFrame(full_dataset)
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Dataset saved to {OUTPUT_CSV}")

if __name__ == "__main__":
    main()
