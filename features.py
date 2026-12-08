import json
import os
import numpy as np
from statistics import stdev
from typing import List, Dict, Any, Optional

# Import core logic from the user's v32 script
from v32 import Box, extract_boxes, detect_columns_pairwise, check_top_image_dominance

# All paths are relative to this project folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def get_layout_features(json_data: List[Dict[str, Any]], jsonl_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extracts a rich feature vector from OCR JSON and Metadata JSONL.
    """
    boxes = extract_boxes(json_data)
    
    # 1. Get Column Features from v32 logic
    v32_result = detect_columns_pairwise(boxes, jsonl_data)
    num_columns = v32_result.get("num_columns", 1)
    is_multi_column = 1 if v32_result.get("is_multi_column", False) else 0
    
    # Page Dimensions
    page_width = jsonl_data.get("input_width", 1.0)
    page_height = jsonl_data.get("input_height", 1.0)
    page_area = page_width * page_height
    
    # 2. Block Logic
    text_boxes = [b for b in boxes if b.category.lower() in ["text", "section-header", "title", "list-item"]]
    picture_boxes = [b for b in boxes if b.category.lower() == "picture"]
    caption_boxes = [b for b in boxes if b.category.lower() == "caption"]
    
    # Counts
    num_text_blocks = len(text_boxes)
    num_picture_blocks = len(picture_boxes)
    num_caption_blocks = len(caption_boxes)
    
    # Areas
    text_area = sum(b.area for b in text_boxes)
    picture_area = sum(b.area for b in picture_boxes)
    
    # Ratios
    text_area_ratio = text_area / page_area if page_area > 0 else 0
    image_area_ratio = picture_area / page_area if page_area > 0 else 0
    aspect_ratio = page_height / page_width if page_width > 0 else 0
    
    # Alignment Distribution
    alignments = [item.get("alignment", "left").lower() for item in json_data]
    total_items = len(alignments)
    justify_ratio = alignments.count("justify") / total_items if total_items > 0 else 0
    
    # 3. Robust Features (Requested by User)
    
    # Text block height variance
    text_heights = [b.h for b in text_boxes]
    height_variance = stdev(text_heights) if len(text_heights) > 1 else 0
    
    # Small blocks count (Threshold: < 1% of page area)
    small_block_threshold = 0.01 * page_area
    num_small_blocks = sum(1 for b in text_boxes if b.area < small_block_threshold)
    
    # Max block width ratio
    max_w = max([b.w for b in boxes]) if boxes else 0
    max_block_width_ratio = max_w / page_width if page_width > 0 else 0
    
    # 4. Proximity Features
    # Score how many captions are near images (e.g., within 5% of page height)
    proximity_score = 0
    for c in caption_boxes:
        for p in picture_boxes:
            dist = abs(c.y0 - p.y1) # Vertical distance between picture bottom and caption top
            if dist < (0.05 * page_height):
                proximity_score += 1
                break
    
    # 5. New Features for Magazine vs Newspaper
    has_top_img_dominance = 1 if check_top_image_dominance(boxes, page_height) else 0
    block_density = (num_text_blocks + num_picture_blocks) / page_area if page_area > 0 else 0
    title_to_text_ratio = len([b for b in boxes if b.category.lower() == "title"]) / num_text_blocks if num_text_blocks > 0 else 0

    return {
        "num_columns": num_columns,
        "is_multi_column": is_multi_column,
        "num_text_blocks": num_text_blocks,
        "num_picture_blocks": num_picture_blocks,
        "num_caption_blocks": num_caption_blocks,
        "text_area_ratio": text_area_ratio,
        "image_area_ratio": image_area_ratio,
        "aspect_ratio": aspect_ratio,
        "justify_ratio": justify_ratio,
        "height_variance": height_variance,
        "num_small_blocks": num_small_blocks,
        "max_block_width_ratio": max_block_width_ratio,
        "caption_proximity": proximity_score,
        "top_image_dominance": has_top_img_dominance,
        "block_density": block_density,
        "title_to_text_ratio": title_to_text_ratio
    }

if __name__ == "__main__":
    # Test on the sample data
    sample_json_path = os.path.join(BASE_DIR, "data_example", "Scan 49", "Scan 49.json")
    sample_jsonl_path = os.path.join(BASE_DIR, "data_example", "Scan 49", "Scan 49.jsonl")
    
    with open(sample_json_path, 'r', encoding='utf-8') as f:
        j_data = json.load(f)
    with open(sample_jsonl_path, 'r', encoding='utf-8') as f:
        jl_data = json.loads(f.readline())
        
    features = get_layout_features(j_data, jl_data)
    print(json.dumps(features, indent=2))
