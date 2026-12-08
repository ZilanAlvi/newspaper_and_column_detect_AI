# Newspaper Detection Implementation Plan (Simplified Hybrid)

A practical, high-accuracy approach leveraging existing layout data and column detection logic.

## Proposed Approach: Two-Expert Hybrid

Instead of over-engineering with heavy vision models or complex ensembles, we use a "Confidence Gating" strategy between two specialized models.

### 1. The Layout Expert (XGBoost)
- **Inputs**: Features extracted from **JSON**, **JSONL**, and your **v32.py** logic.
- **Feature List**:
    - `num_columns`: Estimated column count (from `v32.py`).
    - `is_multi_column`: Boolean flag (from `v32.py`).
    - `block_counts`: Count of `Text`, `Picture`, `Caption`, `Section-header`.
    - `alignment_ratios`: Percentage of blocks that are `justify`, `left`, `right`, `center`.
    - `text_area_ratio`: Sum of text block areas divided by page area.
    - `image_area_ratio`: Sum of picture block areas divided by page area.
    - `aspect_ratio`: `input_height / input_width` (from JSONL).
    - `avg_block_width_ratio`: Average block width relative to page width.
    - `caption_image_proximity`: Score of how many captions are near images.
    - **Robust Features (NEW)**:
        - `text_block_height_variance`: Std dev of text block heights (detects layout complexity).
        - `num_small_blocks`: Count of blocks below an area threshold (detects snippets).
        - `max_block_width_ratio`: Width of the widest block / Page width (helps detect posters/signs).
- **Why**: These features capture the structural "footprint" of a newspaper page.
- **Role**: Handles 90%+ of cases based on the structural "DNA" of a newspaper.

### 2. The Vision Expert (Secondary Fallback)
- **Model**: MobileNetV2 or MobileNetV3-Small.
- **Role**: Only triggered when the Layout Expert is "unsure" (low confidence).
- **Focus**: Distinguishing physical paper texture/ink from digital screenshots or clean PDF layouts.

## Decision Logic
```python
if layout_model.confidence > 0.8:
    return layout_model.prediction
else:
    return vision_model.prediction
```

## Proposed Changes

### Data Engineering
- [NEW] `features.py`: Extracts the specific feature vector (columns, ratios, alignment) from JSON. Integrates your existing column code.

### Model Development
- [NEW] `train_layout.py`: Training script for the XGBoost model using the extracted features.
- [NEW] `inference.py`: Implements the confidence gating logic between Layout and Vision models.

## Why This Wins
- **Best Accuracy**: Leverages the strongest signal (structure) first.
- **Fast**: Layout inference takes <5ms; CNN only runs when needed.
- **Maintainable**: No complex YOLO pipelines or meta-classifiers.
