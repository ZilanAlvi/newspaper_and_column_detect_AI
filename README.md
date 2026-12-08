# 📰 Multi-Column Layout Detection & Newspaper Page Classification

A fast, explainable engine that reads the **layout output of an OCR model** and decides whether a scanned page is **single- or multi-column**, and **how many columns** it has. It reaches **97% accuracy** on both tasks.

On top of it, an **in-development** classifier uses 16 layout features (including the column signal) to tell **newspaper pages** apart from other documents.

---

## Table of Contents

- [Overview](#overview)
- [Results](#results)
- [System Architecture](#system-architecture)
- [How It Works](#how-it-works)
  - [1. Column detection](#1-column-detection-v32py)
  - [2. Newspaper page classification (in development)](#2-newspaper-page-classification-in-development)
- [Codebase](#codebase)
- [Input Format](#input-format)
- [Getting Started](#getting-started)
- [Configuration Reference](#configuration-reference)
- [Design Decisions](#design-decisions)
- [Roadmap](#roadmap)
- [Author](#author)

---

## Overview

Newspapers, magazines, gazettes and reports are often printed in two, three or more columns. If an OCR pipeline doesn't know a page is multi-column, it can read text **straight across columns**, scrambling the reading order and the reconstructed document.

Simple heuristics break on real scans:

- **full-width headlines and banners** span every column,
- **signatures, stamps and side notes** sit beside paragraphs without being a column,
- **pictures** interrupt the text flow, and
- scans are **noisy, skewed or rescaled**.

This project solves the problem **using only the layout information the OCR model already produces** (block bounding boxes and categories), with no extra image processing and no training data, and every decision is explainable.

---

## Results

### Column detection (`v32.py`)

| Task | Accuracy |
|---|---:|
| Single- vs multi-column classification | **97%** |
| Exact number of columns | **97%** |

- Rule-based: **no training data required**.
- Runs on existing OCR layout output, adding negligible time per page.
- Handles pages with **1–5 columns**, mixed with full-width headlines, pictures and captions.
- Every decision reports the **rule that fired**, so errors are easy to trace.

### Newspaper page classification

🚧 **In development.** Only one model (XGBoost) has been trained and tested so far, on a small dataset. More models (including an image-based fallback) will be evaluated, the dataset will be expanded, and evaluation will use stricter train/test separation before a final accuracy is reported. See the [Roadmap](#roadmap).

---

## System Architecture

```mermaid
flowchart LR
    A[(OCR layout JSON<br/>boxes + categories)] --> B[Page geometry<br/>metadata + scaling check]
    B --> C[Candidate filter<br/>drop very wide & tiny blocks]
    C --> D[Pairwise scan<br/>side-by-side blocks<br/>overlap >= 20%, gap >= 1%]
    D --> E[Interval statistics<br/>merged heights, span,<br/>content dominance]
    E --> F{6 decision rules<br/>A - F}
    F -->|single| G([1 column])
    F -->|multi| H[Column counting<br/>1-D clustering of<br/>block centres]
    H --> I([2 - 5 columns])

    G --> J[16 layout features]
    I --> J
    J --> K[XGBoost classifier<br/>newspaper / not newspaper]
    K -.->|planned: low confidence| L[Image model fallback<br/>MobileNet]
```

---

## How It Works

### 1. Column detection (`v32.py`)

**Step 1: Page geometry.** The page size comes from the metadata (`.jsonl`). If box coordinates exceed the declared size (a rescaled image), the engine falls back to the boxes' own extent so the rules always use consistent units.

**Step 2: Filter noise.** Only meaningful layout categories are analysed (Text, List-item, Caption, Section-header, Table, Picture, Page-header, Page-footer, Title). Then:

- blocks **wider than 92%** of the page (full-width headlines and banners) are excluded from the side-by-side analysis,
- blocks **narrower than 5%** (page numbers, specks) are removed, and
- the engine notes whether **wide body text** (≥ 70% of page width) dominates the page, a strong sign of a single-column document.

**Step 3: Pairwise side-by-side scan.** Blocks are sorted top to bottom and each nearby pair is compared. A pair is **parallel** when the blocks:

1. overlap vertically by **≥ 20%** of the shorter block, and
2. are separated horizontally by a real gap (**≥ 1%** of page width).

Pairs are tracked as *text–text*, *mixed* (text beside a picture) and *strict body-text*. Pairs with very unequal widths (**> 3:1**) aren't counted as clean text rows, because a signature beside a paragraph is not a column.

**Step 4: Interval statistics.** Vertical ranges of parallel pairs are merged into intervals to measure:

- the share of page height covered by side-by-side content,
- how many separate multi-column regions exist and how far they span,
- the tallest continuous side-by-side text region, and
- the share of page content that sits in parallel blocks.

**Step 5: Six decision rules.** The page is multi-column if any rule fires:

| Rule | Name | Fires when |
|---|---|---|
| A | High density | side-by-side text covers ≥ 25% of page height |
| B | Mixed content | side-by-side text + pictures cover ≥ 40% of page height |
| C | Distributed structure | ≥ 3 multi-column regions spanning ≥ 20% of the page |
| D | Content dominance | ≥ 50% of the page's content sits in parallel blocks |
| E | Clean text rows | repeated rows of similar-width text pairs (≥ 5% of page height) |
| F | Substantial single block | one tall side-by-side text region (≥ 10% of page height) |

**Step 6: Count the columns.** For multi-column pages, column-spanning blocks (wider than ~1.7× the median block width) are removed, and the remaining parallel text blocks are grouped by horizontal centre with **1-D clustering**. A group counts as a column only if it covers **≥ 5%** of the page height. The result is limited to **2–5 columns**.

**Output** per page: `is_multi_column`, `num_columns`, the coverage ratio and the **reason** (rule) behind the decision. Batch runs also write a CSV summary.

### 2. Newspaper page classification (in development)

`features.py` turns each page's layout into **16 features**, using the column detector as a key signal:

| Group | Features |
|---|---|
| Columns | `num_columns`, `is_multi_column` |
| Block counts | `num_text_blocks`, `num_picture_blocks`, `num_caption_blocks` |
| Coverage | `text_area_ratio`, `image_area_ratio` |
| Page shape & style | `aspect_ratio`, `justify_ratio` |
| Layout complexity | `height_variance`, `num_small_blocks`, `max_block_width_ratio` |
| Structure cues | `caption_proximity` (captions directly under pictures), `top_image_dominance` (large top picture, typical of covers) |
| Density | `block_density`, `title_to_text_ratio` |

`train_model.py` trains an **XGBoost** classifier (100 trees, depth 4, learning rate 0.1) on a balanced dataset with a stratified 80/20 split, and saves the model, per-sample test results and feature importances.

`inference.py` loads the model and classifies one page folder or a whole directory, printing the prediction, its confidence and the full feature profile.

**Planned design:** a two-model setup in which the layout model decides when it is confident (> 0.8), and an image model (MobileNet) handles uncertain cases, e.g. telling printed newspaper texture apart from clean digital layouts.

---

## Codebase

```text
.
├── v32.py                    # Column detection engine (rules A–F, column counting, CSV summary)
├── features.py               # 16-feature extraction from OCR layout JSON + metadata
├── data_loader.py            # Builds the labelled dataset CSV from newspaper / non-newspaper folders
├── train_model.py            # Trains and evaluates the XGBoost classifier, saves model + results
├── inference.py              # NewspaperDetector: classifies a page folder or a directory of folders
├── implementation_plan.md    # Design notes for the two-model (layout + image) approach
├── newspaper_dataset.csv     # Extracted feature dataset (one row per page)
├── newspaper_classifier.json # Trained XGBoost model
├── test_results.csv          # Per-sample predictions on the held-out split
├── test_dataset_split.csv    # Features of the held-out split
├── test/                     # Sample OCR outputs for quick checks
│   ├── newspaper/
│   └── not newspaper/
└── requirements.txt
```

| File | What to look at |
|---|---|
| `v32.py` → `detect_columns_pairwise()` | Filtering, the pairwise scan and the six decision rules |
| `v32.py` → `estimate_num_columns()` | Spanner removal and 1-D clustering of block centres |
| `features.py` → `get_layout_features()` | How layout becomes a 16-dimensional feature vector |
| `train_model.py` | Training, evaluation report and feature importance |

---

## Input Format

The engine works on the output of a layout-aware OCR model. Each page lives in its own folder:

```text
page_folder/
├── page.json     # list of layout blocks
├── page.jsonl    # page metadata (first line)
└── page.jpg      # optional: layout visualisation
```

**`page.json`**: one object per detected block:

```json
[
  { "bbox": [251, 259, 1636, 333], "category": "Text", "text": "...", "alignment": "left" },
  { "bbox": [247, 386, 2416, 659], "category": "Picture" }
]
```

**`page.jsonl`**: metadata with the page size used for normalisation:

```json
{ "page_no": 0, "input_width": 1428, "input_height": 1960 }
```

---

## Getting Started

### Prerequisites

- Python **3.10+**
- OCR layout outputs in the format above

### 1. Install

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Check the paths

`data_loader.py`, `train_model.py`, `inference.py` and `features.py` resolve every path **relative to the project folder**, so they work from any location without edits. By default they expect:

| Path (inside the project folder) | Used for |
|---|---|
| `data_example/`, `test/newspaper/` | Newspaper pages for the dataset |
| `non_newspaper_data_example/`, `test/not newspaper/` | Non-newspaper pages for the dataset |
| `newspaper_dataset.csv` | Extracted features |
| `newspaper_classifier.json` | Trained model |
| `test_results.csv` | Per-sample test predictions |

For the column detector, set `INPUT_DIR` and `OUTPUT_DIR` at the top of `v32.py` to the folder of OCR outputs you want to analyse and where the CSV summary should be written.

### 3. Detect columns

```bash
python v32.py
```

For each page this prints, for example:

```text
page_name: 3 column(s) -> multi column (Ratio: 0.41, Reason: ...)
```

and writes a CSV summary (`image_name, single_or_multiple, no_of_columns`) to `OUTPUT_DIR`.

### 4. (In development) Newspaper classification

```bash
# Build the feature dataset from labelled folders
python data_loader.py

# Train and evaluate the classifier
python train_model.py

# Classify a single page folder or a directory of page folders
python inference.py "path/to/page_folder_or_parent_folder"
```

---

## Configuration Reference

All thresholds are named constants at the top of `v32.py`, so the engine can be tuned without touching the logic:

| Constant | Default | Purpose |
|---|---:|---|
| `MAX_BOX_WIDTH_RATIO` | 0.92 | Ignore column-spanning blocks |
| `MIN_BOX_WIDTH_RATIO` | 0.05 | Ignore tiny artifacts |
| `MIN_X_GAP_RATIO` | 0.010 | Minimum horizontal gap between parallel blocks |
| `MIN_VERTICAL_OVERLAP_RATIO` | 0.20 | Minimum vertical overlap to count as side by side |
| `WIDE_BODY_TEXT_RATIO` | 0.70 | Width that defines wide body text |
| `PURE_TEXT_HEIGHT_THRESHOLD` | 0.25 | Rule A |
| `MIXED_CONTENT_HEIGHT_THRESHOLD` | 0.40 | Rule B |
| `DISTRIBUTED_COUNT_THRESHOLD` / `DISTRIBUTED_SPAN_THRESHOLD` | 3 / 0.20 | Rule C |
| `CONTENT_DOMINANCE_THRESHOLD` | 0.50 | Rule D |
| `MIN_TEXT_ROW_PAIRS` / `MAX_WIDTH_DISPARITY_RATIO` | 2 / 3.0 | Rule E |
| `SUBSTANTIAL_BLOCK_HEIGHT_RATIO` | 0.10 | Rule F |
| `MIN_COLUMN_HEIGHT_RATIO` | 0.05 | Minimum height for a cluster to count as a column |

---

## Design Decisions

- **Geometry rules instead of a trained model** for column detection: no labelled data needed, millisecond-fast, and every decision is explainable.
- **Reuse the OCR model's layout output** rather than re-analysing the image: almost no extra compute, and it improves automatically as layout detection improves.
- **Filter before measuring:** headlines, artifacts and side notes cause many false detections, so they're removed first.
- **Several complementary rules** instead of one threshold, to handle newspapers, magazines and reports without overfitting to one style.
- **Separate "is it multi-column?" from "how many?"**: page-level coverage statistics for the first question, clustering for the second.

---

## Roadmap

**Newspaper classification (in development)**

- [ ] Expand the labelled dataset (more newspapers and more varied non-newspaper documents)
- [ ] Use strict train/test separation, so no page used for training appears in the test set, and add cross-validation
- [ ] Evaluate additional models and compare them against XGBoost
- [ ] Add the image-based fallback (MobileNet) for low-confidence pages
- [ ] Calibrate confidence scores and report final accuracy

**Engineering**

- [x] Make classifier paths relative to the project folder
- [ ] Add command-line arguments for `v32.py` input and output folders
- [ ] Package the column detector as an importable module with tests

---

## Author

**Md. Shahanur Zilane**, Machine Learning & AI Engineer

- GitHub: [ZilanAlvi](https://github.com/ZilanAlvi)
- LinkedIn: [zilane](https://www.linkedin.com/in/zilane)
