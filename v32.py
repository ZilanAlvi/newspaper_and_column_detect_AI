import os
import json
from typing import List, Dict, Any, Tuple, Optional
from statistics import median
import csv  # <-- NEW

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INPUT_DIR = r"C:\Users\Dell\Desktop\doc_Column\_test\input 3"
#INPUT_DIR = r"C:\Users\Dell\Desktop\doc_Column\cc_img\MultipleColumn\ocr_results\multi_col"
#INPUT_DIR = r"C:\Users\Dell\Desktop\doc_Column\cc_img\newspaper"
OUTPUT_DIR = r"C:\Users\Dell\Desktop\doc_Column\_test"

ANALYSIS_CATEGORIES = {
    "Text",
    "List-item",
    "Caption",
    "Section-header",
    "Table",
    "Picture",
    "Page-header",
    "Page-footer",
    "Title"
}

TEXT_CATEGORIES = {
    "Text",
    "List-item",
    "Section-header",
    "Page-header",
    "Page-footer",
    "Title"
}

STRICT_TEXT_CATEGORIES = {
    "Text",
    "List-item",
    "Section-header",
    "Title"
}

# ---------------------------------------------------------------------------
# TUNING PARAMETERS
# ---------------------------------------------------------------------------

# 1. Wide Box Filter
MAX_BOX_WIDTH_RATIO = 0.92

# 2. Gap Sensitivity
MIN_X_GAP_RATIO = 0.010

# 3. Tiny Artifact Filter
MIN_BOX_WIDTH_RATIO = 0.05

# 4. Parallelism Logic
MIN_VERTICAL_OVERLAP_RATIO = 0.20

# 5. BODY TEXT DEFINITION
WIDE_BODY_TEXT_RATIO = 0.70

# 6. DECISION THRESHOLDS

# Rule A: High Density
PURE_TEXT_HEIGHT_THRESHOLD = 0.25

# Rule B: Mixed Content
MIXED_CONTENT_HEIGHT_THRESHOLD = 0.40

# Rule C: Distributed Structure
DISTRIBUTED_COUNT_THRESHOLD = 3
DISTRIBUTED_SPAN_THRESHOLD = 0.20
MIN_DISTRIBUTED_HEIGHT_RATIO = 0.05

# Rule D: Content Dominance
CONTENT_DOMINANCE_THRESHOLD = 0.50

# Rule E: Clean Text Rows
MIN_TEXT_ROW_PAIRS = 2
MAX_ROW_GAP_RATIO = 0.05
# If width disparity is huge (e.g. 4:1), it's likely a side-note/signature, not columns.
MAX_WIDTH_DISPARITY_RATIO = 3.0
# Minimum vertical coverage of explicit text-row pairs to count as multi-column
MIN_TEXT_ROWS_HEIGHT_RATIO = 0.05  # 5% of page height

# Rule F: Substantial Single Block
SUBSTANTIAL_BLOCK_HEIGHT_RATIO = 0.10

# For column counting: minimum vertical coverage of a cluster to be considered a column
MIN_COLUMN_HEIGHT_RATIO = 0.05  # 5% of page height

# ---------------------------------------------------------------------------
# CSV output management
# ---------------------------------------------------------------------------

CSV_INITIALIZED = False          # kept for compatibility, not used
CSV_FILENAME = "columns_summary(input 3).csv"
CSV_ROWS: List[Tuple[str, str, int]] = []  # (image_name, single_or_multiple, no_of_columns)

# ---------------------------------------------------------------------------
# Data Structures & Utils
# ---------------------------------------------------------------------------

class Box:
    def __init__(self, x0, y0, x1, y1, category, text=""):
        self.x0 = float(x0)
        self.y0 = float(y0)
        self.x1 = float(x1)
        self.y1 = float(y1)
        self.category = category
        self.text = text
        self.w = self.x1 - self.x0
        self.h = self.y1 - self.y0
        self.area = self.w * self.h

def extract_boxes(ocr_items: Any) -> List[Box]:
    boxes = []
    if not isinstance(ocr_items, list):
        return boxes

    allowed_cats = {
        "text", "section-header", "title", "list-item",
        "page-header", "caption", "picture", "table", "page-footer"
    }

    for item in ocr_items:
        if not isinstance(item, dict):
            continue
        cat_raw = item.get("category", "")
        if not cat_raw:
            continue

        if cat_raw.lower() not in allowed_cats:
            continue

        bbox = item.get("bbox")
        text = item.get("text", "")
        if not isinstance(bbox, list) or len(bbox) != 4:
            continue
        boxes.append(Box(bbox[0], bbox[1], bbox[2], bbox[3], cat_raw, text))
    return boxes

def get_fallback_geometry(boxes: List[Box]):
    if not boxes:
        return 0, 0, 0, 0
    min_x = min(b.x0 for b in boxes)
    max_x = max(b.x1 for b in boxes)
    min_y = min(b.y0 for b in boxes)
    max_y = max(b.y1 for b in boxes)
    return min_x, max_x, min_y, max_y

# ---------------------------------------------------------------------------
# Core Logic Helpers
# ---------------------------------------------------------------------------

def check_top_image_dominance(boxes: List[Box], page_height: float) -> bool:
    for b in boxes:
        if b.category == "Picture":
            if b.y0 < (page_height * 0.25):
                if b.h > (page_height * 0.25):
                    return True
    return False

def calculate_overlap_y(a: Box, b: Box) -> Tuple[float, float, float]:
    start = max(a.y0, b.y0)
    end = min(a.y1, b.y1)
    if end > start:
        return (end - start), start, end
    return 0.0, 0.0, 0.0

def merge_intervals(intervals: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    if not intervals:
        return []
    intervals.sort(key=lambda x: x[0])
    merged = [intervals[0]]
    for current in intervals[1:]:
        last = merged[-1]
        if current[0] <= last[1] + 10:
            new_end = max(last[1], current[1])
            merged[-1] = (last[0], new_end)
        else:
            merged.append(current)
    return merged

def check_overlap_with_body(
    parallel_intervals: List[Tuple[float, float]],
    boxes: List[Box],
    page_width: float
) -> bool:
    body_intervals = []
    for b in boxes:
        if b.category in TEXT_CATEGORIES:
            if (b.w / page_width) >= WIDE_BODY_TEXT_RATIO:
                body_intervals.append((b.y0, b.y1))

    if not body_intervals:
        return True

    has_overlap = False
    for p_start, p_end in parallel_intervals:
        for b_start, b_end in body_intervals:
            inter_start = max(p_start, b_start)
            inter_end = min(p_end, b_end)
            if inter_end > inter_start:
                has_overlap = True
                break
        if has_overlap:
            break

    return has_overlap

def count_consecutive_rows(intervals: List[Tuple[float, float]], page_height: float) -> int:
    if not intervals:
        return 0
    merged = merge_intervals(intervals)
    merged.sort(key=lambda x: x[0])
    max_consecutive = 0
    current_consecutive = 0
    last_end = -99999.0
    gap_threshold = page_height * MAX_ROW_GAP_RATIO

    for start, end in merged:
        gap = start - last_end
        if gap < gap_threshold:
            current_consecutive += 1
        else:
            current_consecutive = 1
        if current_consecutive > max_consecutive:
            max_consecutive = current_consecutive
        last_end = max(last_end, end)
    return max_consecutive

# ---------------------------------------------------------------------------
# Column Count Estimation
# ---------------------------------------------------------------------------

def estimate_num_columns(
    parallel_boxes_indices: set,
    candidates: List[Box],
    page_width: float,
    page_height: float
) -> int:

    text_boxes = [
        candidates[i]
        for i in parallel_boxes_indices
        if candidates[i].category in TEXT_CATEGORIES
    ]

    if len(text_boxes) < 2:
        return 2

    widths = [b.w for b in text_boxes]
    if not widths:
        return 2
    global_median_w = median(widths)

   
    spanner_threshold = min(global_median_w * 1.7, page_width * 0.7)
    filtered_boxes = [b for b in text_boxes if b.w <= spanner_threshold]

    if len(filtered_boxes) >= 2:
        used_boxes = filtered_boxes
    else:
        used_boxes = text_boxes  # fallback

    # Recompute widths/median with filtered set
    widths = [b.w for b in used_boxes]
    global_median_w = median(widths) if widths else global_median_w

    # Collect centers and boxes
    centers_and_boxes = [(((b.x0 + b.x1) / 2.0), b) for b in used_boxes]
    centers_and_boxes.sort(key=lambda x: x[0])

    # Threshold for grouping centers into the same column
    merge_thresh = max(global_median_w * 0.5, page_width * 0.03)

    # 1D clustering of centers
    clusters = []  # each: {"center": float, "boxes": [Box]}
    for c, b in centers_and_boxes:
        if not clusters:
            clusters.append({"center": c, "boxes": [b]})
        else:
            # find nearest cluster
            deltas = [abs(c - cl["center"]) for cl in clusters]
            idx = min(range(len(deltas)), key=lambda k: deltas[k])
            if deltas[idx] <= merge_thresh:
                cl = clusters[idx]
                cl["boxes"].append(b)
                # update center (running mean)
                n = len(cl["boxes"])
                cl["center"] = cl["center"] + (c - cl["center"]) / n
            else:
                clusters.append({"center": c, "boxes": [b]})

    if not clusters:
        return 2

    effective_clusters = []
    for cl in clusters:
        intervals = [(b.y0, b.y1) for b in cl["boxes"]]
        merged = merge_intervals(intervals)
        height = sum(end - start for start, end in merged)
        height_ratio = height / page_height if page_height > 0 else 0.0
        # Only treat clusters that cover at least 5% of page height as real columns
        if height_ratio >= MIN_COLUMN_HEIGHT_RATIO:
            effective_clusters.append(cl)

    if effective_clusters:
        num_cols = len(effective_clusters)
    else:
        # Fallback: use raw cluster count
        num_cols = len(clusters)

    if num_cols < 2:
        num_cols = 2

    # Optional upper bound; most documents won't have more than 5 columns
    num_cols = min(num_cols, 5)

    return num_cols

# ---------------------------------------------------------------------------
# Main Detection
# ---------------------------------------------------------------------------

def detect_columns_pairwise(
    boxes: List[Box],
    metadata: Optional[Dict[str, Any]] = None
) -> Dict[str, Any]:
    if not boxes:
        return {"num_columns": 1, "is_multi_column": False}

    # 1. Establish Page Geometry
    fb_min_x, fb_max_x, fb_min_y, fb_max_y = get_fallback_geometry(boxes)

    page_width = fb_max_x - fb_min_x
    page_height = fb_max_y - fb_min_y
    min_y_ref = fb_min_y

    if metadata and "input_width" in metadata and "input_height" in metadata:
        meta_w = float(metadata["input_width"])
        meta_h = float(metadata["input_height"])

        # Scaling Check
        if (fb_max_x > meta_w * 1.1) or (fb_max_y > meta_h * 1.1):
            page_height = fb_max_y
            page_width = fb_max_x
            min_y_ref = 0.0  # Normalized
        else:
            page_width = meta_w
            page_height = meta_h
            min_y_ref = 0.0

    if page_width <= 0:
        return {"num_columns": 1, "is_multi_column": False}

    total_valid_area = sum(b.area for b in boxes if b.category in ANALYSIS_CATEGORIES)

    # 2. Identify "Wide Body" context
    wide_body_boxes = [
        b for b in boxes
        if b.category in TEXT_CATEGORIES
        and (b.w / page_width) >= WIDE_BODY_TEXT_RATIO
    ]
    has_wide_body = len(wide_body_boxes) > 0
    area_wide = sum(b.area for b in wide_body_boxes) if has_wide_body else 0.0
    wide_body_dominance_ratio = area_wide / total_valid_area if total_valid_area > 0 else 0.0
    has_dominant_wide_body = wide_body_dominance_ratio >= 0.5

    # Candidate boxes for parallelism
    candidates = []
    for b in boxes:
        if b.category not in ANALYSIS_CATEGORIES:
            continue
        if (b.w / page_width) > MAX_BOX_WIDTH_RATIO:
            continue
        if (b.w / page_width) < MIN_BOX_WIDTH_RATIO:
            continue
        candidates.append(b)

    pure_text_intervals: List[Tuple[float, float]] = []
    mixed_intervals: List[Tuple[float, float]] = []
    text_only_intervals: List[Tuple[float, float]] = []
    parallel_boxes_indices = set()
    text_pair_intervals: List[Tuple[float, float]] = []

    candidates.sort(key=lambda b: b.y0)
    n = len(candidates)

    # 3. Pairwise Scan
    for i in range(n):
        box_a = candidates[i]
        for j in range(i + 1, n):
            box_b = candidates[j]
            # If next box starts below the end of a, no more overlap possible
            if box_b.y0 > box_a.y1:
                break

            overlap, o_start, o_end = calculate_overlap_y(box_a, box_b)
            if overlap <= 0:
                continue

            min_h = min(box_a.h, box_b.h)
            if min_h <= 0:
                continue

            if (overlap / min_h) < MIN_VERTICAL_OVERLAP_RATIO:
                continue

            # Determine left/right
            if box_a.x0 < box_b.x0:
                left, right = box_a, box_b
            else:
                left, right = box_b, box_a

            gap = right.x0 - left.x1
            if gap > (page_width * MIN_X_GAP_RATIO):
                parallel_boxes_indices.add(i)
                parallel_boxes_indices.add(j)

                is_pure = (box_a.category in TEXT_CATEGORIES and
                           box_b.category in TEXT_CATEGORIES)
                if is_pure:
                    pure_text_intervals.append((o_start, o_end))

                    # Rule E Refinement: Check Width Disparity
                    w_ratio = max(box_a.w, box_b.w) / min(box_a.w, box_b.w)
                    if w_ratio < MAX_WIDTH_DISPARITY_RATIO:
                        text_pair_intervals.append((o_start, o_end))

                else:
                    mixed_intervals.append((o_start, o_end))

                if (box_a.category in STRICT_TEXT_CATEGORIES and
                    box_b.category in STRICT_TEXT_CATEGORIES):
                    text_only_intervals.append((o_start, o_end))

    # 4. Statistics
    all_intervals = pure_text_intervals + mixed_intervals
    merged_all = merge_intervals(all_intervals)
    merged_pure = merge_intervals(pure_text_intervals)
    merged_strict_text = merge_intervals(text_only_intervals)

    total_height = sum(end - start for start, end in merged_all)
    pure_height = sum(end - start for start, end in merged_pure)

    total_ratio = total_height / page_height if page_height > 0 else 0.0
    pure_ratio = pure_height / page_height if page_height > 0 else 0.0

    distinct_count = len(merged_all)
    span_ratio = 0.0

    # span_ratio: vertical span of all parallel intervals relative to page height
    if merged_all and page_height > 0:
        span_top = min(start for start, _ in merged_all)
        span_bottom = max(end for _, end in merged_all)
        span_ratio = (span_bottom - span_top) / page_height

    max_text_block_ratio = 0.0
    if merged_strict_text and page_height > 0:
        max_text_block_ratio = max(
            (end - start) for start, end in merged_strict_text
        ) / page_height

    parallel_content_area = sum(candidates[i].area for i in parallel_boxes_indices)
    content_dominance_ratio = 0.0
    if total_valid_area > 0:
        content_dominance_ratio = parallel_content_area / total_valid_area

    consecutive_text_rows = count_consecutive_rows(text_pair_intervals, page_height)

    # Stats specifically for explicit text-row pairs (Rule E)
    merged_text_pairs = merge_intervals(text_pair_intervals)
    text_rows_height = sum(end - start for start, end in merged_text_pairs)
    text_rows_ratio = text_rows_height / page_height if page_height > 0 else 0.0

    # At least one text-row pair must be in the central band of the page (not only header/footer)
    has_central_text_rows = False
    if text_pair_intervals and page_height > 0:
        for start, end in text_pair_intervals:
            center = (start + end) / 2.0
            center_norm = (center - min_y_ref) / page_height
            # Central band: between 20% and 80% of the page height
            if 0.20 <= center_norm <= 0.80:
                has_central_text_rows = True
                break

    # 5. Decision Logic (is_multi)
    is_multi = False    # Provisional decision
    debug_reason = "Single"

    # Rule C basic structure check
    rule_c_matches_structure = (
        distinct_count >= DISTRIBUTED_COUNT_THRESHOLD and
        span_ratio > DISTRIBUTED_SPAN_THRESHOLD and
        total_ratio > MIN_DISTRIBUTED_HEIGHT_RATIO
    )

    rule_c_valid = False
    if rule_c_matches_structure:
        if check_overlap_with_body(merged_all, boxes, page_width):
            rule_c_valid = True

    if pure_ratio > PURE_TEXT_HEIGHT_THRESHOLD:
        is_multi = True
        debug_reason = "Pure Text Density"
    elif total_ratio > MIXED_CONTENT_HEIGHT_THRESHOLD:
        is_multi = True
        debug_reason = "High Mixed Density"
    elif rule_c_valid:
        is_multi = True
        debug_reason = "Distributed Structure (With Body Overlap)"
    elif content_dominance_ratio > CONTENT_DOMINANCE_THRESHOLD:
        is_multi = True
        debug_reason = "Content Dominance (>50% Total Area)"
    # Rule E (revised):
    #   - at least 2 consecutive explicit text-row pairs
    #   - together cover at least MIN_TEXT_ROWS_HEIGHT_RATIO of page height
    #   - at least one row pair is in the central band (not only header/footer)
    #   - there is no dominant wide single-column body
    elif (consecutive_text_rows >= MIN_TEXT_ROW_PAIRS and
          text_rows_ratio >= MIN_TEXT_ROWS_HEIGHT_RATIO and
          has_central_text_rows and
          not has_dominant_wide_body):
        is_multi = True
        debug_reason = f"Explicit Text Rows (Cluster Size: {consecutive_text_rows})"
    elif max_text_block_ratio > SUBSTANTIAL_BLOCK_HEIGHT_RATIO:
        is_multi = True
        debug_reason = f"Substantial Parallel Block ({round(max_text_block_ratio, 2)})"

    # 6. Global Safety Checks
    if is_multi:
        has_top_image = check_top_image_dominance(boxes, page_height)

        # A: Signature Check (Bottom Zone)
        bottom_zone_threshold = min_y_ref + (page_height * 0.65)

        all_at_bottom = True
        if not merged_all:
            all_at_bottom = False
        for (start, end) in merged_all:
            if start < bottom_zone_threshold:
                all_at_bottom = False
                break

        if total_ratio > 0.50:
            all_at_bottom = False

        has_narrative_content = False
        for i in parallel_boxes_indices:
            if len(candidates[i].text) > 50:
                has_narrative_content = True
                break
        if has_narrative_content:
            all_at_bottom = False

        # B: Dominant Body Check (do not demote if parallel block is substantial)
        matches_dominant_body_structure = False
        if has_wide_body:
            body_min_y = min(b.y0 for b in wide_body_boxes)
            body_max_y = max(b.y1 for b in wide_body_boxes)

            parallel_intersects_body = False
            for start, end in merged_all:
                buffer = page_height * 0.02
                inter_y0 = max(start, body_min_y + buffer)
                inter_y1 = min(end, body_max_y - buffer)
                if inter_y1 > inter_y0:
                    parallel_intersects_body = True
                    break

            is_substantial_block = (max_text_block_ratio > SUBSTANTIAL_BLOCK_HEIGHT_RATIO)

            if (area_wide > parallel_content_area) and \
               not parallel_intersects_body and \
               (not is_substantial_block):
                matches_dominant_body_structure = True

        # C: Peripheral Only Check (relaxed)
        matches_peripheral_only = False
        if merged_all:
            top_threshold = min_y_ref + (page_height * 0.25)
            bottom_threshold = min_y_ref + (page_height * 0.65)

            all_peripheral = True
            for (start, end) in merged_all:
                in_top = end < top_threshold
                in_bottom = start > bottom_threshold
                if not (in_top or in_bottom):
                    all_peripheral = False
                    break

            if all_peripheral and (max_text_block_ratio < SUBSTANTIAL_BLOCK_HEIGHT_RATIO):
                # Only demote if dominant wide body region is bigger than parallel
                if has_wide_body and (area_wide > parallel_content_area):
                    matches_peripheral_only = True

        # Apply Rejections
        if (all_at_bottom and not has_top_image):
            is_multi = False
            debug_reason = "Rejected (Signature/Artifact at Bottom)"
        elif matches_dominant_body_structure:
            is_multi = False
            debug_reason = "Single (Dominant Wide Body with Peripheral Parallelism)"
        elif matches_peripheral_only:
            is_multi = False
            debug_reason = "Single (Peripheral Headers/Footers Only)"

    # 7. Final column count
    if not is_multi:
        num_cols = 1
    else:
        num_cols = estimate_num_columns(
            parallel_boxes_indices,
            candidates,
            page_width,
            page_height
        )
        if num_cols < 2:
            num_cols = 2

    return {
        "num_columns": num_cols,
        "is_multi_column": is_multi,
        "total_ratio": round(total_ratio, 2),
        "reason": debug_reason
    }

# ---------------------------------------------------------------------------
# File Loader & Main
# ---------------------------------------------------------------------------

def process_file(ocr_data: List[Any], metadata: Optional[Dict[str, Any]], file_name: str):
    try:
        boxes = extract_boxes(ocr_data)
        result = detect_columns_pairwise(boxes, metadata)

        label = "multi column" if result['is_multi_column'] else "single column"
        print(
            f"{file_name}: {result['num_columns']} column(s) -> {label} "
            f"(Ratio: {result['total_ratio']}, Reason: {result['reason']})"
        )

        # Ensure output dir exists (for CSV)
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        # Per-file JSON disabled;
        if False:
            with open(os.path.join(OUTPUT_DIR, file_name + ".json"), "w", encoding="utf-8") as f:
                json.dump({
                    "file_name": file_name,
                    "num_columns": result["num_columns"],
                    "is_multi_column": result["is_multi_column"]
                }, f, indent=2, ensure_ascii=False)

        # Store row for single global CSV
        single_multiple = "multi" if result["is_multi_column"] else "single"
        CSV_ROWS.append((file_name, single_multiple, result["num_columns"]))

    except Exception as e:
        print(f"Error processing {file_name}: {e}")

def load_and_process_folder(folder_path: str):
    # Map base name (filename without extension) to OCR data and metadata
    ocr_map: Dict[str, List[Any]] = {}
    meta_map: Dict[str, Dict[str, Any]] = {}
    meta_jsonl_bases = set()  # track bases with .jsonl metadata

    for f in os.listdir(folder_path):
        if not (f.endswith(".json") or f.endswith(".jsonl")):
            continue
        full_path = os.path.join(folder_path, f)
        try:
            with open(full_path, 'r', encoding='utf-8') as file_obj:
                if f.endswith(".jsonl"):
                    line = file_obj.readline()
                    if not line:
                        continue
                    content = json.loads(line)
                else:
                    content = json.load(file_obj)
        except Exception:
            continue

        base = os.path.splitext(f)[0]

        if f.endswith(".json"):
            # OCR or metadata from .json
            if isinstance(content, list):
                ocr_map[base] = content
            elif isinstance(content, dict) and "input_height" in content:
                meta_map[base] = content  # metadata from .json
        else:  # .jsonl
            if isinstance(content, dict) and "input_height" in content:
                meta_map[base] = content
                meta_jsonl_bases.add(base)

    if not ocr_map:
        return

    # If there is exactly one metadata in folder, we may use it as fallback
    single_meta = next(iter(meta_map.values())) if len(meta_map) == 1 else None

    for base, ocr_data in ocr_map.items():
        metadata = meta_map.get(base)
        if not metadata and single_meta is not None:
            metadata = single_meta

        # Warning if there is no .jsonl metadata file for this base
        if base not in meta_jsonl_bases:
            print(f"Warning: No metadata (.jsonl) found for {base} in {folder_path}")

        process_file(ocr_data, metadata, base)

def main():
    if not os.path.isdir(INPUT_DIR):
        print(f"Directory not found: {INPUT_DIR}")
        return

    # Process JSON/JSONL files directly in INPUT_DIR
    load_and_process_folder(INPUT_DIR)

    # Also process any subfolders (each treated like its own group)
    for item in os.listdir(INPUT_DIR):
        full_path = os.path.join(INPUT_DIR, item)
        if os.path.isdir(full_path):
            load_and_process_folder(full_path)

    # After processing all files, write ONE CSV summary
    if CSV_ROWS:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        csv_path = os.path.join(OUTPUT_DIR, CSV_FILENAME)
        with open(csv_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(["image_name", "single_or_multiple", "no_of_columns"])
            for row in CSV_ROWS:
                writer.writerow(row)

if __name__ == "__main__":
    main()