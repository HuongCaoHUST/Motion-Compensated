import json
import pandas as pd
import numpy as np

BBOX_COLS = ['x1', 'y1', 'x2', 'y2']
BBOX_COLS_COMP = [f'{c}_compensated' for c in BBOX_COLS]


# ──────────────────────────────────────────────
# I/O  (Input / Output)
# ──────────────────────────────────────────────

def load_detections(json_path: str) -> pd.DataFrame:
    """Read the JSON file and return a DataFrame with all detections."""
    with open(json_path, "r") as f:
        data = json.load(f)

    rows = []
    for frame in data:
        file_name = frame["file_name"]
        for det in frame["detections"]:
            rows.append({
                "file_name":  file_name,
                "track_id":   det["track_id"],
                "class_id":   det["class_id"],
                "class_name": det["class_name"],
                "x1":         det["bbox"][0],
                "y1":         det["bbox"][1],
                "x2":         det["bbox"][2],
                "y2":         det["bbox"][3],
                "confidence": det["confidence"],
            })

    df = pd.DataFrame(rows)
    df['frame_idx'] = df['file_name'].str.extract(r'(\d+)').astype(int)
    return df


# ──────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────

def calculate_iou(box1: list, box2: list) -> float:
    """Compute Intersection over Union between two bounding boxes [x1, y1, x2, y2]."""
    x_left   = max(box1[0], box2[0])
    y_top    = max(box1[1], box2[1])
    x_right  = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    inter_area = (x_right - x_left) * (y_bottom - y_top)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter_area / (area1 + area2 - inter_area)


# ──────────────────────────────────────────────
# Core: linear interpolation
# ──────────────────────────────────────────────

METHOD_LINEAR  = "linear"
METHOD_FORWARD = "forward"

def linear_interpolate_group(group: pd.DataFrame, step: int) -> pd.DataFrame:
    """
    Linearly interpolate bounding boxes for a single track.

    For each keyframe pair (start, start+step), intermediate frames
    are computed as:
        compensated = (1 - alpha) * bbox_start + alpha * bbox_end
    where alpha = k / step  (k = 1 … step-1).

    Parameters
    ----------
    group : DataFrame for a single track_id, containing frame_idx and BBOX_COLS.
    step  : distance between two keyframes (= d + 1, where d is the number of
            intermediate frames).

    Returns
    -------
    DataFrame with *_compensated columns filled in.
    """
    group = group.sort_values('frame_idx').set_index('frame_idx', drop=False)

    # Initialise compensated columns with the original values
    for col in BBOX_COLS:
        group[f'{col}_compensated'] = group[col].astype(float)

    frame_min, frame_max = group.index.min(), group.index.max()

    for start in range(frame_min, frame_max - step + 1, step):
        end = start + step
        if start not in group.index or end not in group.index:
            continue

        bbox_start = group.loc[start, BBOX_COLS].values
        bbox_end   = group.loc[end,   BBOX_COLS].values

        for k in range(1, step):
            f = start + k
            if f not in group.index:
                continue
            alpha = k / step
            group.loc[f, BBOX_COLS_COMP] = (1 - alpha) * bbox_start + alpha * bbox_end

    return group


def apply_linear_interpolation(df: pd.DataFrame, d: int = 10) -> pd.DataFrame:
    """
    Apply linear interpolation to the full DataFrame, grouped by track_id.

    Parameters
    ----------
    df : Input DataFrame (from load_detections).
    d  : Number of intermediate frames between two keyframes (default = 10).

    Returns
    -------
    Interpolated DataFrame with a reset index.
    """
    step = d + 1
    processed = [
        linear_interpolate_group(group, step)
        for _, group in df.groupby('track_id')
    ]
    return pd.concat(processed).reset_index(drop=True)


# ──────────────────────────────────────────────
# Core: forward-fill (last detected frame)
# ──────────────────────────────────────────────

def forward_fill_group(group: pd.DataFrame, step: int) -> pd.DataFrame:
    """
    Forward-fill bounding boxes for a single track.

    For each keyframe pair (start, start+step), intermediate frames that
    are missing (or present but need compensation) are assigned the bbox
    of the *previous* detected keyframe (start), i.e.:
        compensated = bbox_start   (for frames start+1 … start+step-1)

    This is equivalent to "last observation carried forward" (LOCF).

    Parameters
    ----------
    group : DataFrame for a single track_id, containing frame_idx and BBOX_COLS.
    step  : distance between two keyframes (= d + 1, where d is the number of
            intermediate frames).

    Returns
    -------
    DataFrame with *_compensated columns filled in.
    """
    group = group.sort_values('frame_idx').set_index('frame_idx', drop=False)

    # Initialise compensated columns with the original values
    for col in BBOX_COLS:
        group[f'{col}_compensated'] = group[col].astype(float)

    frame_min, frame_max = group.index.min(), group.index.max()

    for start in range(frame_min, frame_max - step + 1, step):
        end = start + step
        if start not in group.index:
            continue  # no anchor frame to carry forward from

        bbox_start = group.loc[start, BBOX_COLS].values

        for k in range(1, step):
            f = start + k
            if f not in group.index or f >= end:
                continue
            # Use the last detected frame's bbox (forward-fill)
            group.loc[f, BBOX_COLS_COMP] = bbox_start

    return group


def apply_forward_fill(df: pd.DataFrame, d: int = 10) -> pd.DataFrame:
    """
    Apply forward-fill compensation to the full DataFrame, grouped by track_id.

    Missing intermediate frames are assigned the bbox of the previous
    detected keyframe instead of being linearly interpolated.

    Parameters
    ----------
    df : Input DataFrame (from load_detections).
    d  : Number of intermediate frames between two keyframes (default = 10).

    Returns
    -------
    Compensated DataFrame with a reset index.
    """
    step = d + 1
    processed = [
        forward_fill_group(group, step)
        for _, group in df.groupby('track_id')
    ]
    return pd.concat(processed).reset_index(drop=True)


def apply_compensation(
    df: pd.DataFrame,
    d: int = 10,
    method: str = METHOD_LINEAR,
) -> pd.DataFrame:
    """
    Dispatch to the chosen motion-compensation method.

    Parameters
    ----------
    df     : Input DataFrame (from load_detections).
    d      : Number of intermediate frames between keyframes (default = 10).
    method : ``"linear"``  – linear interpolation between adjacent keyframes.
             ``"forward"`` – forward-fill (last detected frame carried forward).

    Returns
    -------
    Compensated DataFrame.
    """
    if method == METHOD_LINEAR:
        return apply_linear_interpolation(df, d=d)
    elif method == METHOD_FORWARD:
        return apply_forward_fill(df, d=d)
    else:
        raise ValueError(f"Unknown method '{method}'. Choose '{METHOD_LINEAR}' or '{METHOD_FORWARD}'.")


# ──────────────────────────────────────────────
# Evaluation / metrics
# ──────────────────────────────────────────────

def compute_iou_column(df: pd.DataFrame) -> pd.DataFrame:
    """Add an iou_score column comparing the original and motion-compensated bboxes."""
    def _row_iou(row):
        box_real = [row['x1'], row['y1'], row['x2'], row['y2']]
        box_comp = [row['x1_compensated'], row['y1_compensated'],
                    row['x2_compensated'], row['y2_compensated']]
        return 1.0 if box_real == box_comp else calculate_iou(box_real, box_comp)

    df = df.copy()
    df['iou_score'] = df.apply(_row_iou, axis=1)
    return df


def print_summary(df: pd.DataFrame) -> None:
    """Print the results table and mean IoU for interpolated frames."""
    print(df[['frame_idx', 'track_id', 'x1', 'x1_compensated', 'iou_score']]
          .head(100).to_string(index=False))

    interpolated = df[df['iou_score'] < 1.0]
    if not interpolated.empty:
        print(f"\nMean IoU (interpolated frames only): {interpolated['iou_score'].mean():.6f}")
    else:
        print("\nNo frames were modified by interpolation (Mean IoU = 1.0)")


# ──────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────

if __name__ == "__main__":
    # Chọn phương pháp bù chuyển động:
    #   METHOD_LINEAR  – nội suy tuyến tính giữa hai keyframe
    #   METHOD_FORWARD – giữ nguyên giá trị frame trước đó được detect
    METHOD = METHOD_FORWARD        # ← thay thành METHOD_FORWARD để dùng forward-fill

    df_raw    = load_detections("detection_results.json")
    df_interp = apply_compensation(df_raw, d=1, method=METHOD)
    df_result = compute_iou_column(df_interp)
    print(f"\n[Method: {METHOD}]")
    print_summary(df_result)