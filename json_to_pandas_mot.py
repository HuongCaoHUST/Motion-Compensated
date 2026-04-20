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
METHOD_KALMAN  = "kalman"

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

    frame_min, frame_max = int(group.index.min()), int(group.index.max())
    # Reindex to include all intermediate frames
    all_indices = np.arange(frame_min, frame_max + 1)
    group = group.reindex(all_indices)
    group['frame_idx'] = group.index
    # Preserve constant metadata for the track
    for col in ['track_id', 'class_id', 'class_name']:
        if col in group.columns:
            group[col] = group[col].ffill().bfill()

    # Initialise compensated columns with the original values
    for col in BBOX_COLS:
        group[f'{col}_compensated'] = group[col].astype(float)

    for start in range(frame_min, frame_max - step + 1, step):
        end = start + step
        if start not in group.index or end not in group.index:
            continue

        # Check if they are NaNs (missing in original detections)
        if pd.isna(group.loc[start, 'x1']) or pd.isna(group.loc[end, 'x1']):
            continue

        bbox_start = group.loc[start, BBOX_COLS].values
        bbox_end   = group.loc[end,   BBOX_COLS].values

        for k in range(1, step):
            f = start + k
            if f > frame_max:
                break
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

    frame_min, frame_max = int(group.index.min()), int(group.index.max())
    # Reindex to include all intermediate frames
    all_indices = np.arange(frame_min, frame_max + 1)
    group = group.reindex(all_indices)
    group['frame_idx'] = group.index
    for col in ['track_id', 'class_id', 'class_name']:
        if col in group.columns:
            group[col] = group[col].ffill().bfill()

    # Initialise compensated columns with the original values
    for col in BBOX_COLS:
        group[f'{col}_compensated'] = group[col].astype(float)

    for start in range(frame_min, frame_max - step + 1, step):
        end = start + step
        if start not in group.index or pd.isna(group.loc[start, 'x1']):
            continue  # no anchor frame to carry forward from

        bbox_start = group.loc[start, BBOX_COLS].values

        for k in range(1, step):
            f = start + k
            if f >= end or f > frame_max:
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


# ──────────────────────────────────────────────
# Core: Kalman Filter (Constant Velocity model)
# ──────────────────────────────────────────────

class _BBoxKalman:
    """
    Lightweight Kalman filter for a single scalar coordinate using a
    Constant Velocity (CV) model.

    State vector:  x = [position, velocity]ᵀ  (2 × 1)
    Observation:   z = [position]              (1 × 1)

    Matrices
    --------
    F (transition) = [[1, dt],   dt = number of frames between steps
                      [0,  1]]
    H (observation)= [[1, 0]]
    Q (process noise)  – tuned via q_pos, q_vel
    R (measurement noise) – scalar r
    """

    def __init__(self, init_pos: float, q_pos: float = 1e-2,
                 q_vel: float = 1e-3, r: float = 1e-1):
        # State: [position, velocity]
        self.x = np.array([[init_pos], [0.0]])          # (2,1)
        self.P = np.eye(2) * 1.0                        # covariance
        self.H = np.array([[1.0, 0.0]])                 # (1,2)
        self.R = np.array([[r]])                        # (1,1)
        self.Q_diag = np.array([q_pos, q_vel])          # used in predict

    def predict(self, dt: float = 1.0) -> float:
        """Propagate state by dt frames; return predicted position."""
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = np.diag(self.Q_diag * (dt ** 2))
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0, 0])

    def update(self, measurement: float) -> float:
        """Correct state with a new observation; return filtered position."""
        z = np.array([[measurement]])
        S = self.H @ self.P @ self.H.T + self.R          # innovation cov
        K = self.P @ self.H.T @ np.linalg.inv(S)         # Kalman gain
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(2) - K @ self.H) @ self.P
        return float(self.x[0, 0])


def kalman_filter_group(
    group: pd.DataFrame,
    q_pos: float = 1e-2,
    q_vel: float = 1e-3,
    r: float = 1e-1,
) -> pd.DataFrame:
    """
    Apply a Kalman filter (Constant Velocity) to a single track.

    Algorithm
    ---------
    Walk through all frames in chronological order:
    - If the frame is a **detected keyframe** → predict then update (correct).
    - If the frame is an **intermediate frame** → predict only (no measurement).

    The *compensated* bbox at each frame is the Kalman-filtered position,
    which smooths jitter on keyframes and extrapolates on intermediate frames.

    Parameters
    ----------
    group  : DataFrame for a single track_id (all frames, sorted by frame_idx).
    q_pos  : Process noise for position component (default 1e-2).
    q_vel  : Process noise for velocity component (default 1e-3).
    r      : Measurement noise variance (default 0.1).
             Increase r → trust model more; decrease r → trust detector more.

    Returns
    -------
    DataFrame with *_compensated columns filled in.
    """
    group = group.sort_values('frame_idx').reset_index(drop=True)

    frame_min = int(group['frame_idx'].min())
    frame_max = int(group['frame_idx'].max())
    
    # Identify which frame indices are keyframes (i.e., present in the data)
    detected_set = set(group['frame_idx'].astype(int).tolist())
    
    # Pre-build a full dataframe for the range to store results
    all_frames = pd.DataFrame({'frame_idx': np.arange(frame_min, frame_max + 1)})
    all_frames = all_frames.merge(group, on='frame_idx', how='left')
    for col in ['track_id', 'class_id', 'class_name']:
        all_frames[col] = all_frames[col].ffill().bfill()
    group = all_frames

    # Initialise compensated columns
    for col in BBOX_COLS:
        group[f'{col}_compensated'] = group[col].astype(float)

    if len(group) < 1:
        return group

    # Build one KF per coordinate, initialised at the first detection
    first_detected_row = group[group['frame_idx'].isin(detected_set)].iloc[0]
    kfs = {
        col: _BBoxKalman(float(first_detected_row[col]), q_pos=q_pos, q_vel=q_vel, r=r)
        for col in BBOX_COLS
    }

    prev_frame = int(first_detected_row['frame_idx'])
    # Update KF with the first observation
    for col in BBOX_COLS:
        filtered = kfs[col].update(float(first_detected_row[col]))
        group.loc[group['frame_idx'] == prev_frame, f'{col}_compensated'] = filtered

    for f in range(frame_min + 1, frame_max + 1):
        dt = f - prev_frame

        if f in detected_set:
            # Keyframe: predict then update
            row_idx = group.index[group['frame_idx'] == f][0]
            for col in BBOX_COLS:
                kfs[col].predict(dt=dt)
                filtered = kfs[col].update(float(group.at[row_idx, col]))
                group.at[row_idx, f'{col}_compensated'] = filtered
            prev_frame = f
        else:
            # Intermediate frame: predict only, use predicted as compensated
            row_idx = group.index[group['frame_idx'] == f][0]
            for col in BBOX_COLS:
                predicted = kfs[col].predict(dt=1)
                group.at[row_idx, f'{col}_compensated'] = predicted
            prev_frame = f

    return group


def apply_kalman_filter(
    df: pd.DataFrame,
    q_pos: float = 1e-2,
    q_vel: float = 1e-3,
    r: float = 1e-1,
) -> pd.DataFrame:
    """
    Apply Kalman filter compensation to the full DataFrame, grouped by track_id.

    Each track is filtered independently with a Constant Velocity Kalman filter.
    The *_compensated columns on keyframes are the filtered (smoothed) values;
    intermediate frames receive the predicted (extrapolated) values.

    Parameters
    ----------
    df    : Input DataFrame (from load_detections).
    q_pos : Process noise – position (default 1e-2).
    q_vel : Process noise – velocity (default 1e-3).
    r     : Measurement noise (default 0.1).

    Returns
    -------
    Compensated DataFrame with a reset index.
    """
    processed = [
        kalman_filter_group(group.copy(), q_pos=q_pos, q_vel=q_vel, r=r)
        for _, group in df.groupby('track_id')
    ]
    return pd.concat(processed).reset_index(drop=True)


def apply_compensation(
    df: pd.DataFrame,
    d: int = 10,
    method: str = METHOD_LINEAR,
    **kwargs,
) -> pd.DataFrame:
    """
    Dispatch to the chosen motion-compensation method.

    Parameters
    ----------
    df     : Input DataFrame (from load_detections).
    d      : Number of intermediate frames between keyframes (default = 10).
             (Ignored for Kalman – it reads all detected frames directly.)
    method : ``"linear"``  – linear interpolation between adjacent keyframes.
             ``"forward"`` – forward-fill (last detected frame carried forward).
             ``"kalman"``  – Kalman filter with Constant Velocity model.
    **kwargs : Extra keyword arguments forwarded to the Kalman filter
               (``q_pos``, ``q_vel``, ``r``).

    Returns
    -------
    Compensated DataFrame.
    """
    if method == METHOD_LINEAR:
        return apply_linear_interpolation(df, d=d)
    elif method == METHOD_FORWARD:
        return apply_forward_fill(df, d=d)
    elif method == METHOD_KALMAN:
        return apply_kalman_filter(df, **kwargs)
    else:
        raise ValueError(
            f"Unknown method '{method}'. "
            f"Choose '{METHOD_LINEAR}', '{METHOD_FORWARD}', or '{METHOD_KALMAN}'."
        )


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
    #   METHOD_KALMAN  – Kalman Filter (Constant Velocity model)
    METHOD = METHOD_KALMAN         # ← đổi method tại đây

    df_raw    = load_detections("detection_results.json")
    df_interp = apply_compensation(df_raw, d=1, method=METHOD)
    df_result = compute_iou_column(df_interp)
    print(f"\n[Method: {METHOD}]")
    print_summary(df_result)