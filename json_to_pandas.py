import json
import pandas as pd

with open("detection_results.json", "r") as f:
    data = json.load(f)

rows = []
for frame in data:
    file_name = frame["file_name"]
    for det in frame["detections"]:
        bbox = det["bbox"]  # [x1, y1, x2, y2]
        rows.append({
            "file_name":  file_name,
            "track_id":   det["track_id"],
            "class_id":   det["class_id"],
            "class_name": det["class_name"],
            "x1":         bbox[0],
            "y1":         bbox[1],
            "x2":         bbox[2],
            "y2":         bbox[3],
            "confidence": det["confidence"],
        })

df = pd.DataFrame(rows)

def calculate_iou(box1, box2):
    """
    box = [x1, y1, x2, y2]
    """
    x_left = max(box1[0], box2[0])
    y_top = max(box1[1], box2[1])
    x_right = min(box1[2], box2[2])
    y_bottom = min(box1[3], box2[3])

    if x_right < x_left or y_bottom < y_top:
        return 0.0

    intersection_area = (x_right - x_left) * (y_bottom - y_top)

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union_area = area1 + area2 - intersection_area

    return intersection_area / union_area


df['frame_idx'] = df['file_name'].str.extract('(\d+)').astype(int)
df = df.sort_values(['track_id', 'frame_idx'])

cols_to_interpolate = ['x1', 'y1', 'x2', 'y2']
for col in cols_to_interpolate:
    df[f'{col}_compensated'] = 0.0
df['iou_score'] = 0.0

cols = ['x1', 'y1', 'x2', 'y2']
cols_comp = [f'{c}_compensated' for c in cols]

df = df.set_index('frame_idx', drop=False).sort_index()

d = 10

frame_min = df.index.min()
frame_max = df.index.max()

step = d + 1

for start in range(frame_min, frame_max - step + 1, step):
    end = start + step

    if start not in df.index or end not in df.index:
        continue

    for k in range(1, step):
        f = start + k
        if f not in df.index:
            continue

        alpha = k / step
        df.loc[f, cols_comp] = (
            (1 - alpha) * df.loc[start, cols].values +
            alpha * df.loc[end, cols].values
        )

for i in df.index:
    box_real = [df.at[i, 'x1'], df.at[i, 'y1'], df.at[i, 'x2'], df.at[i, 'y2']]
    box_comp = [df.at[i, 'x1_compensated'], df.at[i, 'y1_compensated'],
                df.at[i, 'x2_compensated'], df.at[i, 'y2_compensated']]

    iou_score = calculate_iou(box_real, box_comp)
    df.at[i, 'iou_score'] = iou_score

print(df.head(20).to_string(index=False))
mean_iou = df.loc[df['iou_score'] != 0, 'iou_score'].mean()
print("Mean IoU:", mean_iou)