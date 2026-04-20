import cv2
import pandas as pd
import numpy as np
import os
from json_to_pandas_mot import (
    load_detections, 
    apply_compensation, 
    METHOD_LINEAR, 
    METHOD_FORWARD, 
    METHOD_KALMAN,
    BBOX_COLS
)

def visualize_results(file_name, output_path):
    # 1. Tải dữ liệu
    df_raw = load_detections("detection_results.json")
    
    # 2. Tính toán cho các phương pháp khác nhau
    # Sử dụng d=10 hoặc d=1 tùy theo nhu cầu. Mặc định d=1 để khớp với frame_idx.
    d_val = 5
    
    print("Đang tính toán bù chuyển động...")
    df_linear = apply_compensation(df_raw, d=d_val, method=METHOD_LINEAR)
    df_forward = apply_compensation(df_raw, d=d_val, method=METHOD_FORWARD)
    df_kalman = apply_compensation(df_raw, d=d_val, method=METHOD_KALMAN)
    
    # 3. Tìm tất cả các track_id có trong frame_name ở bất kỳ method nào
    all_dfs = {
        "GT": df_raw,
        "Linear": df_linear,
        "Forward": df_forward,
        "Kalman": df_kalman
    }
    
    present_tracks = set()
    for name, df in all_dfs.items():
        tracks_in_frame = df[df['file_name'] == file_name]['track_id'].unique()
        present_tracks.update(tracks_in_frame)
    
    print(f"Tìm thấy các Track ID trong {file_name}: {sorted(list(present_tracks))}")

    # 4. Đọc ảnh
    img_path = os.path.join("frames_sampled", file_name)
    if not os.path.exists(img_path):
        print(f"Lỗi: Không tìm thấy file ảnh tại {img_path}")
        return

    img = cv2.imread(img_path)
    if img is None:
        print(f"Lỗi: Không thể đọc ảnh {img_path}")
        return

    # 5. Vẽ các bounding box
    # Định nghĩa màu sắc (BGR)
    colors = {
        "Ground Truth": (0, 255, 0),    # Green
        "Linear Interp": (255, 0, 0),    # Blue
        "Forward Fill": (0, 0, 255),    # Red
        "Kalman Filter": (0, 255, 255)   # Yellow
    }

    y_legend = 30
    # Vẽ Legend một lần
    for label, color in colors.items():
        cv2.putText(img, label, (20, y_legend), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        y_legend += 25

    for tid in sorted(list(present_tracks)):
        tid = int(tid)
        
        # Lấy các bbox
        bboxes = {
            "Ground Truth": df_raw[(df_raw['file_name'] == file_name) & (df_raw['track_id'] == tid)],
            "Linear Interp": df_linear[(df_linear['file_name'] == file_name) & (df_linear['track_id'] == tid)],
            "Forward Fill": df_forward[(df_forward['file_name'] == file_name) & (df_forward['track_id'] == tid)],
            "Kalman Filter": df_kalman[(df_kalman['file_name'] == file_name) & (df_kalman['track_id'] == tid)]
        }

        for label, row in bboxes.items():
            if not row.empty:
                suffix = "_compensated" if label != "Ground Truth" else ""
                try:
                    x1 = float(row.iloc[0][f'x1{suffix}'])
                    y1 = float(row.iloc[0][f'y1{suffix}'])
                    x2 = float(row.iloc[0][f'x2{suffix}'])
                    y2 = float(row.iloc[0][f'y2{suffix}'])
                    
                    if np.isnan(x1): continue

                    p1 = (int(x1), int(y1))
                    p2 = (int(x2), int(y2))
                    color = colors[label]
                    
                    cv2.rectangle(img, p1, p2, color, 2)
                    
                    # Thêm ID vào cạnh box (chỉ vẽ một lần cho mỗi ID tại vị trí GT hoặc Linear)
                    if label == "Linear Interp" or (label == "Ground Truth" and "Linear Interp" not in bboxes):
                        cv2.putText(img, f"ID:{tid}", (p1[0], p1[1]-5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                except:
                    continue

    # 6. Lưu kết quả
    cv2.imwrite(output_path, img)
    print(f"Đã lưu ảnh kết quả tại: {output_path}")

if __name__ == "__main__":
    # Bạn có thể thay đổi frame tại đây
    frame = "frame_000121.jpg" 
    output = "visualize_all_tracks_000121.png"
    visualize_results(frame, output)
