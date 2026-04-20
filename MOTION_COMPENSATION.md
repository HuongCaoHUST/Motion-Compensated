# Tài liệu: Bù Chuyển Động Bounding Box (Motion Compensation)

> **File triển khai:** `json_to_pandas_mot.py`  
> **Cập nhật lần cuối:** 2026-04-20

---

## 1. Tổng quan

Trong bài toán theo dõi đối tượng (Object Tracking / MOT), detector thường chạy định kỳ (ví dụ: cứ mỗi `d + 1` frame mới detect một lần). Các frame **trung gian** (không được detect) cần được ước tính vị trí bounding box thông qua thuật toán **bù chuyển động**.

Module này hỗ trợ hai phương pháp:

| Phương pháp | Hàm API | Hằng số |
|---|---|---|
| Nội suy tuyến tính | `apply_linear_interpolation` | `METHOD_LINEAR = "linear"` |
| Forward-fill (LOCF) | `apply_forward_fill` | `METHOD_FORWARD = "forward"` |

Cả hai đều được gọi qua hàm thống nhất:
```python
apply_compensation(df, d=10, method=METHOD_LINEAR)
```

---

## 2. Định nghĩa cơ bản

### Keyframe và Intermediate Frame

```
Timeline:  F0   F1   F2   F3  …  F(d)  F(d+1)
           [K]  [ ]  [ ]  [ ]  …  [ ]   [K]
            ↑ Keyframe             ↑      ↑ Keyframe tiếp theo
              (detected)         intermediate frames
```

- **Keyframe (K):** Frame được detector xử lý trực tiếp. Có bbox gốc chính xác.
- **Intermediate frame:** Frame nằm giữa hai keyframe liên tiếp; bbox được **ước tính** bằng thuật toán bù.
- **`d`:** Số frame trung gian giữa hai keyframe (tham số đầu vào).
- **`step = d + 1`:** Khoảng cách chỉ số giữa hai keyframe liên tiếp.

### Ký hiệu

| Ký hiệu | Ý nghĩa |
|---|---|
| $B_s = (x1_s, y1_s, x2_s, y2_s)$ | Bbox tại keyframe **start** |
| $B_e = (x1_e, y1_e, x2_e, y2_e)$ | Bbox tại keyframe **end** |
| $f$ | Chỉ số frame cần bù ($s < f < e$) |
| $k = f - s$ | Khoảng cách từ frame $f$ đến keyframe start |
| $\alpha = k / \text{step}$ | Hệ số nội suy $\in (0, 1)$ |
| $\hat{B}_f$ | Bbox được bù (compensated) tại frame $f$ |

---

## 3. Phương pháp 1: Nội suy Tuyến tính (Linear Interpolation)

### 3.1. Ý tưởng

Giả sử đối tượng **di chuyển đều** (vận tốc không đổi) giữa hai keyframe liền kề. Bbox tại frame trung gian $f$ được tính bằng cách **nội suy tuyến tính** (weighted average) giữa $B_s$ và $B_e$.

### 3.2. Công thức tính

$$\hat{B}_f = (1 - \alpha) \cdot B_s + \alpha \cdot B_e$$

Trong đó:
$$\alpha = \frac{k}{\text{step}} = \frac{f - s}{e - s}, \quad \alpha \in (0, 1)$$

Áp dụng từng tọa độ:

$$\hat{x1}_f = (1-\alpha)\,x1_s + \alpha\,x1_e$$
$$\hat{y1}_f = (1-\alpha)\,y1_s + \alpha\,y1_e$$
$$\hat{x2}_f = (1-\alpha)\,x2_s + \alpha\,x2_e$$
$$\hat{y2}_f = (1-\alpha)\,y2_s + \alpha\,y2_e$$

### 3.3. Ví dụ số

Cho `step = 11` (d = 10), hai keyframe:
- $B_0 = (100, 50, 200, 150)$ tại frame 0
- $B_{11} = (210, 60, 310, 160)$ tại frame 11

Frame trung gian $f = 5$ ($k = 5$, $\alpha = 5/11 \approx 0.4545$):

$$\hat{x1}_5 = (1-0.4545) \times 100 + 0.4545 \times 210 = 54.55 + 95.45 = \mathbf{150.0}$$

| Frame | $\alpha$ | $\hat{x1}$ |
|---|---|---|
| 1 | 0.0909 | 109.09 |
| 3 | 0.2727 | 127.27 |
| 5 | 0.4545 | 150.00 |
| 7 | 0.6364 | 172.73 |
| 9 | 0.8182 | 190.91 |

### 3.4. Triển khai (Python)

```python
def linear_interpolate_group(group: pd.DataFrame, step: int) -> pd.DataFrame:
    group = group.sort_values('frame_idx').set_index('frame_idx', drop=False)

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
```

### 3.5. Ưu / Nhược điểm

| | |
|---|---|
| ✅ **Ưu điểm** | Ước tính mượt mà, phản ánh xu hướng di chuyển thực tế |
| ✅ | IoU trung bình cao ($\approx 0.981$ trong thực nghiệm) |
| ⚠️ **Nhược điểm** | Cần **cả hai** keyframe (start và end) mới tính được |
| ⚠️ | Sai số lớn nếu đối tượng di chuyển phi tuyến (xoay, dừng đột ngột) |

---

## 4. Phương pháp 2: Forward-Fill (Last Observed Value Carried Forward — LOCF)

### 4.1. Ý tưởng

Khi **chưa có** keyframe tiếp theo (end), không thể nội suy tuyến tính. Thay vào đó, ta giả định đối tượng **đứng yên** so với lần detect cuối cùng. Tất cả frame trung gian đều nhận bbox của keyframe **trước đó**.

### 4.2. Công thức tính

$$\hat{B}_f = B_s \quad \forall f \in \{s+1,\ s+2,\ \ldots,\ e-1\}$$

Tức là:
$$\hat{x1}_f = x1_s, \quad \hat{y1}_f = y1_s, \quad \hat{x2}_f = x2_s, \quad \hat{y2}_f = y2_s$$

Không phụ thuộc vào $B_e$ — **chỉ cần keyframe start**.

### 4.3. Ví dụ số

Cùng ví dụ trên, $B_0 = (100, 50, 200, 150)$, `step = 11`:

| Frame | $\hat{x1}$ | Ghi chú |
|---|---|---|
| 1 | **100** | = $x1_0$ |
| 3 | **100** | = $x1_0$ |
| 5 | **100** | = $x1_0$ |
| 7 | **100** | = $x1_0$ |
| 9 | **100** | = $x1_0$ |

Tất cả frame trung gian đều **bằng nhau** và bằng giá trị detect cuối.

### 4.4. Triển khai (Python)

```python
def forward_fill_group(group: pd.DataFrame, step: int) -> pd.DataFrame:
    group = group.sort_values('frame_idx').set_index('frame_idx', drop=False)

    for col in BBOX_COLS:
        group[f'{col}_compensated'] = group[col].astype(float)

    frame_min, frame_max = group.index.min(), group.index.max()

    for start in range(frame_min, frame_max - step + 1, step):
        end = start + step
        if start not in group.index:
            continue  # không có anchor → bỏ qua

        bbox_start = group.loc[start, BBOX_COLS].values

        for k in range(1, step):
            f = start + k
            if f not in group.index or f >= end:
                continue
            group.loc[f, BBOX_COLS_COMP] = bbox_start  # copy nguyên bbox_start
```

### 4.5. Ưu / Nhược điểm

| | |
|---|---|
| ✅ **Ưu điểm** | Chỉ cần keyframe **trước đó** → dùng được trong real-time / streaming |
| ✅ | Không cần biết keyframe tương lai (causal) |
| ✅ | Đơn giản, chi phí tính toán thấp |
| ⚠️ **Nhược điểm** | IoU giảm nhanh khi đối tượng di chuyển nhanh |
| ⚠️ | Không phản ánh xu hướng di chuyển, bounding box bị "đứng" |

---

## 5. So sánh hai phương pháp

### 5.1. Bảng so sánh tổng quát

| Tiêu chí | Linear Interpolation | Forward-Fill (LOCF) |
|---|:---:|:---:|
| **Cần keyframe end?** | ✅ Có | ❌ Không |
| **Phù hợp real-time?** | ❌ | ✅ |
| **Độ chính xác (IoU)** | Cao (~0.981) | Trung bình (~0.962) |
| **Giả định chuyển động** | Đều (tuyến tính) | Đứng yên |
| **Độ phức tạp** | $O(n \cdot d)$ | $O(n \cdot d)$ |
| **Xử lý off-line** | ✅ Tốt nhất | ✅ Được |
| **Xử lý on-line/streaming** | ❌ Không thể | ✅ Tốt nhất |

### 5.2. Kết quả thực nghiệm

Dữ liệu test: 2 track (track_id 1 & 2), `d = 1` (step = 2):

| Phương pháp | Mean IoU (interpolated frames) |
|---|---|
| **Linear** | **0.9815** |
| **Forward-fill** | **0.9625** |

> **Nhận xét:** Linear interpolation cho IoU cao hơn ~2% trong điều kiện off-line. Forward-fill vẫn đạt IoU > 0.96, là lựa chọn tốt trong xử lý streaming.

---

## 6. Hướng dẫn sử dụng

### 6.1. Chạy trực tiếp

```bash
# Chỉnh METHOD trong __main__ rồi chạy:
python json_to_pandas_mot.py
```

### 6.2. Import vào module khác

```python
from json_to_pandas_mot import load_detections, apply_compensation, compute_iou_column
from json_to_pandas_mot import METHOD_LINEAR, METHOD_FORWARD

df_raw = load_detections("detection_results.json")

# --- Off-line: dùng nội suy tuyến tính ---
df_linear = apply_compensation(df_raw, d=10, method=METHOD_LINEAR)

# --- Real-time / streaming: dùng forward-fill ---
df_ffill  = apply_compensation(df_raw, d=10, method=METHOD_FORWARD)

# Đánh giá
df_result = compute_iou_column(df_linear)
```

### 6.3. Tham số `d`

| `d` | `step` | Ý nghĩa |
|---|---|---|
| 0 | 1 | Không có frame trung gian (mọi frame đều là keyframe) |
| 1 | 2 | Detect 1 frame, bỏ 1 frame |
| 10 | 11 | Detect 1 frame, bỏ 10 frame (mặc định) |

---

## 7. Sơ đồ luồng xử lý

```
detection_results.json
         │
         ▼
  load_detections()
         │
         ▼
  apply_compensation(df, d, method)
         │
    ┌────┴────┐
    ▼         ▼
 linear    forward
    │         │
    └────┬────┘
         │
         ▼
  compute_iou_column()
         │
         ▼
   print_summary()
```

---

## 8. Nguồn tham khảo

- [Wikipedia – Linear interpolation](https://en.wikipedia.org/wiki/Linear_interpolation)
- [Wikipedia – Imputation (statistics) – LOCF](https://en.wikipedia.org/wiki/Imputation_(statistics)#Last_observation_carried_forward)
- [Intersection over Union (IoU)](https://en.wikipedia.org/wiki/Jaccard_index)
