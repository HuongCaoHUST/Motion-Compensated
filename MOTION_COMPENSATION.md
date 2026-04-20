# Tài liệu: Bù Chuyển Động Bounding Box (Motion Compensation)

> **File triển khai:** `json_to_pandas_mot.py`  
> **Cập nhật lần cuối:** 2026-04-20

---

## 1. Tổng quan

Trong bài toán theo dõi đối tượng (Object Tracking / MOT), detector thường chạy định kỳ (ví dụ: cứ mỗi `d + 1` frame mới detect một lần). Các frame **trung gian** (không được detect) cần được ước tính vị trí bounding box thông qua thuật toán **bù chuyển động**.

Module này hỗ trợ **ba phương pháp**:

| # | Phương pháp | Hàm API | Hằng số |
|---|---|---|---|
| 1 | Nội suy tuyến tính | `apply_linear_interpolation` | `METHOD_LINEAR = "linear"` |
| 2 | Forward-fill (LOCF) | `apply_forward_fill` | `METHOD_FORWARD = "forward"` |
| 3 | Kalman Filter (CV) | `apply_kalman_filter` | `METHOD_KALMAN = "kalman"` |

Tất cả đều được gọi qua hàm thống nhất:
```python
apply_compensation(df, d=10, method=METHOD_LINEAR)
apply_compensation(df, method=METHOD_KALMAN, q_pos=1e-2, q_vel=1e-3, r=0.1)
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

## 5. Phương pháp 3: Kalman Filter (Constant Velocity Model)

### 5.1. Ý tưởng

Kalman Filter (KF) là bộ lọc tối ưu cho hệ thống tuyến tính với nhiễu Gaussian. Thay vì chỉ nội suy hay sao chép giá trị, KF **duy trì một mô hình trạng thái nội bộ** (vị trí + vận tốc) và cập nhật liên tục qua hai bước:

1. **Predict (dự đoán):** dùng mô hình vật lý để ước tính trạng thái tiếp theo.
2. **Update (cập nhật):** khi có observation (keyframe), hiệu chỉnh dự đoán bằng cách kết hợp có trọng số giữa mô hình và đo lường.

Mô hình sử dụng: **Constant Velocity (CV)** — vận tốc không đổi giữa các bước thời gian.

> Mỗi tọa độ `x1, y1, x2, y2` được lọc **độc lập** bởi một KF riêng.

### 5.2. Mô hình trạng thái

**Vector trạng thái** (state vector) cho mỗi tọa độ:

$$\mathbf{x} = \begin{bmatrix} p \\ v \end{bmatrix}$$

Trong đó $p$ = vị trí (position), $v$ = vận tốc (velocity).

**Observation** $z = [p]$ — chỉ đo được vị trí (bbox từ detector).

### 5.3. Các ma trận Kalman

| Ma trận | Ký hiệu | Giá trị | Ý nghĩa |
|---|---|---|---|
| Transition | $F$ | $\begin{bmatrix}1 & \Delta t \\ 0 & 1\end{bmatrix}$ | Mô hình vật lý CV |
| Observation | $H$ | $\begin{bmatrix}1 & 0\end{bmatrix}$ | Chỉ quan sát vị trí |
| Process noise | $Q$ | $\text{diag}(q_p, q_v) \cdot \Delta t^2$ | Mức độ bất định của mô hình |
| Measurement noise | $R$ | $[r]$ | Độ nhiễu của detector |
| Covariance | $P$ | $I_2$ (khởi tạo) | Độ không chắc chắn của trạng thái |

### 5.4. Hai bước lặp

#### Bước 1 — Predict (mọi frame, kể cả frame trung gian)

$$\hat{\mathbf{x}}_{k|k-1} = F \cdot \mathbf{x}_{k-1}$$
$$P_{k|k-1} = F P_{k-1} F^\top + Q$$

Áp dụng tại **frame trung gian**: chỉ chạy predict, không có $z$ → dùng $\hat{p}$ làm compensated.

#### Bước 2 — Update (chỉ tại keyframe)

$$S = H P_{k|k-1} H^\top + R$$
$$K = P_{k|k-1} H^\top S^{-1} \quad \text{(Kalman gain)}$$
$$\mathbf{x}_k = \hat{\mathbf{x}}_{k|k-1} + K\,(z_k - H\hat{\mathbf{x}}_{k|k-1})$$
$$P_k = (I - K H)\, P_{k|k-1}$$

Áp dụng tại **keyframe**: kết hợp dự đoán với observation → bbox được **làm mịn (smoothed)**.

### 5.5. Vai trò của các tham số nhiễu

| Tham số | Mặc định | Ý nghĩa |
|---|---|---|
| `q_pos` | `1e-2` | Nhiễu quá trình trên vị trí; tăng → KF linh hoạt hơn với thay đổi vị trí |
| `q_vel` | `1e-3` | Nhiễu quá trình trên vận tốc; tăng → KF cho phép gia tốc lớn hơn |
| `r` | `1e-1` | Nhiễu đo lường; **tăng r** → tin mô hình hơn detector; **giảm r** → tin detector hơn |

### 5.6. Ví dụ số

Cho tọa độ $x1$, khởi tạo tại frame 0: $p_0 = 100$, $v_0 = 0$.
Vận tốc thực tế: +10 px/frame. Detector đo: frame 0 = 100, frame 2 = 120 (step = 2).

**Frame 1 (intermediate, $\Delta t = 1$):**
$$\hat{p}_1 = p_0 + v_0 \cdot 1 = 100 + 0 = 100 \quad \text{(predict)}$$

**Frame 2 (keyframe, $z = 120$):**
$$\hat{p}_2 = \hat{p}_1 + \hat{v}_1 \cdot 1 = 100 \quad \text{(predict)}$$
$$K \approx 0.99 \quad \text{(gain cao vì } P \text{ lớn)}$$
$$p_2 = 100 + 0.99 \times (120 - 100) = \mathbf{119.8} \quad \text{(update)}$$

→ Vận tốc được học dần: $v_2 \approx +9.9$, frame 3 sẽ predict $\hat{p}_3 \approx 129.7$.

### 5.7. Triển khai (Python)

```python
class _BBoxKalman:
    """Kalman filter cho một tọa độ scalar, mô hình Constant Velocity."""
    def __init__(self, init_pos, q_pos=1e-2, q_vel=1e-3, r=1e-1):
        self.x = np.array([[init_pos], [0.0]])   # [position, velocity]
        self.P = np.eye(2)
        self.H = np.array([[1.0, 0.0]])
        self.R = np.array([[r]])
        self.Q_diag = np.array([q_pos, q_vel])

    def predict(self, dt=1.0):
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = np.diag(self.Q_diag * dt**2)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0, 0])

    def update(self, z):
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (np.array([[z]]) - self.H @ self.x)
        self.P = (np.eye(2) - K @ self.H) @ self.P
        return float(self.x[0, 0])

# Mỗi track dùng 4 KF (x1, y1, x2, y2) độc lập
# Keyframe  → predict(dt) rồi update(measurement)
# Intermediate → chỉ predict(dt=1), không update
```

### 5.8. Ưu / Nhược điểm

| | |
|---|---|
| ✅ **Ưu điểm** | Lọc nhiễu (smoothing) trên cả keyframe, không chỉ interpolate |
| ✅ | Học vận tốc chuyển động → predict tốt hơn forward-fill |
| ✅ | Causal: chỉ cần dữ liệu quá khứ → dùng được real-time |
| ✅ | Xử lý tốt khi detector bị jitter (rung bbox) |
| ⚠️ **Nhược điểm** | Cần tune tham số `q_pos`, `q_vel`, `r` |
| ⚠️ | Thời gian hội tụ vận tốc cần vài keyframe đầu |
| ⚠️ | Phức tạp hơn hai phương pháp kia |

---

## 6. So sánh ba phương pháp

### 6.1. Bảng so sánh tổng quát

| Tiêu chí | Linear | Forward-Fill | Kalman Filter |
|---|:---:|:---:|:---:|
| **Cần keyframe end?** | ✅ Có | ❌ Không | ❌ Không |
| **Phù hợp real-time?** | ❌ | ✅ | ✅ |
| **Làm mịn keyframe?** | ❌ | ❌ | ✅ |
| **Học vận tốc?** | ❌ | ❌ | ✅ |
| **Độ chính xác (IoU)** | Cao (~0.981) | Trung bình (~0.962) | Phụ thuộc tune |
| **Giả định chuyển động** | Đều, tuyến tính | Đứng yên | Vận tốc không đổi (CV) |
| **Độ phức tạp tính toán** | $O(n \cdot d)$ | $O(n \cdot d)$ | $O(n \cdot 4 \cdot 2^2)$ |
| **Xử lý off-line** | ✅ Tốt nhất | ✅ Được | ✅ Tốt |
| **Xử lý on-line/streaming** | ❌ Không thể | ✅ Tốt nhất | ✅ Tốt |
| **Cần tune tham số?** | ❌ | ❌ | ✅ (`q_pos`, `q_vel`, `r`) |

### 6.2. Kết quả thực nghiệm

Dữ liệu test: 2 track (track_id 1 & 2), `d = 1` (step = 2):

| Phương pháp | Mean IoU (interpolated frames) | Ghi chú |
|---|---|---|
| **Linear** | **0.9815** | Off-line, cần cả 2 keyframe |
| **Forward-fill** | **0.9625** | Causal, real-time |
| **Kalman Filter** | *phụ thuộc tune* | Causal + smoothing |

> **Gợi ý chọn phương pháp:**
> - **Off-line, độ chính xác cao nhất** → `METHOD_LINEAR`
> - **Real-time, đơn giản** → `METHOD_FORWARD`
> - **Real-time, detector jitter nhiều** → `METHOD_KALMAN`

---

## 7. Hướng dẫn sử dụng

### 7.1. Chạy trực tiếp

```bash
# Chỉnh METHOD trong __main__ rồi chạy:
python json_to_pandas_mot.py
```

### 7.2. Import vào module khác

```python
from json_to_pandas_mot import load_detections, apply_compensation, compute_iou_column
from json_to_pandas_mot import METHOD_LINEAR, METHOD_FORWARD, METHOD_KALMAN

df_raw = load_detections("detection_results.json")

# --- Off-line: nội suy tuyến tính ---
df_linear = apply_compensation(df_raw, d=10, method=METHOD_LINEAR)

# --- Real-time, đơn giản: forward-fill ---
df_ffill  = apply_compensation(df_raw, d=10, method=METHOD_FORWARD)

# --- Real-time, smoothing: Kalman Filter ---
df_kalman = apply_compensation(df_raw, method=METHOD_KALMAN,
                               q_pos=1e-2, q_vel=1e-3, r=0.1)

# Đánh giá
df_result = compute_iou_column(df_kalman)
```

### 7.3. Tinh chỉnh Kalman Filter

| Tình huống | Gợi ý điều chỉnh |
|---|---|
| Detector ổn định, ít jitter | Giảm `r` → tin detector hơn |
| Detector jitter nhiều | Tăng `r` → tin mô hình nhiều hơn |
| Đối tượng tăng tốc đột ngột | Tăng `q_vel` → cho phép vận tốc thay đổi nhanh |
| Cần bbox mượt hơn | Giảm `q_pos` và `q_vel` |

### 7.4. Tham số `d` (cho Linear và Forward-fill)

| `d` | `step` | Ý nghĩa |
|---|---|---|
| 0 | 1 | Không có frame trung gian (mọi frame đều là keyframe) |
| 1 | 2 | Detect 1 frame, bỏ 1 frame |
| 10 | 11 | Detect 1 frame, bỏ 10 frame (mặc định) |

---

## 8. Sơ đồ luồng xử lý

```
detection_results.json
         │
         ▼
  load_detections()
         │
         ▼
  apply_compensation(df, d, method)
         │
    ┌────┼────────────┐
    ▼    ▼            ▼
 linear  forward    kalman
  (off-line)  (causal)  (causal+smooth)
    │         │            │
    └────┬────┘────────────┘
         │
         ▼
  compute_iou_column()
         │
         ▼
   print_summary()
```

---

## 9. Nguồn tham khảo

- [Wikipedia – Linear interpolation](https://en.wikipedia.org/wiki/Linear_interpolation)
- [Wikipedia – Imputation (statistics) – LOCF](https://en.wikipedia.org/wiki/Imputation_(statistics)#Last_observation_carried_forward)
- [Wikipedia – Kalman filter](https://en.wikipedia.org/wiki/Kalman_filter)
- [Constant Velocity model in tracking](https://en.wikipedia.org/wiki/Kalman_filter#Example_application,_technical)
- [Intersection over Union (IoU)](https://en.wikipedia.org/wiki/Jaccard_index)
