# Báo cáo Dashboard & Kết quả Thực nghiệm (Phần Khánh Nguyên)

**Dự án:** Intrusion Detection Analysis — Nhóm 07  
**Thành viên phụ trách:** Khánh Nguyên (`feature/dashboard`)  
**Các tệp chính thuộc phạm vi:** `app.py`, `dashboard/pipeline.py`, `dashboard/charts.py`, `tests/test_dashboard_pipeline.py`  
**Ngày thực thi & kiểm chứng:** 2026-12-14  

---

## 1. Mục tiêu của Dashboard

Trong đồ án **Intrusion Detection Analysis** của Nhóm 07, ứng dụng Streamlit Dashboard đóng vai trò tầng trình bày, kiểm tra tích hợp và trực quan hóa dữ liệu trên pipeline chung của nhóm. Dashboard giải quyết 4 bài toán trọng tâm:

1. **Minh bạch trạng thái tích hợp (Pipeline Visibility):** Hiển thị rõ ràng mức độ sẵn sàng của từng module (`Data Processor`, `Signature Detector`, `Anomaly Detector`, `Evaluation`) bằng các trạng thái `READY`, `PENDING`, `FAILED`. Các module chưa hoàn thiện được báo cáo trung thực là `Chờ tích hợp / N/A`, tuyệt đối không giả lập kết quả hoặc hiển thị số `0`.
2. **Đánh giá công bằng và chống rò rỉ dữ liệu (Leakage-Free Evaluation):** Đảm bảo các bộ phát hiện chỉ nhận 4 đặc trưng hành vi đăng nhập (`X_train_normal` hoặc `X_test`), hoàn toàn tách biệt khỏi `label` và `attack_type`; mọi chỉ số (`Accuracy`, `Precision`, `Recall`, `F1-score`, `Confusion Matrix`) đều tính trên cùng tập `X_test` và `y_test` giữ nguyên thứ tự dòng gốc.
3. **Trực quan hóa chuẩn học phần Trực quan hóa dữ liệu:** Áp dụng quy trình từ bao quát đến chi tiết (10 câu hỏi phân tích) cùng 5 nguyên tắc thiết kế biểu đồ của Schwabish (2021): *Cho thấy dữ liệu, Giảm nhiễu (Data-Ink), Gắn chữ với hình (tiêu đề chủ động, nhãn trực tiếp, chú thích), Tránh spaghetti (Small Multiples)* và *Bắt đầu từ màu xám*.
4. **Truy vết sự kiện & phân tích lỗi (Error Analysis):** Cho phép người đọc lọc nhanh `True Positives (TP)`, `False Positives (FP)`, `False Negatives (FN)` và `True Negatives (TN)` để giải thích vì sao một số ca tấn công bị bỏ sót.

---

## 2. Kiến trúc hệ thống (Separation of Concerns)

```text
data/processed/train.csv  &  data/processed/test.csv
                        │
                        ▼
        modules/data_processor.py :: prepare_data()
        (Trả về: X_train, X_train_normal, X_test, y_train, y_test, test_metadata)
                        │
          ┌─────────────┴─────────────┐
          ▼                           ▼
modules/signature_detector.py   modules/anomaly_detector.py
   detect_intrusions(X_test)     [PENDING — chưa có API thực thi]
          │                           │
          └─────────────┬─────────────┘
                        ▼
       dashboard/pipeline.py :: run_dashboard_pipeline()
       - Kiểm tra schema, chống rò rỉ nhãn và kiểm tra index alignment
       - Bộ chuyển đổi metric phía Dashboard (sklearn.metrics) khi
         evaluation/evaluation.py còn trống (PENDING)
       - Ghép bảng kết quả duy nhất (results_df) & tính tương quan EDA
                        │
          ┌─────────────┴─────────────┐
          ▼                           ▼
   dashboard/charts.py             app.py
   (12 hàm Figure Matplotlib      (Giao diện Streamlit tiếng Việt:
    chuẩn Agg, start-with-gray)    Header, Trạng thái, 5 KPI, 4 Tab)
```

- **Tầng dữ liệu (`modules/data_processor.py` — Nguyễn Quốc Tuấn):** Nạp và xác thực CSV đầu vào, tách 4 đặc trưng số khỏi ground truth và cung cấp `X_train_normal` (`y_train == 0`).
- **Tầng phát hiện (`modules/signature_detector.py` — Tuấn; `modules/anomaly_detector.py` — Ngọc Sang):** Tách biệt hoàn toàn khỏi logic giao diện; Dashboard không sao chép luật phát hiện và không tự viết `IsolationForest`.
- **Tầng điều phối & kiểm soát (`dashboard/pipeline.py`):** Kiểm tra tuple 6 phần tử, chặn cột `label`/`attack_type` trong ma trận đặc trưng, kiểm tra khớp index trước khi ghép `row_id`, tính `TP/FP/FN/TN` bằng vector `np.select` và chuyển mọi lỗi biên thành trạng thái `FAILED` gọn gàng.
- **Tầng trực quan hóa (`dashboard/charts.py`) & UI (`app.py`):** Lưu `DashboardState` một lần mỗi phiên qua `st.session_state`, cung cấp nút `Chạy lại Pipeline`, đóng figure Matplotlib ngay sau khi vẽ (`plt.close(fig)`), và dừng các biểu đồ phụ thuộc nếu dữ liệu nền bị lỗi.

---

## 3. Phạm vi dữ liệu (Data Scope)

Tất cả số liệu thực nghiệm dưới đây được trích xuất trực tiếp từ tập **Synthetic Login Intrusion Dataset v1.0** có sẵn trong repository (tạo bởi `data/generate_dataset.py` với `seed = 42`, dải IP ví dụ RFC 5737 `192.0.2.x`). **Đây là dữ liệu mô phỏng, không phải log đăng nhập thực tế.**

### 3.1. Phân chia tập Train / Test

| Phân tập (Split) | Tổng bản ghi | Normal (`label = 0`) | Attack (`label = 1`) | Tỉ lệ Attack | Vai trò trong Pipeline |
|---|---:|---:|---:|---:|---|
| Dữ liệu gốc (`data/raw/login_intrusion_dataset.csv`) | 10.000 | 7.000 | 3.000 | 30,0% | Tập dữ liệu tổng hợp gốc (`seed = 42`) |
| Tập Train (`data/processed/train.csv`) | 7.000 | 4.900 | 2.100 | 30,0% | Toàn bộ tập huấn luyện (`X_train`, `y_train`) |
| Tập con Train Normal (`X_train_normal`) | 4.900 | 4.900 | 0 | 0,0% | Huấn luyện không giám sát cho Anomaly Detector |
| Tập Test (`data/processed/test.csv`) | 3.000 | 2.100 | 900 | 30,0% | Chuẩn kiểm thử dùng chung (`X_test`, `y_test`) |

### 3.2. Phân bố kịch bản trên Tập Test (`n = 3.000`)

| `attack_type` (Ground Truth) | Nhãn (`label`) | Số lượng bản ghi | Tỉ trọng trên Tập Test |
|---|---:|---:|---:|
| `Normal` | `0` | 2.100 | 70,00% |
| `Brute Force` | `1` | 312 | 10,40% |
| `Password Spraying` | `1` | 312 | 10,40% |
| `Abnormal Login Behavior` | `1` | 276 | 9,20% |
| **Tổng cộng** | — | **3.000** | **100,00%** |

### 3.3. Đặc trưng đầu vào vs Cột Ground Truth

- **4 đặc trưng đưa vào mô hình:** `total_attempts`, `failed_attempts`, `successful_attempts`, `unique_accounts`.
- **Cột chỉ dùng sau suy luận để hiển thị & đánh giá:** `label`, `attack_type`, `timestamp`, `source_ip`.

---

## 4. Các phân khu của Dashboard & Áp dụng học phần Trực quan hóa dữ liệu

Ứng dụng `app.py` được thiết kế dạng một trang (`layout="wide"`) theo nguyên lý Shneiderman (*Tổng quan trước → Lọc & so sánh → Chi tiết từng bản ghi*) và lộ trình **10 câu hỏi từ bao quát đến chi tiết** (tham khảo bài giảng *Trực quan hóa dữ liệu*):

1. **Header & Cảnh báo dữ liệu tổng hợp:** Nêu rõ tên dự án, `Synthetic Login Intrusion Dataset v1.0 (seed 42, IP 192.0.2.x)` và nút `Chạy lại Pipeline`.
2. **Thanh Trạng thái Pipeline + Hướng dẫn đọc nhanh:** 4 cột trạng thái (`READY`/`PENDING`/`FAILED`) kèm hai expander gọn cho *Hướng dẫn đọc nhanh Dashboard* và *Chi tiết kỹ thuật Pipeline (Diagnostics)*.
3. **5 Thẻ KPI Tổng quan (Câu hỏi 1):** Quy mô Train (`7.000`), Test (`3.000`), Attack thực tế (`900`), Signature gắn cờ (`747`), Anomaly gắn cờ (`Chưa khả dụng (Pending)`).
4. **4 Tab chuyên biệt:**
   - **Tab 1 — `1. Khám phá Dữ liệu (EDA)` (Câu hỏi 2, 3, 6, 7, 8):** Bảng chia tập, biểu đồ cân bằng Train/Test, xếp hạng kịch bản Attack, lưới 2×2 **Boxplot theo kịch bản (`1,5×IQR`)** kết hợp tùy chọn **Histogram**, biểu đồ **Scatter (`failed_attempts` vs `unique_accounts`)** tô nền xám cho Normal, **Heatmap ma trận tương quan Pearson** (bảng màu phân kỳ quanh 0) và bảng thống kê mô tả `X_test`.
   - **Tab 2 — `2. Đánh giá & So sánh Mô hình` (Câu hỏi 4, 5):** Bảng so sánh Signature vs Anomaly (`Pending / N/A`), biểu đồ cột 4 chỉ số (`Accuracy`, `Precision`, `Recall`, `F1-score`), Ma trận nhầm lẫn 2×2 (`TN`, `FP`, `FN`, `TP`), phân bổ `signature_reason` và biểu đồ tỉ lệ phát hiện theo từng `actual_attack_type` có chú thích chỉ thẳng điểm nghẽn.
   - **Tab 3 — `3. Truy vết Sự kiện (Explorer)` (Câu hỏi 9):** Khối xem nhanh **Top 10 ca bị bỏ sót (`FN`)** có số lần thử cao nhất, bộ lọc song ngữ (Chế độ lọc, Lý do Signature, Nhãn thực tế, Kịch bản thực tế), sắp xếp và giới hạn dòng (`50` mặc định đến `Tất cả`) với nhãn cột tiếng Việt phân biệt rõ **Dự đoán** và **Thực tế**.
   - **Tab 4 — `4. Phương pháp & Kết luận Lab` (Câu hỏi 10):** Tổng hợp phương pháp, 5 nguyên tắc trực quan hóa đã áp dụng, giới hạn dữ liệu tổng hợp và 3 đề xuất hành động tiếp theo cho Nhóm 07.

---

## 5. Hợp đồng tích hợp (Integration Contract)

| Thành phần | API / Tệp thực tế | Đầu vào từ Dashboard | Đầu ra & Kiểm tra tại `dashboard/pipeline.py` | Trạng thái |
|---|---|---|---|---|
| **Data Processor** | `modules/data_processor.py` (`prepare_data()`) | Đọc `data/processed/train.csv` & `test.csv` | Tuple 6 phần tử; kiểm tra không chứa `label`/`attack_type` trong `X_*`, không thiếu/âm, nhãn `{0, 1}` và khớp index | `READY` |
| **Signature Detector** | `modules/signature_detector.py` (`detect_intrusions()`) | Bản sao `X_test[FEATURE_COLUMNS]` (4 cột) | DataFrame gồm `signature_prediction` (`0`/`1`) và `signature_reason`; khớp 3.000 dòng và index `X_test` | `READY` |
| **Anomaly Detector** | `modules/anomaly_detector.py` | Theo hợp đồng: `X_train_normal` và `X_test` | Theo hợp đồng: `anomaly_prediction` và `anomaly_score`; hiện tệp rỗng 0 byte nên giữ cổng `PENDING` | `PENDING` |
| **Evaluation** | `evaluation/evaluation.py` | Theo hợp đồng: `y_test` và dự đoán 2 detector | Hiện tệp rỗng 0 byte; Dashboard tạm dùng `compute_detection_metrics()` (`sklearn.metrics`) | `PENDING` (adapter hoạt động) |

---

## 6. Quy chuẩn Chỉ số Đánh giá (Metrics)

- **Lớp dương (Positive class):** `Attack = 1`; **Lớp âm (Negative class):** `Normal = 0`.
- **Xử lý chia 0:** `zero_division=0` cho `Precision`, `Recall`, `F1-score`.
- **Các chỉ số (`sklearn.metrics`):**
  - `Accuracy` = `(TP + TN) / Tổng`
  - `Precision` = `TP / (TP + FP)`
  - `Recall` = `TP / (TP + FN)`
  - `F1-score` = `2 * (Precision * Recall) / (Precision + Recall)`
- **Quy ước Ma trận nhầm lẫn (`labels=[0, 1]`):** Trục dọc (hàng) = **Nhãn Thực tế (`Actual`)**, trục ngang (cột) = **Nhãn Dự đoán (`Predicted`)**, cấu trúc `[[TN, FP], [FN, TP]]`.

> **Công bố minh bạch về Adapter:** Do `evaluation/evaluation.py` hiện đang rỗng (`0` byte), toàn bộ chỉ số trong Section 7 được tính bởi **bộ chuyển đổi metric phía Dashboard (`compute_detection_metrics()` trong `dashboard/pipeline.py`)** sử dụng `sklearn.metrics`, **không phải** kết quả trả về từ `evaluation/evaluation.py`.

---

## 7. Kết quả Thực nghiệm (Số liệu từ lần chạy thật)

### 7.1. Môi trường thực thi

- **Ngày chạy kiểm chứng:** `2026-12-14`
- **Hệ điều hành:** Windows 11 (`Python 3.13.7`)
- **Thư viện đã kiểm chứng:** `Streamlit 1.39.0`, `Pandas 2.2.3`, `Scikit-learn 1.7.2`, `Matplotlib 3.9.2`
- **Điểm chạy thực nghiệm:** `dashboard.pipeline.run_dashboard_pipeline()` trên cùng `X_test` (`n = 3.000`)

### 7.2. Bảng tổng hợp hiệu năng trên Tập Test (`n = 3.000`, Positive = `Attack 1`)

| Bộ phát hiện | Trạng thái | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP | Số ca gắn cờ (Tỉ lệ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Signature Detector** (`modules/signature_detector.py`) | `READY` | `0.9490` | `1.0000` | `0.8300` | `0.9071` | 2.100 | 0 | 153 | 747 | 747 (24,90%) |
| **Anomaly Detector** (`Isolation Forest`, `modules/anomaly_detector.py`) | `PENDING` | Chờ tích hợp | Chờ tích hợp | Chờ tích hợp | Chờ tích hợp | N/A | N/A | N/A | N/A | Chờ tích hợp |

- Giá trị F1-score chưa làm tròn từ runtime: `0.907103825136612`.
- **Ma trận nhầm lẫn của Signature Detector:**
  - Hàng `Normal (0)`: `TN = 2.100` (`100,0%`), `FP = 0` (`0,0%`).
  - Hàng `Attack (1)`: `FN = 153` (`17,0%`), `TP = 747` (`83,0%`).

> **Ghi chú so sánh:** Do `modules/anomaly_detector.py` đang ở trạng thái **Pending Integration** (0 byte), chưa có số liệu thực nghiệm của Isolation Forest và báo cáo **không** đưa ra kết luận so sánh hai thuật toán ở thời điểm hiện tại.

### 7.3. Phân bổ lý do phát hiện (`signature_reason`, `n = 3.000`)

| `signature_reason` | Nhãn dự đoán | Số bản ghi | Tỉ trọng Tập Test |
|---|---:|---:|---:|
| `Normal login behavior` | `0` (Normal) | 2.253 | 75,10% |
| `Password Spraying detected` | `1` (Attack) | 303 | 10,10% |
| `Brute Force detected` | `1` (Attack) | 296 | 9,87% |
| `Abnormal Login Behavior detected` | `1` (Attack) | 148 | 4,93% |
| **Tổng cộng** | — | **3.000** | **100,00%** |

### 7.4. Khả năng phát hiện theo từng kịch bản thực tế (`actual_attack_type`)

| Kịch bản thực tế | Tổng bản ghi Test | Signature gắn cờ (`1`) | Bỏ sót (`FN`) / Đúng (`TN`) | Tỉ lệ gắn cờ (%) |
|---|---:|---:|---:|---:|
| `Normal` | 2.100 | 0 | 2.100 (`TN`) | 0,00% |
| `Password Spraying` | 312 | 303 | 9 (`FN`) | 97,12% |
| `Brute Force` | 312 | 296 | 16 (`FN`) | 94,87% |
| `Abnormal Login Behavior` | 276 | 148 | 128 (`FN`) | **53,62%** |
| **Tổng cộng** | **3.000** | **747** | **2.253** (`2.100 TN + 153 FN`) | **24,90%** |

### 7.5. Thống kê EDA & Tương quan trên Tập Test (`n = 3.000`)

- **Tương quan Pearson với `actual_label`:** `total_attempts` (`+0.863`), `failed_attempts` (`+0.780`), `unique_accounts` (`+0.500`), `successful_attempts` (`+0.352`); lưu ý đa cộng tuyến mạnh giữa `total_attempts` và `failed_attempts` (`r = +0.930`).
- **Trung vị theo kịch bản (`Q1–Q3`):**
  - `Normal`: `total_attempts` trung vị `4` (`Q1=2`, `Q3=6`, `max=7`); `failed_attempts` trung vị `0` (`max=4`).
  - `Brute Force`: `failed_attempts` trung vị `24` (`Q1=17`, `Q3=30`), `unique_accounts` trung vị `1`.
  - `Password Spraying`: `unique_accounts` trung vị `10` (`Q1=7`, `Q3=12`), `failed_attempts` trung vị `16,5`.
  - `Abnormal Login Behavior`: `successful_attempts` trung vị `12` (`Q1=9`, `Q3=16`), `failed_attempts` trung vị `4`, `unique_accounts` trung vị `2`.

---
