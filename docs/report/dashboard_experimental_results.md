# Báo cáo Dashboard & Kết quả Thực nghiệm (Phần Khánh Nguyên)

**Dự án:** Intrusion Detection Analysis — Nhóm 07  
**Thành viên phụ trách:** Khánh Nguyên (`feature/dashboard`)  
**Các tệp chính thuộc phạm vi:** `app.py`, `dashboard/pipeline.py`, `dashboard/charts.py`, `tests/test_dashboard_pipeline.py`  
**Ngày thực thi & kiểm định lại:** 2026-12-14 (Phiên bản V1.1 sau Audit)  

---

## 1. Mục tiêu của Dashboard & Ranh giới trách nhiệm

Trong đồ án **Intrusion Detection Analysis** của Nhóm 07, Streamlit Dashboard là tầng trình bày, kiểm tra tích hợp và trực quan hóa dữ liệu trên pipeline chung. Phạm vi trách nhiệm của Khánh Nguyên theo `docs/API_CONTRACT.md` (Section 8) gồm:

1. **Thiết kế giao diện & trực quan hóa bằng Streamlit:** Xây dựng Dashboard một trang trực quan trên `app.py` kèm bộ helper `dashboard/pipeline.py` và `dashboard/charts.py`.
2. **Minh bạch trạng thái tích hợp (Pipeline Visibility):** Hiển thị trung thực trạng thái `READY`, `PENDING`, `FAILED` của từng thành phần (`Data Processor`, `Signature Detector`, `Anomaly Detector`, `Evaluation`), tuyệt đối không biến trạng thái thiếu/chưa tương thích thành số `0` hoặc dữ liệu giả.
3. **Đánh giá công bằng & chống rò rỉ dữ liệu:** Đảm bảo detector chỉ nhận 4 đặc trưng hành vi (`total_attempts`, `failed_attempts`, `successful_attempts`, `unique_accounts`); các cột `label`, `attack_type`, `timestamp`, `source_ip` chỉ tham gia ở tầng đối chiếu sau suy luận trên cùng `X_test` và `y_test`.
4. **Ranh giới tuyệt đối:** Dashboard không tự định nghĩa lại luật phát hiện xâm nhập (thuộc Nguyễn Quốc Tuấn), không tự huấn luyện Isolation Forest (thuộc Ngọc Sang), và không tự ý sửa dữ liệu hay hợp đồng API của nhóm.

---

## 2. Kiến trúc & Luồng dữ liệu thực tế

> **Phân biệt code tồn tại và code đã tích hợp:** Ở thời điểm kiểm định (`2026-12-14`), nhánh `feature/dashboard` (`HEAD = 4360054`) có `modules/anomaly_detector.py` rỗng `0` byte, nhưng working tree hiện tại đã có `159` dòng code (trùng khớp với `anomaly_detector.py` ở thư mục gốc của remote `origin/feature/anomaly-detection`). Tuy nhiên, Dashboard **chủ động giữ cổng `PENDING`** và chưa nối thực thi vì schema/API của tệp này chưa khớp hợp đồng `docs/API_CONTRACT.md`.

```text
data/processed/train.csv  +  data/processed/test.csv
                        │
                        ▼
        modules/data_processor.py :: prepare_data()   [READY]
        (Trả về: X_train, X_train_normal, X_test, y_train, y_test, test_metadata)
                        │
          ┌─────────────┴─────────────────────────────┐
          ▼                                           ▼
modules/signature_detector.py [READY]       modules/anomaly_detector.py [PENDING]
  detect_intrusions(X_test)                   (Có 159 dòng trong working tree nhưng
  -> signature_prediction (0/1)                lệch schema 5 cột & kiểu trả về;
  -> signature_reason                          chưa tích hợp vào inference)
          │                                           │
          └─────────────┬─────────────────────────────┘
                        ▼
       dashboard/pipeline.py :: run_dashboard_pipeline()
       - Kiểm tra tuple 6 phần tử, chống rò rỉ nhãn và bảo toàn index alignment
       - Phát hiện lệch schema Anomaly trước khi gọi model (không fill default)
       - Bộ chuyển đổi metric phía Dashboard (sklearn.metrics) khi
         evaluation/evaluation.py còn trống (PENDING)
       - Ghép bảng kết quả duy nhất (results_df) & tính tương quan EDA hậu kiểm
                        │
          ┌─────────────┴─────────────┐
          ▼                           ▼
   dashboard/charts.py             app.py
   (12 hàm Figure Matplotlib      (Streamlit UI tiếng Việt: Header,
    chuẩn Agg, start-with-gray)    Trạng thái, 5 KPI, 4 Tab tương tác)
```

---

## 3. Phạm vi dữ liệu & Tách biệt Ground Truth

Toàn bộ kết quả thực nghiệm dùng tập **Synthetic Login Intrusion Dataset v1.0** trong repository (`data/generate_dataset.py`, `seed = 42`, IP giả lập RFC 5737 `192.0.2.x`). **Đây là dữ liệu mô phỏng, không phải nhật ký sự cố mạng thực tế.**

### 3.1. Phân chia tập Train / Test (đọc thực tế từ `prepare_data()`)

| Phân tập (Split) | Tổng bản ghi | Normal (`label = 0`) | Attack (`label = 1`) | Tỉ lệ Attack | Vai trò trong Pipeline |
|---|---:|---:|---:|---:|---|
| Dữ liệu gốc (`data/raw/login_intrusion_dataset.csv`) | 10.000 | 7.000 | 3.000 | 30,0% | Tập dữ liệu tổng hợp gốc (`seed = 42`) |
| Tập Train (`data/processed/train.csv`) | 7.000 | 4.900 | 2.100 | 30,0% | Toàn bộ tập huấn luyện (`X_train`, `y_train`) |
| Tập con Train Normal (`X_train_normal`) | 4.900 | 4.900 | 0 | 0,0% | Tập mẫu bình thường dành cho Anomaly Detector (`y_train == 0`) |
| Tập Test (`data/processed/test.csv`) | 3.000 | 2.100 | 900 | 30,0% | Chuẩn kiểm thử dùng chung (`X_test`, `y_test`) |

### 3.2. Phân bố kịch bản trên Tập Test (`n = 3.000`)

| `attack_type` (Ground Truth) | Nhãn (`label`) | Số lượng bản ghi | Tỉ trọng Tập Test |
|---|---:|---:|---:|
| `Normal` | `0` | 2.100 | 70,00% |
| `Brute Force` | `1` | 312 | 10,40% |
| `Password Spraying` | `1` | 312 | 10,40% |
| `Abnormal Login Behavior` | `1` | 276 | 9,20% |
| **Tổng cộng** | — | **3.000** | **100,00%** |

### 3.3. Schema đặc trưng và bảo vệ chống rò rỉ nhãn (Target Leakage)

- **4 đặc trưng hợp đồng (`FEATURE_COLUMNS`):** `total_attempts`, `failed_attempts`, `successful_attempts`, `unique_accounts`.
- **Cột hậu kiểm & hiển thị (`METADATA_COLUMNS` & `label`):** `timestamp`, `source_ip`, `attack_type`, `label`.
- Hàm `_validate_feature_frame()` trong `dashboard/pipeline.py` chủ động chặn và báo `ValueError` nếu `label` hoặc `attack_type` xuất hiện trong `X_train`, `X_train_normal` hoặc `X_test`. Việc ghép bảng kết quả `results_df` chỉ thực hiện sau suy luận khi đã kiểm tra trùng khớp độ dài và `index.equals()`.

---

## 4. Trạng thái tích hợp từng thành phần

| Thành phần | Trạng thái Git (`HEAD` / Working tree / Remote) | Trạng thái tại Dashboard | Bằng chứng kiểm tra thực tế |
|---|---|---|---|
| **Data Processor** (`modules/data_processor.py`) | Đã commit trong `HEAD` | `READY` | `prepare_data()` trả tuple 6 phần tử hợp lệ; `X_train_normal.equals(X_train.loc[y_train == 0])` |
| **Signature Detector** (`modules/signature_detector.py`) | Đã commit trong `HEAD` | `READY` | `detect_intrusions(X_test.copy())` trả DataFrame `(3000, 2)` giữ nguyên index `X_test`, nhãn `{0, 1}` hợp lệ |
| **Anomaly Detector** (`modules/anomaly_detector.py`) | `HEAD`: `0` byte; Working tree: `159` dòng (`5.487` byte) trùng `anomaly_detector.py` ở root `origin/feature/anomaly-detection` | `PENDING` *(API & schema chưa tương thích hợp đồng)* | Module dùng 5 cột (`failed_login_count`, `login_hour`, `login_frequency`, `unique_ip_count`, `is_new_ip`) không có trong `X_test` (`4` cột hợp đồng); chạy thử với `_prepare_features()` cho thấy 4.900 dòng Train bị điền hằng số `[0, 12, 1, 1, 0]` và dự đoán toàn bộ 3.000 dòng Test là `Normal` (`score = 0.0`). |
| **Evaluation** (`evaluation/evaluation.py`) | `HEAD` & Working tree: `0` byte | `PENDING` *(Adapter `sklearn.metrics` hoạt động)* | Tệp đang rỗng `0` byte; các chỉ số được tính bằng `dashboard.pipeline.compute_detection_metrics()` |

---

## 5. Quy chuẩn Chỉ số & Ma trận nhầm lẫn

- **Lớp dương (Positive class):** `Attack = 1`; **Lớp âm (Negative class):** `Normal = 0`.
- **Xử lý chia 0:** `zero_division=0` cho `Precision`, `Recall`, `F1-score`.
- **Công thức (`sklearn.metrics`):**
  - `Accuracy` = `(TP + TN) / N`
  - `Precision` = `TP / (TP + FP)`
  - `Recall` = `TP / (TP + FN)`
  - `F1-score` = `2 * (Precision * Recall) / (Precision + Recall)`
- **Ma trận nhầm lẫn (`confusion_matrix(..., labels=[0, 1])`):**
  - Trục dọc = **Nhãn Thực tế (`Actual`)**, trục ngang = **Nhãn Dự đoán (`Predicted`)**.
  - Cấu trúc `[[TN, FP], [FN, TP]]`, tổng 4 ô luôn bằng `3.000`.

> **Công bố nguồn metric:** Mọi chỉ số ở Mục 6 được tính từ **bộ chuyển đổi metric phía Dashboard (`dashboard.pipeline.compute_detection_metrics`)** bằng `sklearn.metrics`, **không phải** kết quả từ `evaluation/evaluation.py`.

---

## 6. Kết quả Thực nghiệm & Phân tích EDA (Số liệu từ lần chạy thật)

### 6.1. Kết quả đánh giá trên Tập Test (`X_test`, `n = 3.000`, Positive = `Attack 1`)

| Bộ phát hiện | Trạng thái | Accuracy | Precision | Recall | F1-score | TN | FP | FN | TP | Số ca gắn cờ (Tỉ lệ) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Signature Detector** (`modules/signature_detector.py`) | `READY` | `0.9490` | `1.0000` | `0.8300` | `0.9071` | 2.100 | 0 | 153 | 747 | 747 (24,90%) |
| **Anomaly Detector** (`modules/anomaly_detector.py`) | `PENDING` | Chờ tích hợp | Chờ tích hợp | Chờ tích hợp | Chờ tích hợp | N/A | N/A | N/A | N/A | Chờ tích hợp |

- Giá trị F1-score chưa làm tròn: `0.907103825136612`.
- **Ma trận nhầm lẫn của Signature Detector:** Hàng `Normal (0)`: `TN = 2.100` (`100,0%`), `FP = 0` (`0,0%`); Hàng `Attack (1)`: `FN = 153` (`17,0%`), `TP = 747` (`83,0%`).
- **Kết luận so sánh hai thuật toán:** Do Anomaly Detector đang ở trạng thái `PENDING` (chưa tương thích schema để đánh giá trên cùng `X_train_normal` và `X_test`), **chưa có cơ sở thực nghiệm để kết luận phương pháp nào vượt trội hơn**.

### 6.2. Phân bổ lý do phát hiện (`signature_reason`, `n = 3.000`)

| `signature_reason` | Nhãn dự đoán | Số bản ghi | Tỉ trọng Tập Test |
|---|---:|---:|---:|
| `Normal login behavior` | `0` (Normal) | 2.253 | 75,10% |
| `Password Spraying detected` | `1` (Attack) | 303 | 10,10% |
| `Brute Force detected` | `1` (Attack) | 296 | 9,87% |
| `Abnormal Login Behavior detected` | `1` (Attack) | 148 | 4,93% |
| **Tổng cộng** | — | **3.000** | **100,00%** |

### 6.3. Phân tích theo từng kịch bản thực tế (`actual_attack_type` — riêng Signature Detector)

| Kịch bản thực tế | Mẫu số (`n`) | Signature gắn cờ (`1`) | Không gắn cờ (`0`) | Tỉ lệ gắn cờ (%) | Ý nghĩa chỉ số |
|---|---:|---:|---:|---:|---|
| `Normal` | 2.100 | 0 | 2.100 (`TN`) | 0,00% | Tỉ lệ cảnh báo giả (FPR) trên Normal |
| `Password Spraying` | 312 | 303 | 9 (`FN`) | 97,12% | Recall riêng kịch bản Password Spraying |
| `Brute Force` | 312 | 296 | 16 (`FN`) | 94,87% | Recall riêng kịch bản Brute Force |
| `Abnormal Login Behavior` | 276 | 148 | 128 (`FN`) | **53,62%** | Recall riêng kịch bản Abnormal Login Behavior |
| **Tổng cộng** | **3.000** | **747** | **2.253** (`2.100 TN + 153 FN`) | **24,90%** | — |

### 6.4. Phân tích EDA & Tương quan hậu kiểm trên Tập Test (`n = 3.000`)

- **Tương quan tuyến tính Pearson với `actual_label`:** `total_attempts` (`+0.863`), `failed_attempts` (`+0.780`), `unique_accounts` (`+0.500`), `successful_attempts` (`+0.352`); đa cộng tuyến giữa `total_attempts` và `failed_attempts` (`r = +0.930`). *(Lưu ý: Pearson r chỉ mô tả liên hệ tuyến tính trong EDA, không chứng minh nhân quả và không phản ánh trực tiếp hiệu năng mô hình).*
- **Trung vị (`Q1–Q3`) theo kịch bản:**
  - `Normal`: `total_attempts` trung vị `4` (`Q1=2`, `Q3=6`, `max=7`); `failed_attempts` trung vị `0` (`max=4`).
  - `Brute Force`: `failed_attempts` trung vị `24` (`Q1=17`, `Q3=30`), `unique_accounts` trung vị `1`.
  - `Password Spraying`: `unique_accounts` trung vị `10` (`Q1=7`, `Q3=12`), `failed_attempts` trung vị `16,5`.
  - `Abnormal Login Behavior`: `successful_attempts` trung vị `12` (`Q1=9`, `Q3=16`), `failed_attempts` trung vị `4`, `unique_accounts` trung vị `2`.

---

## 7. Cấu trúc các Tab & Hướng dẫn đọc biểu đồ

1. **Header, Trạng thái Pipeline & 5 KPI Tổng quan:** Nêu rõ dữ liệu tổng hợp (`seed 42`, IP `192.0.2.x`), cung cấp nút `Chạy lại Pipeline` (làm mới `st.session_state`), hiển thị 4 module status kèm hộp chẩn đoán, và 5 KPI phân biệt rõ thực tế vs dự đoán.
2. **Tab 1 — `1. Khám phá Dữ liệu (EDA)`:** Trình bày bảng chia tập, biểu đồ Train/Test, xếp hạng kịch bản Attack, lưới `2×2` Boxplot (`Q1–Q3`, trung vị, `1,5×IQR` và ngoại lệ) kèm tùy chọn Histogram, Scatter (`failed_attempts` vs `unique_accounts`, nền xám cho Normal + mốc tham chiếu 1 chiều), Heatmap tương quan Pearson và bảng thống kê mô tả `X_test`.
3. **Tab 2 — `2. Đánh giá & So sánh Mô hình`:** Hiển thị bảng so sánh Signature vs Anomaly (`Chờ tích hợp / N/A`), biểu đồ chỉ số đơn mô hình (chỉ bật biểu đồ nhóm khi có ≥ 2 detector hợp lệ), ma trận nhầm lẫn 2×2, phân bổ `signature_reason` và tỉ lệ gắn cờ theo kịch bản của riêng Signature Detector.
4. **Tab 3 — `3. Truy vết Sự kiện (Explorer)`:** Phân tách rạch ròi cột dự đoán (`signature_prediction`, `signature_reason`) với ground truth (`actual_label`, `actual_attack_type`, `signature_outcome`), cung cấp khối Top 10 ca Signature bỏ sót (`Signature FN`), bộ lọc theo Signature TP/FP/FN/TN và thông báo rõ khi bộ lọc rỗng.
5. **Tab 4 — `4. Phương pháp & Kết luận Lab`:** Tổng kết phương pháp, 5 nguyên tắc trực quan hóa (Schwabish 2021), giới hạn thực nghiệm và các đề xuất được tính động hoàn toàn từ `DashboardState`/`results_df`.

---

## 8. Kết quả Kiểm thử, Lệnh chạy & Môi trường Thực thi

### 8.1. Môi trường thực thi đã kiểm chứng

- **Hệ điều hành:** Windows 11 (`Python 3.13.7`, `pip 25.3`)
- **Phiên bản thư viện thực tế (`pip show`):** `streamlit 1.39.0`, `pandas 2.2.3`, `numpy 2.3.4`, `scikit-learn 1.7.2`, `matplotlib 3.9.2`

### 8.2. Lệnh kiểm thử & kết quả sau lần chỉnh sửa cuối

| Hạng mục kiểm tra | Lệnh thực thi | Kết quả |
|---|---|---|
| Kiểm tra cú pháp toàn bộ mã nguồn Dashboard & Test | `python -m py_compile app.py dashboard/__init__.py dashboard/pipeline.py dashboard/charts.py tests/test_dashboard_pipeline.py` | **Passed** (exit code `0`) |
| Unit tests, Integration tests thật & `AppTest` smoke test | `python -m unittest discover -s tests -v` | **Passed: 10/10 tests (`Ran 10 tests in 20.484s`, `OK`)** |
| Khởi chạy Dashboard thực tế | `streamlit run app.py` | Hoạt động (đã kiểm chứng trên `AppTest` với đủ 4 tab, 5 KPI, chuyển đổi bộ lọc `FN`/`FP` và nút `Chạy lại Pipeline`) |

---

## 9. Giới hạn, Integration Blockers & Đề xuất phối hợp

1. **Anomaly Integration Blocker (P1 — Quan trọng nhất):**
   - `modules/anomaly_detector.py` trong working tree (trùng với root `anomaly_detector.py` trên `origin/feature/anomaly-detection`) sử dụng 5 feature khác hợp đồng (`failed_login_count`, `login_hour`, `login_frequency`, `unique_ip_count`, `is_new_ip`), trả chuỗi `"Anomaly"/"Normal"` ở cột `anomaly_prediction`, gọi `reset_index(drop=True)` và mặc định ghi file CSV `results/anomaly_results.csv`.
   - **Cần phối hợp:** Ngọc Sang và trưởng nhóm Nguyễn Quốc Tuấn thống nhất chuẩn hóa `modules/anomaly_detector.py` dùng đúng 4 feature trong `docs/API_CONTRACT.md`, huấn luyện trên `X_train_normal`, trả `anomaly_prediction` (`0`/`1`) + `anomaly_score` giữ nguyên index `X_test`, và có chế độ không ghi file phụ khi Dashboard gọi.
2. **Evaluation Blocker:** `evaluation/evaluation.py` còn trống `0` byte. Cần thống nhất API dùng chung để thay thế dần adapter `sklearn.metrics` trong `dashboard/pipeline.py`.
3. **Rủi ro `requirements.txt`:** Tệp được lưu ở định dạng **UTF-16 LE có BOM (`b'\xff\xfe'`)** và pin các phiên bản mới hơn môi trường kiểm thử hiện tại (ví dụ `streamlit==1.68.0`, `pandas==3.1.2`, `scikit-learn==1.10.0`). Không tự ý sửa vì đây là file dùng chung của nhóm.
4. **Giới hạn dữ liệu tổng hợp:** Tập dữ liệu mô phỏng cố định (`seed = 42`, IP `192.0.2.x`), không đại diện trực tiếp cho lưu lượng đăng nhập thực tế trong môi trường production.
