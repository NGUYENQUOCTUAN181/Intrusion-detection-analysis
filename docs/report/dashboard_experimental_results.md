# Báo Cáo Thực Nghiệm Dashboard — Đề Tài 7
**Đề tài:** So sánh Phát hiện dựa trên Dấu hiệu (Signature-Based Detection) và Phát hiện Bất thường (Anomaly-Based Detection)  
**Thành phần phụ trách:** Khánh Nguyên (`feature/dashboard` — tích hợp toàn pipeline, củng cố kiểm tra dữ liệu & Streamlit Dashboard `app.py`)

---

## 1. Mục Tiêu và Phạm Vi Dữ Liệu

Đề tài đánh giá hai phương pháp phát hiện xâm nhập trên cùng một tập kiểm thử chung nhằm đối chiếu **độ chính xác**, **dương tính giả (`FP` / `FPR`)**, **âm tính giả (`FN` / `FNR`)**, **khả năng giải thích** và **các trường hợp bất đồng**.  
- **Phạm vi thực tế trong repository:** Dữ liệu hiện tại là **dữ liệu sự kiện đăng nhập tổng hợp (`Synthetic Login Dataset`)**, **chưa có tệp `.pcap`, Zeek log hay Suricata alert từ môi trường mạng/lab**. Do đó, mọi kết quả chỉ phản ánh đánh giá định lượng trên bài toán phát hiện bất thường hành vi đăng nhập tổng hợp.

---

## 2. Nguồn Dữ Liệu, Quy Trình Chia Tập & Kiểm Tra Chất Lượng

- **Nguồn dữ liệu gốc:** `data/raw/login_intrusion_dataset.csv` (`10,000` bản ghi: `7,000 Normal`, `3,000 Attack`), được tạo xác định bởi `data/generate_dataset.py` với `SEED = 42`, dải IP giả lập RFC 5737 (`192.0.2.1`–`192.0.2.254`), dấu thời gian trong quý 1/2026 (`2026-01-01 00:00:00` đến `2026-03-31 23:57:00`).
- **Tập Train/Test:** Lưu tại `data/processed/train.csv` (`7,000` dòng: `4,900 Normal`, `2,100 Attack`) và `data/processed/test.csv` (`3,000` dòng: `2,100 Normal`, `900 Attack`), tái lập chính xác tuyệt đối từ `raw` bằng `train_test_split(raw, test_size=0.3, random_state=42, stratify=raw['label'])`.
- **Phân bố `attack_type` trên Tập Test (`n = 3,000`):** `Normal = 2,100 (70.0%)`, `Brute Force = 312 (10.4%)`, `Password Spraying = 312 (10.4%)`, `Abnormal Login Behavior = 276 (9.2%)`.
- **Kiểm tra chất lượng trong `modules/data_processor.py` (chỉ kiểm tra, không tự ý xóa dòng):**
  - Giá trị thiếu (`NaN/null`), vô hạn (`inf/-inf`), kiểu `bool`, số âm: `0` vi phạm trên cả Train và Test.
  - Bất biến vật lý `failed_attempts + successful_attempts == total_attempts`: thỏa 100%.
  - Bản ghi trùng toàn dòng (`duplicated()`): `0` trên `raw`, `train.csv` và `test.csv`. Có `4` cặp trùng `(timestamp, source_ip)` trong `train.csv` nhưng không dùng làm khóa duy nhất để xóa bản ghi một cách tùy tiện.
  - Chồng lấn nội dung `Train/Test`: `0` bản ghi trùng toàn cột giữa `train.csv` và `test.csv`.

---

## 3. Bảng Đặc Trưng Đầu Vào & Metadata (Chống Leakage)

| Nhóm cột | Tên cột | Kiểu & Vai trò | Đưa vào model? |
| :--- | :--- | :--- | :---: |
| **Đặc trưng** | `total_attempts` | Số nguyên `>= 0` — tổng lượt đăng nhập phiên | **Có** |
| **Đặc trưng** | `failed_attempts` | Số nguyên `>= 0` — số lượt sai mật khẩu | **Có** |
| **Đặc trưng** | `successful_attempts` | Số nguyên `>= 0` — số lượt thành công | **Có** |
| **Đặc trưng** | `unique_accounts` | Số nguyên `>= 0` — số tài khoản khác nhau | **Có** |
| **Metadata / Nhãn** | `timestamp`, `source_ip`, `attack_type`, `label` | Chỉ dùng cho audit, đối chiếu bảng và trực quan hóa | **Không** |

---

## 4. Cơ Chế Signature Detector & Thứ Tự Ưu Tiên (`modules/signature_detector.py`)

Tính dẫn xuất `failure_rate = failed_attempts / total_attempts` (gán mẫu số `1` khi `total_attempts == 0`), sau đó áp dụng 3 luật tường minh **loại trừ lẫn nhau theo thứ tự ưu tiên**:

1. **Ưu tiên 1 — Password Spraying (`"Password Spraying detected"`):** `unique_accounts >= 5` **và** `failure_rate >= 0.60`.
2. **Ưu tiên 2 — Brute Force (`"Brute Force detected"`):** `failed_attempts >= 10` **và** `failure_rate >= 0.80` (không khớp Luật 1).
3. **Ưu tiên 3 — Abnormal Login Behavior (`"Abnormal Login Behavior detected"`):** `total_attempts >= 8` **và** `successful_attempts >= 12` **và** `unique_accounts <= 3` (không khớp Luật 1 và Luật 2).

> **Xác minh xung đột luật trên Test:** Có **`159` bản ghi** `Password Spraying` đồng thời thỏa ngưỡng thô của `Brute Force`; thứ tự ưu tiên trên đảm bảo toàn bộ `159` bản ghi giữ đúng lý do `"Password Spraying detected"` mà không bị ghi đè nhầm.

---

## 5. Cơ Chế Anomaly Detector (`modules/anomaly_detector.py`)

- **Mô hình:** `IsolationForest(n_estimators=100, contamination=0.05, random_state=42, n_jobs=-1)`.
- **Huấn luyện Normal-only:** Chỉ fit trên `X_train_normal` (`4,900` mẫu `label == 0` của Tập Train), hoàn toàn không dùng `y_test` hay nhãn Attack để học hoặc chọn ngưỡng.
- **Ý nghĩa `contamination = 0.05`:** Thiết lập ngưỡng phân vị cắt vùng mật độ thấp (~5% đuôi phân phối trên tập Normal Train), **không phải** giả định chắc chắn tỉ lệ tấn công trong Tập Test.
- **Chiều `anomaly_score`:** Tính bằng `-model.decision_function(X)`. Giá trị `> 0.0` (tương ứng `predict == -1`) được gán nhãn dự đoán `1` (`Attack`), giá trị `<= 0.0` được gán `0` (`Normal`). Trên Tập Test đo được dải điểm `[-0.1405, +0.1441]`.

---

## 6. Công Thức Chỉ Số & Quy Ước Đánh Giá (`evaluation/evaluation.py`)

Trên ma trận nhầm lẫn chuẩn `labels=[0, 1]` (`Positive = Attack 1`), tổng `TN + FP + FN + TP = N`:
- $\text{Accuracy} = \frac{TP + TN}{N}$, $\quad\text{Precision} = \frac{TP}{TP + FP}$
- $\text{Recall (TPR)} = \frac{TP}{TP + FN}$, $\quad\text{FPR} = \frac{FP}{FP + TN}$
- $\text{FNR} = \frac{FN}{TP + FN}$, $\quad\text{TNR} = \frac{TN}{TN + FP}$, $\quad F_1 = \frac{2 \cdot \text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$
- **Quy ước `zero_division=0`:** Khi mẫu số bằng `0` (ví dụ tập kiểm thử biên chỉ gồm một lớp hoặc mô hình không dự đoán nhãn dương), `Precision/Recall/F1` và các tỉ lệ `TPR/FPR/FNR/TNR` trả về `0.0` an toàn.

---

## 7. Kết Quả Thực Nghiệm Trên Cùng Tập Test (`n = 3,000`)

| Phương pháp | Accuracy | Precision | Recall (TPR) | F1-score | FPR | FNR | TN / FP / FN / TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Signature Detector (Rule-based)** | `0.9490` | `1.0000` | `0.8300` | `0.9071` | `0.0000` | `0.1700` | `2,100 / 0 / 153 / 747` |
| **Anomaly Detector (Isolation Forest)** | `0.9427` | `0.8816` | `0.9344` | `0.9072` | `0.0538` | `0.0656` | `1,987 / 113 / 59 / 841` |
| **Hybrid OR** *(phân tích bổ sung)* | `0.9503` | `0.8843` | `0.9600` | `0.9206` | `0.0538` | `0.0400` | `1,987 / 113 / 36 / 864` |

### Breakdown theo `actual_attack_type`
- `Normal (2,100)`: Signature gắn cờ `0 (0.00%)`, Anomaly `113 (5.38%)`, Hybrid OR `113 (5.38%)`.
- `Brute Force (312)`: Signature `296 (94.87%)`, Anomaly `312 (100.00%)`, Hybrid OR `312 (100.00%)`.
- `Password Spraying (312)`: Signature `303 (97.12%)`, Anomaly `312 (100.00%)`, Hybrid OR `312 (100.00%)`.
- `Abnormal Login Behavior (276)`: Signature `148 (53.62%)`, Anomaly `217 (78.62%)`, Hybrid OR `240 (86.96%)`.

> **Đánh đổi của phân tích bổ sung Hybrid OR:** Kết hợp OR đẩy `Recall` từ `0.8300`/`0.9344` lên `0.9600` (`FN` giảm còn `36`), nhưng kế thừa nguyên vẹn `113 FP` (`FPR = 0.0538`) từ Anomaly Detector nên **không phải phương án luôn tốt hơn** nếu môi trường nhạy cảm với cảnh báo giả.

---

## 8. Phân Tích 3 Trường Hợp Bất Đồng Thực Nghiệm (`253` ca = `8.43%`)

Trong `3,000` bản ghi kiểm thử: `2,711` ca đồng thuận đúng (`1,987 Normal TN`, `724 Attack TP`), **`36` ca bỏ sót kép** (`Sig FN & Anom FN`, toàn bộ là `Abnormal Login Behavior` — **tách riêng, không gọi là bất đồng**), và **`253` ca hai thuật toán cho kết quả trái ngược**:

1. **Bất đồng 1 — Chỉ Anomaly bắt đúng (`Sig=0 FN, Anom=1 TP`: `117` ca = `3.90%`):**
   - *Phân bố:* `92 Abnormal Login Behavior`, `16 Brute Force`, `9 Password Spraying`.
   - *Ví dụ thực tế:* `row_id=15` (`192.0.2.101`, `total=14, failed=5, succ=9, acc=2`, `actual_label=1 Abnormal Login Behavior`, `signature_reason="Normal login behavior"`, `anomaly_score=+0.0711`); `row_id=22` (`192.0.2.98`, `total=13, failed=9, succ=4, acc=1`, `actual_label=1 Brute Force`, `signature_reason="Normal login behavior"`, `anomaly_score=+0.0936`).
   - *Lý giải:* Nằm sát dưới ngưỡng cứng (`failed=9 < 10` hoặc `successful=9 < 12`), khiến Rule bỏ sót; trong không gian 4 chiều của Isolation Forest, điểm dữ liệu tách khỏi vùng dày đặc của Normal Train nên bị phát hiện đúng.
2. **Bất đồng 2 — Chỉ Signature bắt đúng (`Sig=1 TP, Anom=0 FN`: `23` ca = `0.77%`):**
   - *Phân bố:* `23 Abnormal Login Behavior`.
   - *Ví dụ thực tế:* `row_id=672` (`192.0.2.102`, `total=15, failed=1, succ=14, acc=2`, `actual_label=1 Abnormal Login Behavior`, `signature_reason="Abnormal Login Behavior detected"`, `anomaly_score=-0.0464`); `row_id=709` (`192.0.2.187`, `total=22, failed=1, succ=21, acc=3`, `signature_reason="Abnormal Login Behavior detected"`, `anomaly_score=-0.0464`).
   - *Lý giải:* `successful_attempts >= 12` và `unique_accounts <= 3` khớp chuẩn Luật 3 của Signature, nhưng `failed_attempts = 1` rất thấp nên mô hình mật độ đánh giá vùng score âm (`<= 0`).
3. **Bất đồng 3 — Anomaly báo giả trên Normal (`Sig=0 TN, Anom=1 FP`: `113` ca = `3.77%`):**
   - *Phân bố:* `113 Normal`.
   - *Ví dụ thực tế:* `row_id=35` (`192.0.2.90`, `total=1, failed=1, succ=0, acc=2`, `actual_label=0 Normal`, `signature_reason="Normal login behavior"`, `anomaly_score=+0.0717`); `row_id=45` (`192.0.2.34`, `total=1, failed=1, succ=0, acc=1`, `actual_label=0 Normal`, `anomaly_score=+0.0564`).
   - *Lý giải:* Do tác dụng cắt đuôi `contamination=0.05`, các phiên bình thường có `failure_rate` lệch khỏi vùng trung tâm (`failed=1, succ=0`) rơi vào nhóm `5%` ngoài biên của Isolation Forest, trong khi Signature không kích hoạt nhầm.

---

## 9. Sai Lệch Tỷ Lệ Cơ Sở (Base-Rate Fallacy)

Theo định lý Bayes:
$$\text{PPV} = P(\text{Attack} \mid \text{Alert}) = \frac{\text{TPR} \cdot p}{\text{TPR} \cdot p + \text{FPR} \cdot (1 - p)}$$
với giả định `TPR` và `FPR` đo trên Tập Test giữ nguyên khi tỉ lệ tấn công thực tế $p$ thay đổi. Trên tập Test cân bằng giả lập ($p = 30.0\%$), Anomaly có `Precision = 88.16%`. Khi $p$ giảm xuống mức thực tế **`1.0%`** trên `10,000` phiên:
- **Anomaly Detector (`TPR=0.9344, FPR=0.0538`):** kỳ vọng `93.4 TP`, **`532.7 FP`**, `6.6 FN` -> **PPV tụt xuống còn `14.92%`** (khoảng `85%` cảnh báo phát ra là báo giả).
- **Signature Detector (`TPR=0.8300, FPR=0.0000` trên Test hiện tại):** nếu giữ nguyên `FPR=0.0` sẽ kỳ vọng `83.0 TP, 0 FP, 17.0 FN` -> `PPV = 100.0%`; tuy nhiên cần nhấn mạnh giá trị `FPR=0.0000` chỉ quan sát trên Tập Test tổng hợp hiện tại và không đảm bảo không phát sinh `FP` trong sản xuất.

---

## 10. Dương Tính Giả / Âm Tính Giả & Chi Phí Vận Hành SOC

- **Dương tính giả (`FP`):** Gây quá tải điều tra (*alert fatigue*), tăng chi phí nhân lực SOC hoặc gián đoạn người dùng nếu cấu hình chặn tự động vội vàng. Vì vậy **không khuyến nghị auto-block dựa trên kết luận `FP = 0` ở một lần chia dữ liệu tổng hợp**.
- **Âm tính giả (`FN`):** Khiến phiên xâm nhập (`Abnormal Login Behavior` mật độ thấp, brute-force sát ngưỡng) lọt qua tầng phòng thủ mà không tạo vết cảnh báo.

---

## 11. Giới Hạn Đánh Giá & Phương Án Chuyển Đổi Dữ Liệu Thực Tế

1. **Separability by construction:** Bộ sinh `data/generate_dataset.py` đặt `Normal` chỉ có `total_attempts` trong `[1, 7]`, còn `Attack` từ `>= 8`. Kiểm chứng trực tiếp cho thấy luật đơn giản `total_attempts >= 8` đạt `Accuracy = 1.0000, Precision = 1.0000, Recall = 1.0000, FPR = 0.0000` trên cả `raw`, `train` và `test`. Đây là tách lớp do cách sinh dữ liệu theo ngưỡng (không phải leakage cột nhãn), làm kết quả lạc quan hơn môi trường thật.
2. **Thiếu nguồn PCAP / Network Traffic & kịch bản đơn giản:** Chưa có PCAP/Zeek/Suricata flow trong repo; chỉ đánh giá trên 1 lần chia 70/30 (`10,000` bản ghi) với 4 bộ đếm phiên, thiếu GeoIP, thiết bị, độ nhạy tài khoản.
3. **Phương án bổ sung được đề xuất:** Giữ nguyên pipeline demo hiện tại để tái lập và đối chiếu, đồng thời nếu người dùng cung cấp tập PCAP/Zeek đã xác minh nguồn và giấy phép, bổ sung adapter trích xuất feature tầng phiên/flow khớp chuẩn `modules/data_processor.py` mà không làm thay đổi mô hình đánh giá.

---

## 12. Kết Luận & Ảnh Minh Chứng

Trong phạm vi bộ dữ liệu đăng nhập tổng hợp hiện có, **Signature Detector** nổi bật về độ đặc hiệu đo được (`FP=0` trên Test, `Precision=1.0000`) và tính giải thích tường minh qua `signature_reason`, trong khi **Anomaly Detector (`IsolationForest`)** tăng mạnh `Recall` (`0.9344` so với `0.8300`, bắt thêm `117` ca tấn công lọt ngưỡng cứng) với đánh đổi phát sinh `113 FP` (`FPR = 5.38%`) và chịu tác động rõ rệt của *base-rate fallacy* khi tỉ lệ tấn công thực tế thấp.

**Ảnh minh chứng Dashboard trong `docs/screenshots/`:**
1. `docs/screenshots/01_overview_and_data_preparation.png`
2. `docs/screenshots/02_feature_engineering_and_eda.png`
3. `docs/screenshots/03_model_evaluation_and_confusion_matrix.png`
4. `docs/screenshots/04_disagreement_cases_demo.png`
5. `docs/screenshots/05_event_explorer_and_csv_export.png`
6. `docs/screenshots/06_theory_and_base_rate_fallacy.png`
