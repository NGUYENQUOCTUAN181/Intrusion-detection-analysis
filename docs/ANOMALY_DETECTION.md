# Anomaly-based Detection (Isolation Forest)

**File:** `modules/anomaly_detector.py`
**Phụ trách:** Ngọc Sang
**Nhánh:** `feature/anomaly-detection`

Mọi số liệu dưới đây lấy từ lần chạy thực tế `python -m modules.anomaly_detector` trên `data/processed/test.csv` (dữ liệu giả lập, seed 42). Kết quả đầy đủ nằm ở `results/anomaly_evaluation_summary.json`.

## 1. Ý tưởng của thuật toán

Isolation Forest không học "thế nào là tấn công". Nó tìm những bản ghi **dễ bị cô lập** so với phần còn lại của dữ liệu.

1. Mỗi cây chọn ngẫu nhiên một feature và một ngưỡng cắt ngẫu nhiên, chia dữ liệu thành hai nhánh, rồi lặp lại.
2. Bản ghi nằm xa đám đông (số lần đăng nhập thất bại rất lớn, số tài khoản bị thử rất nhiều) bị tách riêng sau rất ít lần cắt, nghĩa là **đường đi ngắn**.
3. Bản ghi bình thường nằm trong đám đông nên cần nhiều lần cắt hơn, nghĩa là **đường đi dài**.
4. Điểm bất thường được tính từ độ dài đường đi trung bình qua toàn bộ rừng cây.

## 2. Cách áp dụng trong dự án

| Hạng mục | Giá trị |
|---|---|
| Feature | `total_attempts`, `failed_attempts`, `successful_attempts`, `unique_accounts` |
| Dữ liệu huấn luyện | Chỉ các bản ghi `label == 0` của `train.csv` (4.900 bản ghi) |
| Dữ liệu kiểm thử | `test.csv`, 3.000 bản ghi, dùng chung với Signature-based |
| Tham số | `n_estimators=100`, `contamination=0.05`, `random_state=42` |
| Đầu ra | `anomaly_prediction` (0 = Normal, 1 = Attack), `anomaly_score` |

- `label` và `attack_type` **không** đi vào mô hình. Hàm kiểm tra chỉ lấy đúng 4 cột feature.
- sklearn trả về `-1` (bất thường) và `1` (bình thường). Module đổi sang quy ước của dự án: `-1` thành `1`, `1` thành `0`.
- `anomaly_score = -decision_function(X)`, nên **điểm càng lớn càng bất thường**. Điểm này chỉ dùng để xếp hạng, không phải xác suất.
- Hàm `detect_anomalies()` giữ nguyên chỉ số (index) và thứ tự dòng của `X_test`.
- Mô hình được lưu ở `artifacts/isolation_forest.joblib` và có thể nạp lại bằng `load_model()`.

### Vì sao chỉ huấn luyện trên dữ liệu Normal

Nhóm thử huấn luyện cùng cấu hình trên toàn bộ `X_train` (có lẫn tấn công):

| Cách huấn luyện | Precision | Recall | F1 |
|---|---|---|---|
| Chỉ dữ liệu Normal (đang dùng) | 0,882 | 0,934 | 0,907 |
| Toàn bộ dữ liệu train | 1,000 | 0,162 | 0,279 |

Tấn công chiếm 30% dữ liệu nên không còn "hiếm". Mô hình coi chúng là hành vi bình thường và bỏ sót hơn 83% số vụ.

## 3. Kết quả đánh giá

| Chỉ số | Giá trị |
|---|---|
| Accuracy | 0,9427 |
| Precision | 0,8816 |
| Recall | 0,9344 |
| F1-score | 0,9072 |

Ma trận nhầm lẫn (hàng = thực tế, cột = dự đoán):

| | Dự đoán Normal | Dự đoán Attack |
|---|---|---|
| **Thực tế Normal** | 1.987 (TN) | 113 (FP) |
| **Thực tế Attack** | 59 (FN) | 841 (TP) |

Kết quả theo từng kịch bản tấn công:

| Kịch bản | Số bản ghi | Phát hiện đúng | Tỷ lệ |
|---|---|---|---|
| Brute Force | 312 | 312 | 100% |
| Password Spraying | 312 | 312 | 100% |
| Abnormal Login Behavior | 276 | 217 | 78,6% |

## 4. Hạn chế

1. **Bỏ sót nhóm Abnormal Login Behavior.** Toàn bộ 59 bản ghi bị bỏ sót thuộc nhóm này (21,4% của nhóm). Trong nhóm này, `total_attempts` chỉ từ 8 đến 25 và `failed_attempts` từ 0 đến 12, thấp hơn nhiều so với Brute Force và Password Spraying nên dễ lẫn vào vùng hành vi bình thường. Nguyên nhân chính là 4 feature theo API Contract không có thông tin về giờ đăng nhập hay IP lạ, nên mô hình không thấy được điểm bất thường của nhóm này.
2. **Cảnh báo nhầm.** Mô hình báo nhầm 113 trên 2.100 bản ghi Normal (5,38%), sát với `contamination = 0.05`. Tham số này làm mô hình luôn gắn cờ khoảng 5% dữ liệu bình thường, kể cả khi hoàn toàn không có tấn công. Trong hệ thống thật, tỷ lệ này tạo ra rất nhiều cảnh báo giả mà người vận hành phải kiểm tra.
3. **Nhạy với `contamination`.** Tham số này quyết định ngưỡng và phải chọn trước. Cùng một mô hình nhưng đổi tham số cho kết quả rất khác nhau:

   | contamination | Precision | Recall | F1 | Cảnh báo nhầm (FP) |
   |---|---|---|---|---|
   | 0,01 | 0,964 | 0,594 | 0,735 | 20 |
   | 0,02 | 0,939 | 0,804 | 0,867 | 47 |
   | **0,05** | **0,882** | **0,934** | **0,907** | **113** |
   | 0,10 | 0,838 | 0,964 | 0,897 | 168 |
   | 0,20 | 0,687 | 1,000 | 0,814 | 410 |

   Giá trị 0,05 cho F1 cao nhất trong các mức đã thử.
4. **Không giải thích được lý do.** Isolation Forest chỉ đưa ra điểm số, không nói rule nào bị vi phạm. Signature-based có cột `signature_reason`, còn Anomaly-based thì không.
5. **Dữ liệu giả lập.** Dữ liệu sinh ngẫu nhiên có ranh giới giữa Normal và Attack rõ hơn thực tế. Các tỷ lệ ở trên không nên xem là hiệu năng khi triển khai thật.
6. **Phụ thuộc vào dữ liệu Normal ban đầu.** Nếu hành vi bình thường thay đổi (thêm người dùng, thêm dịch vụ), mô hình cần huấn luyện lại. Nếu dữ liệu "Normal" lỡ lẫn tấn công, mô hình sẽ học nhầm chúng thành bình thường.
7. **Điểm số không phải xác suất.** Không thể hiểu `anomaly_score` là "khả năng bị tấn công" bao nhiêu phần trăm.

## 5. So sánh ngắn với Signature-based

| | Signature-based | Anomaly-based |
|---|---|---|
| Cách làm | Rule cố định do con người viết | Học từ hành vi Normal |
| Giải thích | Có `signature_reason` | Chỉ có `anomaly_score` |
| Tấn công mới | Chỉ bắt được kiểu đã có rule | Có thể bắt được hành vi lạ |
| Cảnh báo nhầm | Phụ thuộc độ chặt của rule | Luôn có do `contamination` |

## 6. Cách chạy lại

```bash
pip install -r requirements.txt
python -m modules.anomaly_detector
python -m unittest tests.test_anomaly_detector
```
