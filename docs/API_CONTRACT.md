# API CONTRACT
## Intrusion Detection Analysis – Version 1.0

**Project:** Intrusion Detection Analysis  
**Dataset:** Synthetic Login Intrusion Dataset v1.0  
**Language:** Python 3.14  
**Dashboard:** Streamlit  
**Machine Learning:** Scikit-learn

---

## 1. Project Overview

The project compares two intrusion detection methods:

- Signature-based Detection.
- Anomaly-based Detection using Isolation Forest.

Both methods must use the same dataset and the same testing set to ensure a fair comparison.

## 2. Dataset Configuration

| Property | Value |
|---|---|
| Dataset name | Synthetic Login Intrusion Dataset |
| Total records | 10,000 |
| Normal records | 7,000 |
| Attack records | 3,000 |
| Training ratio | 70% |
| Testing ratio | 30% |
| Random seed | 42 |

### Attack Scenarios

1. Brute Force.
2. Password Spraying.
3. Abnormal Login Behavior.

## 3. Dataset Schema

| Column | Type | Description |
|---|---|---|
| timestamp | datetime | Login observation timestamp |
| source_ip | string | Source IP address |
| total_attempts | integer | Total login attempts |
| failed_attempts | integer | Failed login attempts |
| successful_attempts | integer | Successful login attempts |
| unique_accounts | integer | Number of unique accounts attempted |
| label | integer | 0 = Normal, 1 = Attack |
| attack_type | string | Normal or attack scenario |

**Important:** `label` and `attack_type` are ground-truth columns. They must never be used as model input features.

## 4. Data Processor

**File:** `modules/data_processor.py`  
**Responsible:** Nguyễn Quốc Tuấn

Responsibilities:

- Load the official dataset.
- Validate required columns.
- Check missing and invalid values.
- Separate features and labels.
- Split data into training and testing sets.
- Preserve metadata for evaluation and dashboard display.
- Coordinate with both detector owners to keep the shared CSV schema and model inputs consistent.

Model features:

- total_attempts
- failed_attempts
- successful_attempts
- unique_accounts

Expected outputs:

- X_train
- X_test
- y_train
- y_test
- Test metadata

Use random seed 42 for reproducibility.

## 5. Signature Detector

**File:** `modules/signature_detector.py`  
**Responsible:** Nguyễn Quốc Tuấn
**Branch:** `feature/signature-detection`

Responsibilities:

- Research signature-based intrusion detection.
- Define and document explicit rules for suspicious login activity.
- Test normal and abnormal login cases.
- Review related code and Pull Requests, and support project integration.

Input:

- pandas DataFrame containing the four agreed model features.

Output:

- signature_prediction: 0 = Normal, 1 = Attack.
- signature_reason: explanation of the triggered detection rule.

Detection scenarios:

- Brute Force.
- Password Spraying.
- Abnormal Login Behavior.

The algorithm must use explicit, documented detection rules.

It must not use `label` or `attack_type` to generate predictions.

Deliverables:

- `modules/signature_detector.py`
- Documented detection rules.
- Test results for normal and abnormal cases.
- Signature-based theory section in the project report.

## 6. Anomaly Detector

**File:** `modules/anomaly_detector.py`  
**Responsible:** Ngọc Sang
**Branch:** `feature/anomaly-detection`

Algorithm: Isolation Forest.

Responsibilities:

- Research anomaly-based intrusion detection and the Isolation Forest algorithm.
- Build a model to detect anomalous login behavior.
- Test the model using simulated data.
- Coordinate input and output formats with Nguyễn Quốc Tuấn.

Input:

- Training feature DataFrame.
- Testing feature DataFrame.

Output:

- anomaly_prediction: 0 = Normal, 1 = Attack.
- anomaly_score: anomaly score for each test record.

Responsibilities:

- Train using normal training records only.
- Predict anomalies on the test set.
- Preserve original row order.
- Do not use ground-truth columns as model features.

Deliverables:

- `modules/anomaly_detector.py`
- Isolation Forest model and prediction results.
- Anomaly-based theory section in the project report.

## 7. Evaluation

**File:** `evaluation/evaluation.py`

Input:

- y_test
- signature_prediction
- anomaly_prediction

Metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

Both algorithms must be evaluated using the same test labels.

## 8. Dashboard

**File:** `app.py`  
**Responsible:** Khánh Nguyên
**Branch:** `feature/dashboard`

Responsibilities:

- Research Streamlit and design the dashboard interface.
- Display dataset statistics.
- Display normal and attack records.
- Display suspicious login events.
- Display results from both detection algorithms.
- Build visual comparisons of the two detection methods.
- Integrate and visualize Accuracy, Precision, Recall, and F1-score.
- Display confusion matrices.
- Test the dashboard after integration.

The dashboard must use the outputs of the existing modules instead of implementing duplicate detection algorithms.

Deliverables:

- `app.py` and the Streamlit dashboard.
- Data visualizations comparing the detection methods.
- Dashboard and experimental-results section in the project report.

## 9. Git Collaboration Rules

- Each member works on their assigned feature branch.
- Do not modify main directly.
- Commit actual completed work.
- Push changes to GitHub.
- Submit Pull Requests for review.
- The Leader reviews changes before merging.

## 10. Reproducibility and Data Integrity

- Random seed: 42.
- Use one official dataset for the whole team.
- Both algorithms must share the same test set.
- Ground-truth columns must not enter model training.
- Synthetic data must be clearly documented.
- Experimental results must come from actual program execution.

---

**Version:** 1.0  
**Status:** Pending team approval  
**Project Leader:** Nguyễn Quốc Tuấn