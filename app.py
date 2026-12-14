"""
Dashboard Phân tích Phát hiện Xâm nhập (Intrusion Detection Analysis)
Deliverable chính của Khánh Nguyên (`feature/dashboard`) trên Streamlit.

Ghi chú phạm vi và thiết kế:
- Chỉ gọi dữ liệu từ `modules/data_processor.py` và bộ phát hiện từ `modules/signature_detector.py`
  thông qua `dashboard/pipeline.py` (không sao chép luật phát hiện, không tự viết Isolation Forest).
- Thiết kế trực quan hóa theo 5 nguyên tắc của học phần Trực quan hóa dữ liệu:
  Cho thấy dữ liệu, Giảm nhiễu, Gắn chữ với hình, Tránh spaghetti, Bắt đầu từ màu xám.
- Tổ chức nội dung theo lộ trình 10 câu hỏi từ bao quát (KPI) -> cơ cấu/so sánh ->
  phân phối/quan hệ/tương quan -> truy vết chi tiết và đề xuất hành động.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
import pandas as pd
import streamlit as st

from dashboard.charts import (
    plot_attack_type_detection_breakdown,
    plot_attack_type_distribution,
    plot_behavior_scatter,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_boxplots_by_attack_type,
    plot_feature_distributions,
    plot_metrics_comparison,
    plot_signature_reason_distribution,
    plot_single_detector_metrics,
    plot_split_overview,
    plot_test_class_distribution,
)
from dashboard.pipeline import (
    FEATURE_COLUMNS,
    LABEL_NAMES,
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_READY,
    DashboardState,
    DetectionMetrics,
    ModuleStatus,
    compute_attack_type_breakdown,
    compute_test_correlation_matrix,
    filter_events,
    run_dashboard_pipeline,
)

st.set_page_config(
    page_title="Intrusion Detection Analysis (IDS) — Nhóm 07",
    layout="wide",
)

_SESSION_STATE_KEY = "dashboard_state"

_STATUS_ALERT_FN = {
    STATUS_READY: st.success,
    STATUS_PENDING: st.info,
    STATUS_FAILED: st.error,
}

_STATUS_LABEL_VI = {
    STATUS_READY: "SẴN SÀNG (READY)",
    STATUS_PENDING: "CHỜ TÍCH HỢP (PENDING)",
    STATUS_FAILED: "LỖI (FAILED)",
}

_EXPLORER_COLUMN_ORDER = (
    "row_id",
    "timestamp",
    "source_ip",
    "total_attempts",
    "failed_attempts",
    "successful_attempts",
    "unique_accounts",
    "signature_prediction",
    "signature_reason",
    "anomaly_prediction",
    "anomaly_score",
    "actual_label",
    "actual_attack_type",
    "signature_outcome",
)

_EXPLORER_COLUMN_CONFIG = {
    "row_id": st.column_config.NumberColumn("Mã dòng (row_id)", format="%d"),
    "timestamp": st.column_config.TextColumn("Thời điểm (timestamp)"),
    "source_ip": st.column_config.TextColumn("IP nguồn giả lập (source_ip)"),
    "total_attempts": st.column_config.NumberColumn("Tổng lần thử", format="%d"),
    "failed_attempts": st.column_config.NumberColumn("Thất bại", format="%d"),
    "successful_attempts": st.column_config.NumberColumn("Thành công", format="%d"),
    "unique_accounts": st.column_config.NumberColumn("Số tài khoản", format="%d"),
    "signature_prediction": st.column_config.NumberColumn(
        "Dự đoán Signature (0/1)",
        help="Đầu ra từ modules/signature_detector.py: 0 = Normal, 1 = Attack",
        format="%d",
    ),
    "signature_reason": st.column_config.TextColumn(
        "Lý do luật (Signature)",
        help="Nhãn luật được kích hoạt bởi Signature Detector",
    ),
    "anomaly_prediction": st.column_config.NumberColumn(
        "Dự đoán Anomaly (0/1)",
        help="Đầu ra từ modules/anomaly_detector.py (khi sẵn sàng)",
        format="%d",
    ),
    "anomaly_score": st.column_config.NumberColumn("Điểm bất thường (Anomaly)", format="%.4f"),
    "actual_label": st.column_config.NumberColumn(
        "Nhãn thực tế (0/1)",
        help="Ground truth y_test chỉ dùng để đối chiếu đánh giá",
        format="%d",
    ),
    "actual_attack_type": st.column_config.TextColumn(
        "Kịch bản thực tế",
        help="Ground truth attack_type từ test_metadata",
    ),
    "signature_outcome": st.column_config.TextColumn(
        "Đối chiếu Signature (TP/FP/FN/TN)",
        help="Kết quả so sánh riêng signature_prediction với actual_label",
    ),
}


def _get_dashboard_state(force_refresh: bool = False) -> DashboardState:
    """Lưu trạng thái pipeline trong session_state để tránh chạy lại suy luận khi đổi bộ lọc."""
    if force_refresh or _SESSION_STATE_KEY not in st.session_state:
        st.session_state[_SESSION_STATE_KEY] = run_dashboard_pipeline()
    return st.session_state[_SESSION_STATE_KEY]


def _render_figure(fig: Figure | None) -> None:
    """Hiển thị Figure Matplotlib trên Streamlit và đóng ngay để tránh rò rỉ bộ nhớ."""
    if fig is None:
        return
    try:
        st.pyplot(fig, use_container_width=True)
    finally:
        plt.close(fig)


def _clean_diagnostic_text(text: str | None, max_len: int = 240) -> str:
    """Rút gọn chi tiết lỗi/trạng thái thành một dòng gọn, không tràn traceback ra giao diện."""
    if not text:
        return "Không có"
    first_line = str(text).strip().splitlines()[0]
    if len(first_line) > max_len:
        return f"{first_line[: max_len - 3]}..."
    return first_line


def _render_header() -> None:
    """Hiển thị tiêu đề dự án, cảnh báo dữ liệu tổng hợp và nút chạy lại pipeline."""
    title_col, action_col = st.columns([5, 1])
    with title_col:
        st.title("Phân tích Phát hiện Xâm nhập (Intrusion Detection Analysis)")
        st.caption(
            "Nhóm 07 · Dữ liệu: **Synthetic Login Intrusion Dataset v1.0** (seed 42, "
            "dải IP ví dụ RFC 5737 `192.0.2.x`). Đây là dữ liệu đăng nhập mô phỏng phục vụ "
            "nghiên cứu, **không phải** sự cố an ninh mạng thực tế."
        )
    with action_col:
        st.write("")
        if st.button("Chạy lại Pipeline", use_container_width=True):
            _get_dashboard_state(force_refresh=True)
            st.rerun()


def _render_pipeline_status_strip(state: DashboardState) -> None:
    """Hiển thị trạng thái sẵn sàng của 4 module và hướng dẫn đọc nhanh cho người xem."""
    st.subheader("Trạng thái Tích hợp Pipeline")
    statuses = (
        state.data_status,
        state.signature_status,
        state.anomaly_status,
        state.evaluation_status,
    )
    cols = st.columns(4)
    for col, mod in zip(cols, statuses):
        with col:
            alert_fn = _STATUS_ALERT_FN.get(mod.status, st.warning)
            status_vi = _STATUS_LABEL_VI.get(mod.status, mod.status)
            alert_fn(f"**{mod.name}** — `{status_vi}`\n\n{mod.message}")

    guide_col, diag_col = st.columns(2)
    with guide_col:
        with st.expander("Hướng dẫn đọc nhanh Dashboard (Từ bao quát đến chi tiết)", expanded=False):
            st.markdown(
                "1. **Bao quát (Overview KPIs):** Nắm quy mô `Train/Test`, tỉ lệ tấn công thực tế "
                "và số sự kiện bị các mô hình gắn cờ.\n"
                "2. **Tab 1 — Khám phá Dữ liệu (EDA):** Kiểm tra cân bằng tập dữ liệu, cơ cấu kịch bản, "
                "**Boxplot (Q1–Q3, trung vị, ngoại lệ)**, **Scatter quan hệ hành vi** và **Heatmap tương quan**.\n"
                "3. **Tab 2 — Đánh giá & So sánh:** Đọc `Accuracy`, `Precision`, `Recall`, `F1-score`, "
                "**Ma trận nhầm lẫn** và phát hiện điểm nghẽn theo từng loại tấn công.\n"
                "4. **Tab 3 — Truy vết Sự kiện:** Lọc `False Negatives (FN)` để kiểm tra nguyên nhân "
                "các ca tấn công bị luật bỏ sót; đối chiếu rạch ròi giữa **Dự đoán** và **Nhãn thực tế**.\n"
                "5. **Tab 4 — Phương pháp & Đề xuất:** Xem tóm tắt kết quả thực nghiệm và khuyến nghị cải tiến."
            )
    with diag_col:
        with st.expander("Chi tiết kỹ thuật Pipeline (Diagnostics)", expanded=False):
            diag_rows = [
                {
                    "Thành phần": mod.name,
                    "Mã trạng thái": mod.status,
                    "Tóm tắt": mod.message,
                    "Chi tiết kỹ thuật": _clean_diagnostic_text(mod.detail),
                }
                for mod in statuses
            ]
            st.dataframe(pd.DataFrame(diag_rows), hide_index=True, use_container_width=True)


def _render_overview_kpis(state: DashboardState) -> None:
    """Câu hỏi 1 (Bao quát): Hiển thị 5 thẻ KPI chính trên cùng dòng."""
    summary = state.dataset_summary
    if summary is None:
        return

    st.subheader("Câu hỏi 1 — Tổng quan quy mô dữ liệu và mức độ phát hiện (KPIs)")
    col_train, col_test, col_actual, col_sig, col_anom = st.columns(5)

    with col_train:
        st.metric("Tổng bản ghi Train", f"{summary.train_rows:,}")
        st.caption(
            f"Normal (`X_train_normal`): {summary.train_normal_rows:,} | Attack: {summary.train_attack_rows:,}"
        )

    with col_test:
        st.metric("Tổng bản ghi Test", f"{summary.test_rows:,}")
        normal_rate = (
            (summary.test_normal_rows / summary.test_rows * 100.0)
            if summary.test_rows > 0
            else 0.0
        )
        st.caption(f"Normal thực tế: {summary.test_normal_rows:,} ({normal_rate:.1f}%)")

    with col_actual:
        st.metric("Attack thực tế (Test)", f"{summary.test_attack_rows:,}")
        st.caption(f"Tỉ lệ tấn công thực: {summary.test_attack_rate * 100.0:.1f}% tập Test")

    with col_sig:
        if state.signature_metrics is not None:
            sig = state.signature_metrics
            st.metric("Signature gắn cờ", f"{sig.predicted_attack_count:,}")
            st.caption(f"Tỉ lệ gắn cờ: {sig.predicted_attack_rate * 100.0:.1f}% tập Test")
        else:
            st.metric("Signature gắn cờ", "Không khả dụng")
            st.caption(state.signature_status.message)

    with col_anom:
        if state.anomaly_metrics is not None:
            anom = state.anomaly_metrics
            st.metric("Anomaly gắn cờ", f"{anom.predicted_attack_count:,}")
            st.caption(f"Tỉ lệ gắn cờ: {anom.predicted_attack_rate * 100.0:.1f}% tập Test")
        else:
            label = (
                "Lỗi module"
                if state.anomaly_status.status == STATUS_FAILED
                else "Chưa khả dụng (Pending)"
            )
            st.metric("Anomaly gắn cờ", label)
            st.caption(state.anomaly_status.message)


def _render_dataset_profile_tab(state: DashboardState) -> None:
    """Tab 1: Khám phá dữ liệu, cơ cấu kịch bản, phân phối (Boxplot/Histogram), quan hệ và tương quan."""
    summary = state.dataset_summary
    assert summary is not None
    assert state.X_test is not None
    assert state.results_df is not None
    results_df = state.results_df

    # --- Câu hỏi 2: Cấu trúc chia tập Train/Test ---
    st.subheader("Câu hỏi 2 — Tập Train và Test có giữ cân bằng tỉ lệ nhãn không?")
    st.caption(
        "Nguyên tắc bảo vệ dữ liệu: Các bộ phát hiện chỉ nhận 4 đặc trưng hành vi dạng số "
        "(`X_train_normal` hoặc `X_test`); cột `label` và `attack_type` chỉ dùng để đối chiếu sau suy luận."
    )

    train_attack_rate = (
        f"{(summary.train_attack_rows / summary.train_rows * 100.0):.1f}%"
        if summary.train_rows > 0
        else "0.0%"
    )
    split_rows = [
        {
            "Phân tập (Split)": "Tập Train đầy đủ (`train.csv`)",
            "Tổng bản ghi": f"{summary.train_rows:,}",
            "Normal (0)": f"{summary.train_normal_rows:,}",
            "Attack (1)": f"{summary.train_attack_rows:,}",
            "Tỉ lệ Attack": train_attack_rate,
            "Vai trò trong Pipeline": "Nguồn chia tập huấn luyện gốc (70%)",
        },
        {
            "Phân tập (Split)": "Tập con Train Normal (`X_train_normal`)",
            "Tổng bản ghi": f"{summary.train_normal_rows:,}",
            "Normal (0)": f"{summary.train_normal_rows:,}",
            "Attack (1)": "0",
            "Tỉ lệ Attack": "0.0%",
            "Vai trò trong Pipeline": "Đầu vào huấn luyện không giám sát cho Anomaly Detector",
        },
        {
            "Phân tập (Split)": "Tập Test (`test.csv`)",
            "Tổng bản ghi": f"{summary.test_rows:,}",
            "Normal (0)": f"{summary.test_normal_rows:,}",
            "Attack (1)": f"{summary.test_attack_rows:,}",
            "Tỉ lệ Attack": f"{summary.test_attack_rate * 100.0:.1f}%",
            "Vai trò trong Pipeline": "Chuẩn đánh giá công bằng chung cho mọi detector (30%)",
        },
    ]
    st.dataframe(pd.DataFrame(split_rows), hide_index=True, use_container_width=True)

    col_left, col_right = st.columns(2)
    with col_left:
        _render_figure(
            plot_split_overview(
                train_normal=summary.train_normal_rows,
                train_attack=summary.train_attack_rows,
                test_normal=summary.test_normal_rows,
                test_attack=summary.test_attack_rows,
            )
        )
    with col_right:
        _render_figure(
            plot_test_class_distribution(
                normal_count=summary.test_normal_rows,
                attack_count=summary.test_attack_rows,
            )
        )

    st.info(
        f"**Insight (Câu hỏi 2):** Tỉ lệ tấn công giữ nguyên **{train_attack_rate}** ở Train "
        f"({summary.train_attack_rows:,}/{summary.train_rows:,}) và **{summary.test_attack_rate * 100.0:.1f}%** "
        f"ở Test ({summary.test_attack_rows:,}/{summary.test_rows:,}), đảm bảo phân bố không bị lệch khi đánh giá."
    )

    # --- Câu hỏi 3: Cơ cấu kịch bản tấn công ---
    st.subheader(f"Câu hỏi 3 — Cơ cấu các kịch bản tấn công trên Tập Test (n={summary.test_rows:,})")
    _render_figure(plot_attack_type_distribution(summary.test_attack_type_counts))

    # --- Câu hỏi 6: Phân phối đặc trưng (Boxplot theo nhóm & Histogram) ---
    st.subheader("Câu hỏi 6 — Phân phối 4 đặc trưng hành vi khác biệt thế nào giữa các kịch bản?")
    dist_view = st.radio(
        "Chọn góc nhìn phân phối đặc trưng (áp dụng bài học Chương 2 & 3):",
        options=[
            "Boxplot theo kịch bản (Q1–Q3, Trung vị & Ngoại lệ 1,5×IQR)",
            "Histogram so sánh Normal vs Attack",
            "Hiển thị cả hai biểu đồ",
        ],
        index=0,
        horizontal=True,
    )
    if dist_view.startswith("Boxplot"):
        _render_figure(plot_feature_boxplots_by_attack_type(results_df))
    elif dist_view.startswith("Histogram"):
        _render_figure(plot_feature_distributions(results_df))
    else:
        _render_figure(plot_feature_boxplots_by_attack_type(results_df))
        _render_figure(plot_feature_distributions(results_df))

    med_by_type = results_df.groupby("actual_attack_type")[list(FEATURE_COLUMNS)].median()
    if {"Normal", "Brute Force", "Password Spraying", "Abnormal Login Behavior"}.issubset(
        set(med_by_type.index)
    ):
        st.info(
            "**Insight (Câu hỏi 6 — Dựa trên trung vị Tập Test):** "
            f"`Brute Force` nổi bật với trung vị `failed_attempts = {med_by_type.loc['Brute Force', 'failed_attempts']:.0f}`; "
            f"`Password Spraying` nổi bật ở `unique_accounts = {med_by_type.loc['Password Spraying', 'unique_accounts']:.0f}`; "
            f"trong khi `Abnormal Login Behavior` có `failed_attempts` trung vị chỉ **{med_by_type.loc['Abnormal Login Behavior', 'failed_attempts']:.0f}** "
            f"nhưng `successful_attempts` trung vị tới **{med_by_type.loc['Abnormal Login Behavior', 'successful_attempts']:.0f}** "
            f"(so với Normal: trung vị `total_attempts = {med_by_type.loc['Normal', 'total_attempts']:.0f}`, `failed = {med_by_type.loc['Normal', 'failed_attempts']:.0f}`)."
        )

    # --- Câu hỏi 7 & 8: Quan hệ hai biến (Scatter) và Ma trận tương quan (Heatmap) ---
    st.subheader("Câu hỏi 7 & 8 — Quan hệ giữa các đặc trưng và mức độ tương quan với nhãn Attack")
    corr_df = compute_test_correlation_matrix(results_df)
    sc_col, hm_col = st.columns([1.15, 0.85])
    with sc_col:
        _render_figure(plot_behavior_scatter(results_df))
    with hm_col:
        _render_figure(plot_correlation_heatmap(corr_df))

    if "actual_label" in corr_df.columns:
        r_total = float(corr_df.loc["total_attempts", "actual_label"])
        r_failed = float(corr_df.loc["failed_attempts", "actual_label"])
        r_acc = float(corr_df.loc["unique_accounts", "actual_label"])
        r_succ = float(corr_df.loc["successful_attempts", "actual_label"])
        r_pair = float(corr_df.loc["total_attempts", "failed_attempts"])
        st.info(
            f"**Insight (Câu hỏi 7 & 8):** Trên tập Test (`n={summary.test_rows:,}`), "
            f"`total_attempts` có tương quan tuyến tính thuận cao nhất với nhãn thực tế (`r = {r_total:+.3f}`), "
            f"tiếp theo là `failed_attempts` (`r = {r_failed:+.3f}`), `unique_accounts` (`r = {r_acc:+.3f}`) "
            f"và `successful_attempts` (`r = {r_succ:+.3f}`). Lưu ý đa cộng tuyến mạnh giữa "
            f"`total_attempts` và `failed_attempts` (`r = {r_pair:+.3f}`), vùng chồng lấp giữa `Normal` và `Abnormal Login Behavior`, "
            "và hệ số tương quan Pearson chỉ mô tả liên hệ tuyến tính (không đồng nghĩa nhân quả hay hiệu năng mô hình)."
        )

    st.subheader(f"Bảng thống kê mô tả 4 đặc trưng — Tập Test (n={summary.test_rows:,})")
    st.caption("Tính trực tiếp trên `X_test` (chỉ gồm 4 biến đầu vào dạng số, không chứa nhãn).")
    desc_df = state.X_test[list(FEATURE_COLUMNS)].describe().T.reset_index()
    desc_df = desc_df.rename(
        columns={
            "index": "Đặc trưng (Feature)",
            "count": "Số mẫu",
            "mean": "Trung bình",
            "std": "Độ lệch chuẩn",
            "min": "Nhỏ nhất",
            "25%": "Q1 (25%)",
            "50%": "Trung vị (50%)",
            "75%": "Q3 (75%)",
            "max": "Lớn nhất",
        }
    )
    numeric_cols = [c for c in desc_df.columns if c != "Đặc trưng (Feature)"]
    desc_df[numeric_cols] = desc_df[numeric_cols].round(2)
    st.dataframe(desc_df, hide_index=True, use_container_width=True)


def _format_detector_metrics_row(
    detector_name: str,
    metrics: DetectionMetrics | None,
    status_obj: ModuleStatus,
) -> dict[str, str]:
    """Định dạng một dòng cho bảng so sánh chỉ số các detector (không biến PENDING thành 0)."""
    if metrics is not None:
        return {
            "Bộ phát hiện": metrics.detector_name,
            "Trạng thái": status_obj.status,
            "Accuracy": f"{metrics.accuracy:.4f}",
            "Precision": f"{metrics.precision:.4f}",
            "Recall": f"{metrics.recall:.4f}",
            "F1-score": f"{metrics.f1_score:.4f}",
            "TP": f"{metrics.tp:,}",
            "FP": f"{metrics.fp:,}",
            "FN": f"{metrics.fn:,}",
            "TN": f"{metrics.tn:,}",
            "Số ca gắn cờ": f"{metrics.predicted_attack_count:,}",
        }

    placeholder = "Lỗi / N/A" if status_obj.status == STATUS_FAILED else "Chờ tích hợp / N/A"
    return {
        "Bộ phát hiện": detector_name,
        "Trạng thái": status_obj.status,
        "Accuracy": placeholder,
        "Precision": placeholder,
        "Recall": placeholder,
        "F1-score": placeholder,
        "TP": placeholder,
        "FP": placeholder,
        "FN": placeholder,
        "TN": placeholder,
        "Số ca gắn cờ": placeholder,
    }


def _render_detection_comparison_tab(state: DashboardState) -> None:
    """Tab 2: So sánh hiệu năng, Ma trận nhầm lẫn và Phân tích theo luật/loại tấn công."""
    assert state.results_df is not None
    assert state.dataset_summary is not None

    st.subheader("Cấu hình Đánh giá Công bằng")
    st.markdown(
        f"- **Quy ước lớp:** Lớp dương (Positive) = `Attack (1)` | Lớp âm (Negative) = `Normal (0)`\n"
        f"- **Tập đánh giá chung:** `X_test` & `y_test` (`n={state.dataset_summary.test_rows:,}` dòng, giữ nguyên thứ tự gốc)\n"
        f"- **Nguồn tính chỉ số:** {state.evaluation_status.message}"
    )

    with st.expander("Hướng dẫn đọc các chỉ số & Ma trận nhầm lẫn (Confusion Matrix)", expanded=False):
        st.markdown(
            "- **Accuracy (Độ chính xác tổng thể):** `(TP + TN) / Tổng` — tỉ lệ bản ghi phân loại đúng trên toàn tập Test.\n"
            "- **Precision (Độ chính xác cảnh báo):** `TP / (TP + FP)` — trong các ca bị gắn cờ Attack, bao nhiêu % thực sự là tấn công (đo mức độ tránh báo động giả).\n"
            "- **Recall (Độ phủ / Tỉ lệ phát hiện):** `TP / (TP + FN)` — trong toàn bộ ca Attack thực tế, mô hình bắt được bao nhiêu %.\n"
            "- **F1-score:** Trung bình điều hòa giữa Precision và Recall.\n"
            "- **Cách đọc Ma trận nhầm lẫn:** Trục dọc = **Nhãn Thực tế (Actual)**; Trục ngang = **Nhãn Dự đoán (Predicted)**. "
            "Ô `FP` (góc trên phải) là **cảnh báo giả**; ô `FN` (góc dưới trái) là **tấn công bị bỏ sót**."
        )

    st.subheader("Câu hỏi 4 — Hiệu năng & Ma trận nhầm lẫn của các bộ phát hiện")
    comparison_rows = [
        _format_detector_metrics_row(
            "Signature Detector", state.signature_metrics, state.signature_status
        ),
        _format_detector_metrics_row(
            "Anomaly Detector (Isolation Forest)", state.anomaly_metrics, state.anomaly_status
        ),
    ]
    st.dataframe(pd.DataFrame(comparison_rows), hide_index=True, use_container_width=True)

    if state.anomaly_metrics is None:
        if state.anomaly_status.status == STATUS_FAILED:
            st.error(
                f"Anomaly Detector gặp lỗi: {state.anomaly_status.message} "
                f"({_clean_diagnostic_text(state.anomaly_status.detail)})"
            )
        else:
            st.info(
                f"**Anomaly Detector (`{state.anomaly_status.status}`):** {state.anomaly_status.message}. "
                f"{_clean_diagnostic_text(state.anomaly_status.detail)} "
                "Dashboard không giả lập số liệu hay vẽ biểu đồ so sánh 2 mô hình khi chưa đạt tương thích hợp đồng."
            )

    available_metrics = [
        m for m in (state.signature_metrics, state.anomaly_metrics) if m is not None
    ]

    if len(available_metrics) == 2:
        _render_figure(plot_metrics_comparison(available_metrics))
        cm_cols = st.columns(2)
        for col, m in zip(cm_cols, available_metrics):
            with col:
                _render_figure(plot_confusion_matrix(m.confusion_matrix, m.detector_name))
    elif len(available_metrics) == 1:
        m = available_metrics[0]
        m_col, cm_col = st.columns([1.05, 0.95])
        with m_col:
            _render_figure(plot_single_detector_metrics(m))
        with cm_col:
            _render_figure(plot_confusion_matrix(m.confusion_matrix, m.detector_name))

        st.info(
            f"**Insight (Câu hỏi 4):** `{m.detector_name}` đạt **Precision = {m.precision:.4f}** "
            f"(**{m.fp:,} cảnh báo giả FP**), chứng tỏ các luật cực kỳ chặt và đáng tin khi phát cảnh báo. "
            f"Tuy nhiên **Recall = {m.recall:.4f}** cho thấy vẫn còn **{m.fn:,}/{m.actual_attack_count:,} "
            f"ca tấn công bị bỏ sót (FN = {m.fn / m.actual_attack_count * 100.0:.1f}%)**."
        )
    else:
        st.warning("Chưa có bộ phát hiện nào sẵn sàng để vẽ biểu đồ chỉ số và ma trận nhầm lẫn.")

    st.subheader("Câu hỏi 5 — Luật nào kích hoạt nhiều nhất & Kịch bản nào bị bỏ sót nhiều nhất?")
    r_col, b_col = st.columns(2)
    with r_col:
        if "signature_reason" in state.results_df.columns:
            _render_figure(plot_signature_reason_distribution(state.results_df))
        else:
            st.warning("Không có dữ liệu `signature_reason` vì Signature Detector chưa chạy.")

    breakdown_df = compute_attack_type_breakdown(state.results_df)
    with b_col:
        if "signature_prediction" in state.results_df.columns:
            _render_figure(plot_attack_type_detection_breakdown(breakdown_df))

    formatted_breakdown = breakdown_df.rename(
        columns={
            "actual_attack_type": "Kịch bản thực tế (actual_attack_type)",
            "total_records": "Tổng bản ghi Test",
            "signature_flagged_count": "Số ca Signature gắn cờ",
            "signature_flagged_rate_pct": "Tỉ lệ gắn cờ (%)",
        }
    )
    st.dataframe(formatted_breakdown, hide_index=True, use_container_width=True)

    if "signature_flagged_rate_pct" in breakdown_df.columns:
        atk_only = breakdown_df.loc[breakdown_df["actual_attack_type"] != "Normal"]
        normal_only = breakdown_df.loc[breakdown_df["actual_attack_type"] == "Normal"]
        normal_fp_rate = (
            float(normal_only["signature_flagged_rate_pct"].iloc[0])
            if not normal_only.empty
            else 0.0
        )
        if not atk_only.empty:
            weakest = atk_only.sort_values("signature_flagged_rate_pct", ascending=True).iloc[0]
            missed_n = int(weakest["total_records"]) - int(weakest["signature_flagged_count"])
            st.warning(
                f"**Insight & Điểm nghẽn (Câu hỏi 5 — Chỉ riêng Signature Detector):** "
                f"Trên nhóm `Normal`, tỉ lệ gắn cờ là **{normal_fp_rate:.2f}%** (tỉ lệ cảnh báo giả / FPR). "
                f"Trên các kịch bản tấn công (tỉ lệ gắn cờ tương ứng Recall theo kịch bản), nhóm "
                f"**`{weakest['actual_attack_type']}`** đạt thấp nhất với "
                f"**{weakest['signature_flagged_rate_pct']:.2f}%** "
                f"(bỏ sót **{missed_n:,}/{int(weakest['total_records']):,}** ca). "
                "Hiện chưa thể kết luận so sánh hai thuật toán vì Anomaly Detector đang ở trạng thái Pending."
            )


def _render_events_explorer_tab(state: DashboardState) -> None:
    """Tab 3: Truy vết chi tiết các sự kiện đáng ngờ và phân tích lỗi FN/FP (Câu hỏi 9)."""
    assert state.results_df is not None
    results_df = state.results_df

    st.subheader("Câu hỏi 9 — Truy vết chi tiết sự kiện đáng ngờ & các ca bị bỏ sót (FN)")
    st.info(
        "**Phân biệt rõ Dự đoán và Thực tế:** Cột `signature_prediction` và `signature_reason` "
        "(cùng `anomaly_prediction` / `anomaly_score` khi có) là **kết quả suy luận từ mô hình** trên `X_test`. "
        "Cột `actual_label`, `actual_attack_type` và `signature_outcome` (`TP/FP/FN/TN`) là **dữ liệu đối chiếu ground truth** sau dự đoán."
    )

    # Khối Top 10 ca cần chú ý (riêng Signature Detector FN có tổng số lần thử cao nhất)
    if "signature_outcome" in results_df.columns:
        fn_df = results_df.loc[results_df["signature_outcome"] == "FN"].sort_values(
            by=["total_attempts", "failed_attempts"], ascending=False, kind="mergesort"
        )
        with st.expander(
            f"Xem nhanh Top 10 ca tấn công Signature Detector bỏ sót (Signature FN = {len(fn_df):,})",
            expanded=False,
        ):
            if fn_df.empty:
                st.success("Signature Detector không bỏ sót ca tấn công nào (Signature FN = 0).")
            else:
                top_fn_cols = [c for c in _EXPLORER_COLUMN_ORDER if c in fn_df.columns]
                st.caption(
                    "Các bản ghi trên do **Signature Detector** dự đoán `0` (`Normal login behavior`) "
                    "nhưng nhãn thực tế (`actual_label`) là `1` (Attack). Cột `signature_outcome` phản ánh riêng kết quả của Signature Detector."
                )
                st.dataframe(
                    fn_df[top_fn_cols].head(10),
                    hide_index=True,
                    use_container_width=True,
                    column_config=_EXPLORER_COLUMN_CONFIG,
                )

    flagged_label = (
        "Sự kiện bị gắn cờ Attack (Các detector sẵn sàng)"
        if state.anomaly_metrics is not None
        else "Sự kiện bị gắn cờ Attack (Signature)"
    )
    view_modes = [
        flagged_label,
        "Tất cả sự kiện Test",
        "Signature: Phát hiện đúng (TP)",
        "Signature: Cảnh báo giả (FP)",
        "Signature: Bỏ sót tấn công (FN)",
        "Signature: Bình thường đúng (TN)",
    ]
    reason_options = (
        sorted(results_df["signature_reason"].dropna().astype(str).unique().tolist())
        if "signature_reason" in results_df.columns
        else []
    )
    label_options = sorted(results_df["actual_label"].dropna().astype(int).unique().tolist())
    attack_type_options = sorted(
        results_df["actual_attack_type"].dropna().astype(str).unique().tolist()
    )

    f_col1, f_col2, f_col3, f_col4 = st.columns(4)
    with f_col1:
        view_mode = st.selectbox("Chế độ lọc (View Mode)", options=view_modes, index=0)
    with f_col2:
        selected_reasons = st.multiselect(
            "Lọc theo Lý do Signature",
            options=reason_options,
            default=[],
            disabled=not bool(reason_options),
            placeholder="Tất cả lý do",
        )
    with f_col3:
        selected_labels = st.multiselect(
            "Lọc theo Nhãn thực tế",
            options=label_options,
            default=[],
            format_func=lambda val: f"{val} = {LABEL_NAMES.get(val, str(val))}",
            placeholder="Tất cả nhãn",
        )
    with f_col4:
        selected_attack_types = st.multiselect(
            "Lọc theo Kịch bản thực tế",
            options=attack_type_options,
            default=[],
            placeholder="Tất cả kịch bản",
        )

    s_col1, s_col2, s_col3 = st.columns([2, 1, 1])
    sort_candidates = [
        col
        for col in ("row_id", "total_attempts", "failed_attempts", "unique_accounts")
        if col in results_df.columns
    ]
    with s_col1:
        sort_by = st.selectbox("Sắp xếp theo cột", options=sort_candidates, index=0)
    with s_col2:
        st.write("")
        sort_descending = st.checkbox("Giảm dần", value=False)
    with s_col3:
        max_rows = st.selectbox("Số dòng tối đa", options=[50, 100, 250, 500, "Tất cả"], index=0)

    filtered_df = filter_events(
        results_df,
        view_mode=view_mode,
        signature_reasons=selected_reasons or None,
        actual_labels=selected_labels or None,
        actual_attack_types=selected_attack_types or None,
    )

    if not filtered_df.empty and sort_by in filtered_df.columns:
        filtered_df = filtered_df.sort_values(
            by=sort_by,
            ascending=not sort_descending,
            kind="mergesort",
        )

    total_matching = int(len(filtered_df))
    display_df = (
        filtered_df.copy() if max_rows == "Tất cả" else filtered_df.head(int(max_rows)).copy()
    )

    st.caption(
        f"Đang hiển thị **{len(display_df):,}** / **{total_matching:,}** bản ghi phù hợp "
        f"(Tổng tập Test: {len(results_df):,}). Để trống các ô chọn nhiều để xem toàn bộ."
    )

    if display_df.empty:
        st.info("Không có bản ghi nào khớp với bộ lọc hiện tại (không phải lỗi pipeline).")
    else:
        visible_columns = [col for col in _EXPLORER_COLUMN_ORDER if col in display_df.columns]
        st.dataframe(
            display_df[visible_columns],
            hide_index=True,
            use_container_width=True,
            column_config=_EXPLORER_COLUMN_CONFIG,
        )


def _render_methodology_tab(state: DashboardState) -> None:
    """Tab 4: Tổng kết phương pháp, nguyên tắc trực quan hóa và khuyến nghị hành động tính động (Câu hỏi 10)."""
    st.subheader("Câu hỏi 10 — Tổng kết phương pháp, giới hạn và đề xuất hành động")

    summary = state.dataset_summary
    train_desc = (
        f"`{summary.train_rows:,}` bản ghi Train (`{summary.train_normal_rows:,}` Normal) "
        f"và `{summary.test_rows:,}` bản ghi Test (`{summary.test_attack_rows:,}` Attack)"
        if summary is not None
        else "dữ liệu được nạp từ `modules/data_processor.py`"
    )

    col_data, col_viz = st.columns(2)
    with col_data:
        st.markdown(
            "**1. Phạm vi dữ liệu & Chống rò rỉ nhãn (Target Leakage)**\n"
            "- **Tập dữ liệu:** Synthetic Login Intrusion Dataset v1.0 (`seed = 42`, "
            f"IP ví dụ RFC 5737 `192.0.2.x`), gồm {train_desc}.\n"
            "- **4 đặc trưng đầu vào:** `total_attempts`, `failed_attempts`, `successful_attempts`, `unique_accounts`.\n"
            "- **Bảo toàn thứ tự hàng:** `dashboard/pipeline.py` xác minh khớp độ dài và index giữa `X_test`, `y_test`, "
            "`test_metadata` và đầu ra detector trước khi ghép bảng, tuyệt đối không đưa `label`/`attack_type` vào mô hình."
        )
    with col_viz:
        st.markdown(
            "**2. Nguyên tắc Trực quan hóa dữ liệu áp dụng trong Lab**\n"
            "- **Quy trình & 10 câu hỏi:** Tổ chức theo lộ trình *Bao quát (KPI) → So sánh & Cơ cấu → "
            "Phân phối & Tương quan (Boxplot, Scatter, Heatmap) → Chi tiết (FN/TP) & Đề xuất*.\n"
            "- **5 nguyên tắc thiết kế (Schwabish 2021):** (1) Cho thấy dữ liệu đầy đủ, (2) Giảm nhiễu khung/lưới & bắt đầu trục cột từ 0, "
            "(3) Gắn tiêu đề chủ động + nhãn trực tiếp + chú thích điểm nghẽn, (4) Dùng lưới Small Multiples `2×2` tránh chồng rối, "
            "(5) Bắt đầu từ màu xám (`#9CA3AF`), chỉ nhấn Teal (`#008689`) và Đỏ (`#DC2626`) có chủ đích kèm hatch/marker."
        )

    st.subheader("Hai hướng tiếp cận phát hiện & Trạng thái hiện tại")
    col_sig, col_anom = st.columns(2)
    with col_sig:
        st.markdown(
            "**Phát hiện dựa trên Luật — Signature (`modules/signature_detector.py`)**\n"
            "- Phụ trách: Nguyễn Quốc Tuấn (tích hợp nguyên trạng qua `detect_intrusions()`).\n"
            "- Áp dụng bộ luật tường minh trên 4 đặc trưng hành vi đăng nhập.\n"
            f"- Trạng thái hiện tại: `{state.signature_status.status}` — {state.signature_status.message}"
        )
    with col_anom:
        st.markdown(
            "**Phát hiện Bất thường — Isolation Forest (`modules/anomaly_detector.py`)**\n"
            "- Phụ trách: Ngọc Sang.\n"
            "- Thiết kế theo hợp đồng để huấn luyện không giám sát trên tập bình thường `X_train_normal` (`y_train == 0`) "
            "và dự đoán trên cùng `X_test`.\n"
            f"- Trạng thái hiện tại: `{state.anomaly_status.status}` — {state.anomaly_status.message}\n"
            f"- Ghi chú tích hợp: {_clean_diagnostic_text(state.anomaly_status.detail)}"
        )

    # Tính động phát hiện thực tế và đề xuất từ DashboardState / results_df
    sig_gap_text = "Hiện chưa có kết quả Signature Detector để định lượng số ca bỏ sót."
    if state.signature_metrics is not None and state.results_df is not None:
        m = state.signature_metrics
        breakdown_df = compute_attack_type_breakdown(state.results_df)
        atk_only = breakdown_df.loc[breakdown_df["actual_attack_type"] != "Normal"]
        weakest_note = ""
        if not atk_only.empty:
            weakest = atk_only.sort_values("signature_flagged_rate_pct", ascending=True).iloc[0]
            missed_w = int(weakest["total_records"]) - int(weakest["signature_flagged_count"])
            weakest_note = (
                f", trong đó nhóm `{weakest['actual_attack_type']}` bị bỏ sót "
                f"`{missed_w:,}/{int(weakest['total_records']):,}` ca "
                f"(tỉ lệ bắt `{weakest['signature_flagged_rate_pct']:.2f}%`)"
            )
        sig_gap_text = (
            f"Signature Detector đạt Precision `{m.precision:.4f}` (`{m.fp:,}` FP) nhưng bỏ sót "
            f"`{m.fn:,}/{m.actual_attack_count:,}` ca Attack (Recall `{m.recall:.4f}`){weakest_note}."
        )

    comparison_conclusion = (
        "Do **Anomaly Detector** đang ở trạng thái `PENDING`, hiện **chưa có cơ sở thực nghiệm để kết luận mô hình nào tốt hơn**."
        if state.anomaly_metrics is None
        else "Cả hai mô hình đã được đánh giá trên cùng `X_test` và `y_test`."
    )

    st.subheader("Giới hạn thực nghiệm & Đề xuất tiếp theo cho Nhóm 07")
    st.markdown(
        f"- **Kết luận hiện tại:** {sig_gap_text} {comparison_conclusion}\n"
        f"- **Trạng thái Evaluation (`{state.evaluation_status.status}`):** {state.evaluation_status.message} "
        f"({_clean_diagnostic_text(state.evaluation_status.detail)})\n"
        "- **Giới hạn dữ liệu tổng hợp:** Số liệu phát sinh theo quy luật mô phỏng cố định, chưa phản ánh "
        "tính mùa vụ thực tế, người dùng dùng chung IP NAT/Proxy hay chiến thuật né tránh tinh vi.\n"
        "- **Đề xuất 1 (Thống nhất hợp đồng Anomaly Detector):** Ngọc Sang và trưởng nhóm Nguyễn Quốc Tuấn thống nhất "
        "đường dẫn module, 4 feature đầu vào (`FEATURE_COLUMNS`) và định dạng `anomaly_prediction` (`0/1`) + `anomaly_score` "
        "theo `docs/API_CONTRACT.md` để bù khoảng trống Recall.\n"
        "- **Đề xuất 2 (Chuẩn hóa đánh giá dùng chung):** Triển khai API công khai tại `evaluation/evaluation.py` và đấu nối thay thế adapter phía Dashboard.\n"
        "- **Đề xuất 3 (Khắc phục rủi ro cài đặt):** Chuyển mã hóa `requirements.txt` từ UTF-16 LE BOM về UTF-8 ở phạm vi quản lý chung để tránh lỗi `pip install` đa nền tảng."
    )


def main() -> None:
    """Điểm khởi chạy chính của ứng dụng Streamlit Dashboard."""
    _render_header()
    state = _get_dashboard_state()
    _render_pipeline_status_strip(state)

    if state.data_status.status == STATUS_FAILED or state.results_df is None:
        st.error(
            f"**Pipeline tạm dừng — Không thể nạp dữ liệu hợp lệ:** {state.data_status.message}\n\n"
            f"Chi tiết: {_clean_diagnostic_text(state.data_status.detail)}"
        )
        st.stop()

    _render_overview_kpis(state)

    tab_profile, tab_metrics, tab_explorer, tab_methodology = st.tabs(
        [
            "1. Khám phá Dữ liệu (EDA)",
            "2. Đánh giá & So sánh Mô hình",
            "3. Truy vết Sự kiện (Explorer)",
            "4. Phương pháp & Kết luận Lab",
        ]
    )

    with tab_profile:
        _render_dataset_profile_tab(state)

    with tab_metrics:
        _render_detection_comparison_tab(state)

    with tab_explorer:
        _render_events_explorer_tab(state)

    with tab_methodology:
        _render_methodology_tab(state)


if __name__ == "__main__":
    main()
