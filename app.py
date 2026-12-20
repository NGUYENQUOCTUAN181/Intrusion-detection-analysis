"""
Dashboard tương tác phục vụ Đề tài 7: So sánh Phát hiện dựa trên Dấu hiệu (Signature)
và Phát hiện Bất thường (Anomaly) trên dữ liệu xác thực đăng nhập.

Chạy ứng dụng:
    streamlit run app.py
"""

from __future__ import annotations

import html
import importlib
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard.charts import (
    plot_anomaly_score_distribution,
    plot_attack_type_detection_breakdown,
    plot_attack_type_distribution,
    plot_behavior_scatter,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_disagreement_summary,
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
    STATUS_FAILED,
    STATUS_PENDING,
    STATUS_READY,
    DashboardState,
    DetectionMetrics,
    ModuleStatus,
    compute_agreement_matrix,
    compute_attack_type_breakdown,
    compute_data_audit_summary,
    compute_disagreement_summary,
    compute_hybrid_or_metrics,
    compute_signature_rule_overlap_count,
    compute_test_correlation_matrix,
    filter_events,
    run_dashboard_pipeline,
)


st.set_page_config(
    page_title="Đề tài 7: So sánh Signature vs Anomaly IDS",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _inject_custom_css() -> None:
    """Thiết lập hệ thống màu sắc và thẻ thông tin tối ưu khả năng đọc cho Dashboard."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 2.6rem;
            padding-bottom: 2.2rem;
            max-width: 1360px;
        }
        .section-box code {
            background-color: #E2E8F0;
            color: #0F172A;
            padding: 0.1rem 0.35rem;
            border-radius: 4px;
            font-weight: 600;
        }
        .hero-box {
            background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
            border-radius: 12px;
            padding: 1.15rem 1.45rem;
            color: #F8FAFC;
            margin-bottom: 0.9rem;
            border-left: 6px solid #0F766E;
        }
        .hero-title {
            font-size: 1.45rem;
            font-weight: 800;
            margin: 0 0 0.35rem 0;
            color: #FFFFFF;
            letter-spacing: -0.01em;
        }
        .hero-sub {
            font-size: 0.92rem;
            color: #CBD5E1;
            margin: 0;
            line-height: 1.48;
        }
        .status-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.72rem 0.9rem;
            min-height: 108px;
        }
        .status-header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.5rem;
            margin-bottom: 0.32rem;
        }
        .status-name {
            font-weight: 700;
            font-size: 0.92rem;
            color: #0F172A;
        }
        .status-pill {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.14rem 0.55rem;
            border-radius: 999px;
            letter-spacing: 0.03em;
        }
        .pill-ready { background-color: #CCFBF1; color: #115E59; border: 1px solid #99F6E4; }
        .pill-pending { background-color: #FEF3C7; color: #92400E; border: 1px solid #FDE68A; }
        .pill-failed { background-color: #FEE2E2; color: #991B1B; border: 1px solid #FECACA; }
        .status-msg {
            font-size: 0.82rem;
            color: #1E293B;
            font-weight: 600;
            margin-bottom: 0.2rem;
        }
        .status-detail {
            font-size: 0.81rem;
            color: #475569;
            line-height: 1.38;
        }
        .kpi-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #0F766E;
            border-radius: 10px;
            padding: 0.72rem 0.9rem;
            min-height: 102px;
        }
        .kpi-card-warn {
            border-top-color: #D97706;
        }
        .kpi-card-alert {
            border-top-color: #DC2626;
        }
        .kpi-label {
            font-size: 0.78rem;
            font-weight: 700;
            color: #475569;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.2rem;
        }
        .kpi-value {
            font-size: 1.36rem;
            font-weight: 800;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 0.22rem;
        }
        .kpi-sub {
            font-size: 0.81rem;
            color: #475569;
            line-height: 1.32;
        }
        .section-box {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-left: 4px solid #0F766E;
            border-radius: 8px;
            padding: 0.78rem 1rem;
            margin-bottom: 0.85rem;
            font-size: 0.9rem;
            color: #1E293B;
            line-height: 1.5;
        }
        @media (max-width: 1120px) {
            div[data-testid="stHorizontalBlock"] {
                flex-wrap: wrap !important;
            }
            div[data-testid="stHorizontalBlock"] > div[data-testid="column"] {
                min-width: 220px !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Đang thực thi pipeline Data -> Signature -> Anomaly -> Evaluation...")
def _load_cached_pipeline() -> DashboardState:
    """Chạy pipeline đầy đủ và cache kết quả trong phiên để lọc/khám phá tức thì."""
    return run_dashboard_pipeline()


def _render_figure(fig: Any) -> None:
    """Hiển thị Figure Matplotlib và giải phóng bộ nhớ đồ họa ngay sau khi render."""
    if fig is None:
        return
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def _to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Chuyển DataFrame sang CSV UTF-8 có BOM để Excel mở chuẩn tiếng Việt."""
    return df.to_csv(index=False).encode("utf-8-sig")


def _pill_class(status_value: str) -> str:
    if status_value == STATUS_READY:
        return "pill-ready"
    if status_value == STATUS_PENDING:
        return "pill-pending"
    return "pill-failed"


def _render_status_strip(state: DashboardState) -> None:
    """Hiển thị trạng thái tích hợp trực tiếp của cả 4 module theo kiến trúc dự án."""
    statuses: list[ModuleStatus] = [
        state.data_status,
        state.signature_status,
        state.anomaly_status,
        state.evaluation_status,
    ]
    cols = st.columns(4)
    for col, mod in zip(cols, statuses):
        pill_cls = _pill_class(mod.status)
        detail_html = html.escape(mod.detail or "")
        col.markdown(
            f"""
            <div class="status-card">
                <div class="status-header">
                    <span class="status-name">{html.escape(mod.name)}</span>
                    <span class="status-pill {pill_cls}">{html.escape(mod.status)}</span>
                </div>
                <div class="status-msg">{html.escape(mod.message)}</div>
                <div class="status-detail">{detail_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_overview_kpis(state: DashboardState) -> None:
    """Hiển thị 6 thẻ KPI tổng quan tính động từ DashboardState và results_df."""
    summary = state.dataset_summary
    sig = state.signature_metrics
    anom = state.anomaly_metrics
    results_df = state.results_df

    disagree_count = 0
    both_fn_count = 0
    if (
        results_df is not None
        and {"signature_prediction", "anomaly_prediction", "actual_label"}.issubset(results_df.columns)
    ):
        disagree_count = int(
            (results_df["signature_prediction"] != results_df["anomaly_prediction"]).sum()
        )
        both_fn_count = int(
            (
                (results_df["signature_prediction"] == 0)
                & (results_df["anomaly_prediction"] == 0)
                & (results_df["actual_label"] == 1)
            ).sum()
        )

    cols = st.columns(6)

    def _card(col: Any, label: str, value: str, sub: str, variant: str = "") -> None:
        cls = f"kpi-card {variant}".strip()
        col.markdown(
            f"""
            <div class="{cls}">
                <div class="kpi-label">{html.escape(label)}</div>
                <div class="kpi-value">{html.escape(value)}</div>
                <div class="kpi-sub">{html.escape(sub)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if summary is not None:
        _card(
            cols[0],
            "Tập Train",
            f"{summary.train_rows:,}",
            f"Normal: {summary.train_normal_rows:,} (huấn luyện Anomaly) | Attack: {summary.train_attack_rows:,}",
        )
        _card(
            cols[1],
            "Tập Test",
            f"{summary.test_rows:,}",
            f"Normal: {summary.test_normal_rows:,} | Attack: {summary.test_attack_rows:,} ({summary.test_attack_rate * 100:.1f}%)",
        )
    else:
        _card(cols[0], "Tập Train", "N/A", "Chưa nạp dữ liệu", "kpi-card-alert")
        _card(cols[1], "Tập Test", "N/A", "Chưa nạp dữ liệu", "kpi-card-alert")

    if sig is not None:
        _card(
            cols[2],
            "Signature Gắn cờ",
            f"{sig.predicted_attack_count:,} ({sig.predicted_attack_rate * 100:.1f}%)",
            f"Prec {sig.precision:.3f} | Rec {sig.recall:.3f} | FPR {sig.fpr:.3f}",
        )
    else:
        _card(cols[2], "Signature Gắn cờ", "N/A", state.signature_status.status, "kpi-card-warn")

    if anom is not None:
        _card(
            cols[3],
            "Anomaly Gắn cờ",
            f"{anom.predicted_attack_count:,} ({anom.predicted_attack_rate * 100:.1f}%)",
            f"Prec {anom.precision:.3f} | Rec {anom.recall:.3f} | FPR {anom.fpr:.3f}",
            "kpi-card-warn",
        )
    else:
        _card(cols[3], "Anomaly Gắn cờ", "Pending", state.anomaly_status.status, "kpi-card-warn")

    if results_df is not None and {"signature_prediction", "anomaly_prediction"}.issubset(results_df.columns):
        total = max(len(results_df), 1)
        _card(
            cols[4],
            "Ca Bất đồng",
            f"{disagree_count:,} ({disagree_count / total * 100:.2f}%)",
            "Signature != Anomaly trên cùng Tập Test",
            "kpi-card-warn",
        )
        _card(
            cols[5],
            "Bỏ sót kép (FN kép)",
            f"{both_fn_count:,}",
            "Attack lọt qua cả Signature & Anomaly",
            "kpi-card-alert" if both_fn_count > 0 else "",
        )
    else:
        _card(cols[4], "Ca Bất đồng", "Chưa đủ 2 model", "Cần cả Signature và Anomaly", "kpi-card-warn")
        sig_fn = sig.fn if sig is not None else 0
        _card(cols[5], "Signature Bỏ sót (FN)", f"{sig_fn:,}", "Attack thực tế không khớp rule", "kpi-card-alert")


def _build_metrics_comparison_df(
    sig: DetectionMetrics | None,
    anom: DetectionMetrics | None,
) -> pd.DataFrame:
    """Tạo bảng tổng hợp toàn bộ chỉ số định lượng và Confusion Matrix cho các mô hình sẵn sàng."""
    rows: list[dict[str, Any]] = []
    for metrics in (sig, anom):
        if metrics is None:
            continue
        rows.append(
            {
                "Mô hình phát hiện": metrics.detector_name,
                "Accuracy": round(metrics.accuracy, 4),
                "Precision": round(metrics.precision, 4),
                "Recall (TPR)": round(metrics.recall, 4),
                "F1-score": round(metrics.f1_score, 4),
                "FPR (Báo giả)": round(metrics.fpr, 4),
                "FNR (Bỏ sót)": round(metrics.fnr, 4),
                "TNR (Đặc hiệu)": round(metrics.tnr, 4),
                "TP": metrics.tp,
                "FP": metrics.fp,
                "FN": metrics.fn,
                "TN": metrics.tn,
                "Số cảnh báo (Pred=1)": metrics.predicted_attack_count,
                "Tỉ lệ gắn cờ (%)": round(metrics.predicted_attack_rate * 100.0, 2),
                "Nguồn tính toán": metrics.source,
            }
        )
    return pd.DataFrame(rows)


def _render_tab_data_engineering(state: DashboardState) -> None:
    """Tab 1: Quy trình Data Preparation, chống Data Leakage và phân tích Feature Engineering."""
    summary = state.dataset_summary
    results_df = state.results_df
    if summary is None or results_df is None:
        st.error("Không thể hiển thị phân tích dữ liệu vì Data Processor chưa sẵn sàng.")
        return

    st.subheader("1.1 Quy trình Chuẩn bị Dữ liệu (Data Preparation) & Chống Rò rỉ Dữ liệu")
    audit = compute_data_audit_summary(
        state.X_train,
        state.X_test,
        state.y_train,
        state.y_test,
    )
    raw_info = (
        f"<code>data/raw/login_intrusion_dataset.csv</code> ({audit['raw_rows']:,} dòng từ <code>data/generate_dataset.py</code>)"
        if audit.get("raw_exists") and audit.get("raw_rows") is not None
        else "<code>data/raw/login_intrusion_dataset.csv</code>"
    )
    st.markdown(
        f"""
        <div class="section-box">
            Pipeline đọc hai tập đã chia tại <code>data/processed/train.csv</code> và <code>data/processed/test.csv</code> (tái lập phân tầng 70/30 <code>random_state=42</code> từ {raw_info}) qua <code>modules/data_processor.py :: prepare_data()</code>:<br>
            <b>1. Kiểm tra chất lượng & bất biến (chỉ xác thực, không xóa bản ghi):</b> 0 giá trị thiếu/vô hạn/âm, xác thực bất biến
            <code>failed_attempts + successful_attempts == total_attempts</code> và định dạng <code>timestamp</code> trên toàn bộ <code>{summary.train_rows + summary.test_rows:,}</code> sự kiện đăng nhập tổng hợp.
            Kiểm tra trùng lặp: <code>{audit['train_full_duplicates']}</code> bản ghi trùng toàn dòng trong Train, <code>{audit['test_full_duplicates']}</code> trong Test
            (riêng cặp <code>timestamp + source_ip</code> có <code>{audit['train_timestamp_ip_duplicates']}</code> lần trùng trong Train nhưng không dùng làm khóa duy nhất).<br>
            <b>2. Phân tầng Train/Test & chống chồng lấn:</b> Tách <code>{summary.train_rows:,}</code> mẫu Train và
            <code>{summary.test_rows:,}</code> mẫu Test, giữ nguyên tỉ lệ nền <b>{summary.test_attack_rate * 100:.1f}% Attack / {(1 - summary.test_attack_rate) * 100:.1f}% Normal</b>; số bản ghi trùng nội dung giữa Train và Test: <code>{audit['train_test_exact_overlap']}</code>.<br>
            <b>3. Cách ly tập huấn luyện bình thường (<code>X_train_normal</code>):</b> Anomaly Detector (<code>IsolationForest</code>) chỉ fit trên
            <code>{summary.train_normal_rows:,}</code> mẫu <code>label == 0</code> trong Train để học đường cơ sở bình thường (không dùng <code>y_test</code> hay nhãn Attack).<br>
            <b>4. Chống Leakage:</b> Tách hoàn toàn <code>label</code> và metadata (<code>timestamp</code>, <code>source_ip</code>, <code>attack_type</code>) khỏi <code>X_train</code> và <code>X_test</code>; cả hai detector chỉ suy luận trên đúng 4 đặc trưng hành vi.
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "test_ge8_accuracy" in audit and "train_ge8_accuracy" in audit:
        st.warning(
            f"**Lưu ý phạm vi dữ liệu & ranh giới nhãn (*Separability by Construction*):** "
            f"Bộ dữ liệu hiện tại là **dữ liệu sự kiện đăng nhập tổng hợp** (`Synthetic Login Dataset`), "
            f"**không phải file PCAP hay network flow từ Zeek/Suricata** (chưa có nguồn traffic PCAP lab trong repository). "
            f"Do hàm sinh dữ liệu đặt `Normal` trong `total_attempts in [1, 7]` còn mọi kịch bản Attack từ `>= 8`, "
            f"luật đơn giản `total_attempts >= 8` đạt `Accuracy={audit['train_ge8_accuracy']:.4f}` trên Train và "
            f"`Accuracy={audit['test_ge8_accuracy']:.4f}, Precision={audit['test_ge8_precision']:.4f}, Recall={audit['test_ge8_recall']:.4f}, FPR={audit['test_ge8_fpr']:.4f}` trên Test "
            f"(separability by construction — không phải leakage cột nhãn — nên kết quả thực nghiệm mang tính trình diễn cơ chế, không phản ánh độ khó lưu lượng thực tế)."
        )

    col_split, col_class, col_type = st.columns([1.2, 1.0, 1.15])
    with col_split:
        _render_figure(
            plot_split_overview(
                summary.train_normal_rows,
                summary.train_attack_rows,
                summary.test_normal_rows,
                summary.test_attack_rows,
            )
        )
    with col_class:
        _render_figure(
            plot_test_class_distribution(summary.test_normal_rows, summary.test_attack_rows)
        )
    with col_type:
        _render_figure(plot_attack_type_distribution(summary.test_attack_type_counts))

    st.divider()
    st.subheader("1.2 Kỹ thuật Đặc trưng (Feature Engineering) & Phân tích 4 Biến đầu vào")

    feature_catalog = pd.DataFrame(
        [
            {
                "Biến / Đặc trưng": "total_attempts (API Contract)",
                "Ý nghĩa nghiệp vụ (Phiên xác thực)": "Tổng số lượt thử đăng nhập từ cùng source_ip trong phiên/cửa sổ.",
                "Vai trò trong Signature vs Anomaly": "Đo cường độ phiên; phân biệt lưu lượng nhỏ lẻ bình thường với phiên tấn công.",
            },
            {
                "Biến / Đặc trưng": "failed_attempts (API Contract)",
                "Ý nghĩa nghiệp vụ (Phiên xác thực)": "Số lượt đăng nhập thất bại (sai mật khẩu/tài khoản).",
                "Vai trò trong Signature vs Anomaly": "Tín hiệu trực diện nhất của Brute Force (>=10) và đầu vào chính của tỉ lệ lỗi.",
            },
            {
                "Biến / Đặc trưng": "successful_attempts (API Contract)",
                "Ý nghĩa nghiệp vụ (Phiên xác thực)": "Số lượt đăng nhập thành công (bất biến = total - failed).",
                "Vai trò trong Signature vs Anomaly": "Chốt chặn nhận diện Abnormal Login Behavior (>=12 ca thành công dù ít lỗi).",
            },
            {
                "Biến / Đặc trưng": "unique_accounts (API Contract)",
                "Ý nghĩa nghiệp vụ (Phiên xác thực)": "Số lượng tài khoản đích khác nhau bị nhắm tới từ IP nguồn.",
                "Vai trò trong Signature vs Anomaly": "Phân tách Brute Force (1-2 tài khoản) với Password Spraying (>=5 tài khoản).",
            },
            {
                "Biến / Đặc trưng": "failure_rate = failed / max(total, 1) (Rule)",
                "Ý nghĩa nghiệp vụ (Phiên xác thực)": "Tỉ lệ thất bại trong phiên — dẫn xuất nội bộ trong modules/signature_detector.py.",
                "Vai trò trong Signature vs Anomaly": "Ngưỡng cứng Brute Force >= 0.80 và Password Spraying >= 0.60.",
            },
        ]
    )
    st.table(feature_catalog.set_index("Biến / Đặc trưng"))

    rule_overlap_count = compute_signature_rule_overlap_count(results_df)
    st.markdown("**Bộ 3 luật của Signature Detector (`modules/signature_detector.py`) & Thứ tự ưu tiên**")
    signature_rules_table = pd.DataFrame(
        [
            {
                "Luật & Lý do (signature_reason)": "Password Spraying detected (Ưu tiên 1)",
                "Điều kiện kích hoạt": "unique_accounts >= 5 AND failure_rate >= 0.60",
                "Đặc trưng liên quan": "unique_accounts, failed_attempts, total_attempts -> failure_rate",
                "Ý nghĩa & xử lý xung đột": "Phát hiện dò cùng mật khẩu trên nhiều tài khoản; ưu tiên giữ nhãn Password Spraying khi đồng thời chạm ngưỡng Brute Force.",
            },
            {
                "Luật & Lý do (signature_reason)": "Brute Force detected (Ưu tiên 2)",
                "Điều kiện kích hoạt": "failed_attempts >= 10 AND failure_rate >= 0.80 (không khớp Password Spraying)",
                "Đặc trưng liên quan": "failed_attempts, total_attempts -> failure_rate",
                "Ý nghĩa & xử lý xung đột": "Phát hiện thử mật khẩu dồn dập với tỉ lệ thất bại rất cao; tránh ghi đè lên các phiên dò đa tài khoản.",
            },
            {
                "Luật & Lý do (signature_reason)": "Abnormal Login Behavior detected (Ưu tiên 3)",
                "Điều kiện kích hoạt": "total_attempts >= 8 AND successful_attempts >= 12 AND unique_accounts <= 3 (chưa khớp 2 luật trên)",
                "Đặc trưng liên quan": "total_attempts, successful_attempts, unique_accounts",
                "Ý nghĩa & xử lý xung đột": "Phát hiện đăng nhập thành công lặp lại bất thường từ ít tài khoản dù tỉ lệ thất bại thấp.",
            },
        ]
    )
    st.table(signature_rules_table.set_index("Luật & Lý do (signature_reason)"))
    st.caption(
        f"Ghi chú nhất quán: trên Tập Test hiện có {rule_overlap_count:,} bản ghi thỏa đồng thời cả ngưỡng thô "
        "`Brute Force` và `Password Spraying`; thứ tự ưu tiên giữ nhãn `Password Spraying detected` nhất quán cho toàn bộ các ca này."
    )

    view_choice = st.radio(
        "Chọn góc nhìn phân phối 4 đặc trưng trên Tập Test:",
        [
            "Boxplot theo kịch bản thực tế (Nhận diện vùng chồng lấn biên)",
            "Histogram phân phối tần suất (Normal vs Attack)",
        ],
        horizontal=True,
        key="eda_dist_toggle",
    )
    if view_choice.startswith("Boxplot"):
        _render_figure(plot_feature_boxplots_by_attack_type(results_df))
    else:
        _render_figure(plot_feature_distributions(results_df))

    col_stat1, col_stat2 = st.columns([1.0, 1.35])
    with col_stat1:
        st.markdown("**Thống kê mô tả toàn Tập Test (`X_test.describe()`)**")
        desc_df = results_df[list(FEATURE_COLUMNS)].describe().T[
            ["count", "mean", "std", "min", "50%", "max"]
        ].round(2)
        desc_df.columns = ["Số mẫu", "Trung bình", "Độ lệch chuẩn", "Min", "Trung vị (Q2)", "Max"]
        st.dataframe(desc_df, use_container_width=True)

    with col_stat2:
        st.markdown("**Giá trị Trung vị / Khoảng biến thiên (Min–Max) theo `actual_attack_type`**")
        grp_stats = (
            results_df.groupby("actual_attack_type")[list(FEATURE_COLUMNS)]
            .agg(["median", "mean", "max"])
            .round(2)
        )
        grp_stats.columns = [f"{col}_{stat}" for col, stat in grp_stats.columns]
        st.dataframe(grp_stats.reset_index(), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("1.3 Không gian Phân tách Hành vi & Ma trận Tương quan (Correlation)")
    corr_df = compute_test_correlation_matrix(results_df)
    col_sc, col_hm = st.columns([1.15, 1.0])
    with col_sc:
        _render_figure(plot_behavior_scatter(results_df))
    with col_hm:
        _render_figure(plot_correlation_heatmap(corr_df))

    if "actual_label" in corr_df.columns:
        label_corr = corr_df["actual_label"].drop("actual_label").sort_values(ascending=False)
        corr_parts = [f"`{feat}`: r = {val:+.3f}" for feat, val in label_corr.items()]
        st.info(
            "Tương quan Pearson với nhãn tấn công thực tế (`actual_label`) trên Tập Test: "
            + " | ".join(corr_parts)
            + ". Ghi chú: `failed_attempts` có tương quan dương mạnh nhất với tấn công mật khẩu, trong khi `successful_attempts` "
            "cộng hưởng đặc biệt với nhóm `Abnormal Login Behavior`."
        )


def _render_tab_model_comparison(state: DashboardState) -> None:
    """Tab 2: Đánh giá và so sánh chuyên sâu Signature vs Anomaly Detector qua Evaluation."""
    sig = state.signature_metrics
    anom = state.anomaly_metrics
    results_df = state.results_df
    if results_df is None or (sig is None and anom is None):
        st.error("Chưa có đủ kết quả dự đoán từ các detector để đánh giá.")
        return

    st.subheader("2.1 Bảng Chỉ số Đánh giá & Ma trận Nhầm lẫn Chuẩn hóa (`evaluation/evaluation.py`)")
    st.caption(
        f"Trạng thái module Evaluation: [{state.evaluation_status.status}] — {state.evaluation_status.message}"
    )

    metrics_df = _build_metrics_comparison_df(sig, anom)
    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    if sig is not None and anom is not None and {
        "signature_prediction",
        "anomaly_prediction",
        "actual_label",
    }.issubset(results_df.columns):
        try:
            eval_mod = importlib.import_module("evaluation.evaluation")
            compare_fn = getattr(eval_mod, "compare_detectors", None)
            if callable(compare_fn):
                cmp_out = compare_fn(
                    results_df["actual_label"].astype(int),
                    results_df["signature_prediction"].astype(int),
                    results_df["anomaly_prediction"].astype(int),
                )
                with st.expander("Xem bảng gốc từ evaluation/evaluation.py :: compare_detectors()", expanded=False):
                    st.dataframe(cmp_out["comparison"], use_container_width=True, hide_index=True)
        except Exception as exc:
            st.warning(f"Không thể gọi trực tiếp compare_detectors(): {exc}")

    st.divider()
    st.subheader("2.2 Biểu đồ So sánh 5 Chỉ số & Hai Ma trận Nhầm lẫn Song song")
    available_metrics = [m for m in (sig, anom) if m is not None]
    if len(available_metrics) >= 2:
        _render_figure(plot_metrics_comparison(available_metrics))
    else:
        _render_figure(plot_single_detector_metrics(available_metrics[0]))

    cm_cols = st.columns(2)
    with cm_cols[0]:
        if sig is not None:
            _render_figure(plot_confusion_matrix(sig.confusion_matrix, sig.detector_name))
            fp_note = (
                "Không ghi nhận FP trên tập kiểm thử tổng hợp hiện tại (không khẳng định FPR thực tế = 0)."
                if sig.fp == 0
                else f"Ghi nhận {sig.fp:,} FP trên tập kiểm thử."
            )
            st.markdown(
                f"**{sig.detector_name}:** `TP={sig.tp:,}`, `FP={sig.fp:,}` (`FPR={sig.fpr*100:.2f}%`), "
                f"`FN={sig.fn:,}` (`FNR={sig.fnr*100:.2f}%`), `TN={sig.tn:,}`. {fp_note}"
            )
    with cm_cols[1]:
        if anom is not None:
            _render_figure(plot_confusion_matrix(anom.confusion_matrix, anom.detector_name))
            st.markdown(
                f"**{anom.detector_name}:** `TP={anom.tp:,}`, `FP={anom.fp:,}` (`FPR={anom.fpr*100:.2f}%`), "
                f"`FN={anom.fn:,}` (`FNR={anom.fnr*100:.2f}%`), `TN={anom.tn:,}` (cắt đuôi theo `contamination=0.05` trên tập Normal Train)."
            )
        else:
            st.warning(f"Anomaly Detector chưa sẵn sàng: {state.anomaly_status.message}")

    st.divider()
    st.subheader("2.3 Phân phối Điểm Bất thường (`anomaly_score`) & Luật Kích hoạt Signature")
    dist_col1, dist_col2 = st.columns(2)
    with dist_col1:
        _render_figure(plot_anomaly_score_distribution(results_df))
    with dist_col2:
        _render_figure(plot_signature_reason_distribution(results_df))

    st.divider()
    st.subheader("2.4 Phân rã Khả năng Phát hiện theo từng Kịch bản (`actual_attack_type`)")
    breakdown_df = compute_attack_type_breakdown(results_df)
    _render_figure(plot_attack_type_detection_breakdown(breakdown_df))

    rename_map = {
        "actual_attack_type": "Kịch bản thực tế",
        "total_records": "Tổng mẫu",
        "signature_flagged_count": "Signature gắn cờ",
        "signature_flagged_rate_pct": "Tỉ lệ Sig (%)",
        "anomaly_flagged_count": "Anomaly gắn cờ",
        "anomaly_flagged_rate_pct": "Tỉ lệ Anom (%)",
        "both_flagged_count": "Cả hai cùng bắt",
        "either_flagged_count": "Kết hợp OR (Ít nhất 1)",
        "either_flagged_rate_pct": "Tỉ lệ OR (%)",
    }
    st.dataframe(breakdown_df.rename(columns=rename_map), use_container_width=True, hide_index=True)

    # Tóm tắt động phân tích bổ sung Hybrid OR từ kết quả hai detector trên cùng Tập Test
    or_metrics = compute_hybrid_or_metrics(results_df)
    abnormal_row = breakdown_df.loc[breakdown_df["actual_attack_type"] == "Abnormal Login Behavior"]
    if or_metrics is not None:
        ab_txt = ""
        if not abnormal_row.empty and "either_flagged_rate_pct" in abnormal_row.columns:
            row = abnormal_row.iloc[0]
            ab_txt = (
                f" Riêng trên `Abnormal Login Behavior` (n={int(row['total_records']):,}): Signature đạt `{row['signature_flagged_rate_pct']:.2f}%`, "
                f"Anomaly đạt `{row['anomaly_flagged_rate_pct']:.2f}%`, còn tổ hợp OR đạt `{row['either_flagged_rate_pct']:.2f}%` ({int(row['either_flagged_count']):,} ca)."
            )
        st.info(
            f"**Phân tích bổ sung — Tổ hợp Hybrid OR (`Signature == 1 OR Anomaly == 1`, không thay thế hai mô hình gốc):** "
            f"`Precision={or_metrics.precision:.4f}`, `Recall={or_metrics.recall:.4f}`, `F1={or_metrics.f1_score:.4f}`, "
            f"`FPR={or_metrics.fpr:.4f}` (`TN={or_metrics.tn:,}, FP={or_metrics.fp:,}, FN={or_metrics.fn:,}, TP={or_metrics.tp:,}`).{ab_txt} "
            f"**Đánh đổi:** Logic OR kéo Recall tăng lên nhưng vẫn kế thừa toàn bộ {or_metrics.fp:,} báo giả (`FP`) từ Anomaly, "
            "nên không phải phương án luôn tốt hơn khi chi phí xử lý cảnh báo giả trong SOC cao."
        )


def _summarize_case_behavior(case_df: pd.DataFrame, case_label: str) -> str:
    """Sinh giải thích kỹ thuật bằng HTML sạch hoàn toàn dựa trên dữ liệu thực tế của nhóm bất đồng."""
    if case_df.empty:
        return "Không có bản ghi nào thuộc nhóm này trên Tập Test."

    med_tot = float(case_df["total_attempts"].median())
    med_fail = float(case_df["failed_attempts"].median())
    med_succ = float(case_df["successful_attempts"].median())
    med_acc = float(case_df["unique_accounts"].median())
    score_txt = ""
    if "anomaly_score" in case_df.columns:
        score_txt = (
            f" <code>anomaly_score</code> dao động từ <b>{case_df['anomaly_score'].min():+.4f}</b> "
            f"đến <b>{case_df['anomaly_score'].max():+.4f}</b> "
            f"(trung vị <b>{case_df['anomaly_score'].median():+.4f}</b>)."
        )

    types_summary = ", ".join(
        f"{html.escape(str(k))}: {int(v):,}"
        for k, v in case_df["actual_attack_type"].value_counts().items()
    )

    stats_prefix = (
        f"Phân bố kịch bản: <b>{types_summary}</b>. Trung vị đặc trưng: "
        f"<code>total={med_tot:.1f}</code>, <code>failed={med_fail:.1f}</code>, "
        f"<code>successful={med_succ:.1f}</code>, <code>unique_accounts={med_acc:.1f}</code>.{score_txt} "
    )

    if "Bất đồng 1" in case_label:
        return (
            stats_prefix
            + "Các phiên tấn công này có số lần sai mật khẩu hoặc tài khoản nằm sát dưới ngưỡng cứng của "
            "<code>signature_detector.py</code> (ví dụ: Brute Force dưới 10 lỗi hoặc Abnormal Login chưa đủ 12 ca thành công), "
            "khiến Rule bỏ sót (<code>FN</code>). Ngược lại, trong không gian 4 chiều của <code>IsolationForest</code>, "
            "tổ hợp hành vi của chúng tách biệt khỏi vùng dày đặc của <code>X_train_normal</code> nên bị phát hiện đúng (<code>TP</code>)."
        )
    if "Bất đồng 2" in case_label:
        return (
            stats_prefix
            + "Đây là nhóm phiên <code>Abnormal Login Behavior</code> có lượng <code>successful_attempts &gt;= 12</code> "
            "và <code>unique_accounts &lt;= 3</code> nên kích hoạt chuẩn xác <b>Rule 3 của Signature</b> (<code>TP</code>). "
            "Tuy nhiên số lần lỗi thấp khiến điểm số mật độ của Isolation Forest vẫn âm/gần cụm Normal (<code>score &lt;= 0</code>), tạo ra <code>FN</code> cho Anomaly."
        )
    if "Bất đồng 3" in case_label:
        return (
            stats_prefix
            + "Đây đều là phiên <b>Normal thực tế (label=0)</b> nằm ở vùng đuôi của hành vi hợp lệ "
            "(tổng lượt thử hơi cao hơn đa số Normal nhưng vẫn dưới ngưỡng tấn công của Signature). "
            "Signature giữ nguyên trạng thái <code>Normal (TN)</code>, trong khi <code>IsolationForest</code> (với <code>contamination=0.05</code>) "
            "cắt khoảng 5% vùng mật độ thưa nhất thành bất thường, tạo ra cảnh báo giả (<code>FP</code>)."
        )
    return (
        stats_prefix
        + "Các phiên này rơi hoàn toàn vào vùng giao thoa với hành vi Normal (lưu lượng và số tài khoản thấp), "
        "dẫn đến cả luật cứng và Isolation Forest trên 4 đặc trưng hiện tại đều không phân biệt được."
    )


def _render_tab_disagreement_demo(state: DashboardState) -> None:
    """Tab 3: Trình diễn và phân tích >=3 trường hợp Signature và Anomaly cho kết quả khác nhau."""
    results_df = state.results_df
    if results_df is None or not {"signature_prediction", "anomaly_prediction", "agreement_status"}.issubset(
        results_df.columns
    ):
        st.warning("Chưa đủ kết quả từ cả Signature và Anomaly Detector để phân tích bất đồng.")
        return

    st.subheader("3.1 Ma trận Đồng thuận 2x2 & Tổng hợp Các Nhóm Kết quả Đối chiếu")
    col_ag, col_chart = st.columns([0.85, 1.45])
    disagree_summary_df = compute_disagreement_summary(results_df)
    with col_ag:
        st.markdown("**Ma trận đồng thuận (`signature_prediction` vs `anomaly_prediction`)**")
        ag_raw = compute_agreement_matrix(results_df)
        ag_df = ag_raw.copy()
        ag_df.index = pd.Index(
            [
                "Signature = 0 (Normal)"
                if idx == 0
                else ("Signature = 1 (Attack)" if idx == 1 else str(idx))
                for idx in ag_df.index
            ],
            name="Signature \\ Anomaly",
        )
        ag_df.columns = pd.Index(
            [
                "Anomaly = 0 (Normal)"
                if col == 0
                else ("Anomaly = 1 (Attack)" if col == 1 else str(col))
                for col in ag_df.columns
            ]
        )
        st.dataframe(ag_df, use_container_width=True)
        total_n = max(len(results_df), 1)
        total_disagree = int((results_df["signature_prediction"] != results_df["anomaly_prediction"]).sum())
        both_fn = int(
            (
                (results_df["signature_prediction"] == 0)
                & (results_df["anomaly_prediction"] == 0)
                & (results_df["actual_label"] == 1)
            ).sum()
        )
        st.info(
            f"Tổng số ca **hai thuật toán dự đoán trái ngược (bất đồng)**: **{total_disagree:,} / {total_n:,}** "
            f"(**{total_disagree / total_n * 100:.2f}%** Tập Test), chia thành 3 kịch bản bất đồng rõ rệt. "
            f"*(Lưu ý: {both_fn:,} ca cả hai cùng bỏ sót là **bỏ sót kép**, được theo dõi riêng bên cạnh 3 nhóm bất đồng.)*"
        )
    with col_chart:
        _render_figure(plot_disagreement_summary(disagree_summary_df))

    st.divider()
    st.subheader("3.2 Trình diễn Tương tác Tối thiểu 3 Trường hợp Bất đồng (+ Nhóm Bỏ sót kép tách riêng)")

    disagree_modes = [
        "Bất đồng 1: Chỉ Anomaly bắt được (Sig FN, Anom TP)",
        "Bất đồng 2: Chỉ Signature bắt được (Sig TP, Anom FN)",
        "Bất đồng 3: Anomaly báo nhầm trên Normal (Sig TN, Anom FP)",
        "Bỏ sót kép: Cả hai không bắt được (Sig FN, Anom FN)",
    ]
    selected_case = st.selectbox(
        "Chọn nhóm đối chiếu cần phân tích (3 nhóm bất đồng thực tế và 1 nhóm bỏ sót kép):",
        disagree_modes,
        index=0,
        key="disagree_case_select",
    )

    case_df = filter_events(results_df, view_mode=selected_case)
    st.markdown(
        f"**Số bản ghi thuộc nhóm đang xem:** `{len(case_df):,}` ca (`{len(case_df) / max(len(results_df), 1) * 100:.2f}%` Tập Test)"
    )
    st.markdown(f"<div class='section-box'>{_summarize_case_behavior(case_df, selected_case)}</div>", unsafe_allow_html=True)

    display_cols = [
        "row_id",
        "timestamp",
        "source_ip",
        "actual_label",
        "actual_attack_type",
        "signature_prediction",
        "signature_reason",
        "anomaly_prediction",
        "anomaly_score",
        "total_attempts",
        "failed_attempts",
        "successful_attempts",
        "unique_accounts",
    ]
    display_cols = [c for c in display_cols if c in case_df.columns]

    col_tbl, col_dl = st.columns([4.0, 1.0])
    with col_dl:
        st.download_button(
            label="⬇️ Xuất nhóm ca này (.csv)",
            data=_to_csv_bytes(case_df),
            file_name="disagreement_selected_case.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_disagree_case",
        )
    with col_tbl:
        st.caption("Hiển thị tối đa 15 bản ghi đầu tiên đại diện của nhóm đang chọn:")

    st.dataframe(
        case_df[display_cols].head(15),
        use_container_width=True,
        hide_index=True,
        column_config={
            "anomaly_score": st.column_config.NumberColumn("anomaly_score", format="%.4f"),
        },
    )

    st.markdown("**Tóm tắt nhanh 3 trường hợp bất đồng thực tế đại diện (mỗi trường hợp 4 mẫu đầu):**")
    exp_cols = st.columns(3)
    expander_sub_notes = [
        "Sig=0, Anom=1, Actual=1",
        "Sig=1, Anom=0, Actual=1",
        "Sig=0, Anom=1, Actual=0",
    ]
    for col, mode_title, note_label in zip(exp_cols, disagree_modes[:3], expander_sub_notes):
        sub = filter_events(results_df, view_mode=mode_title)
        short_cols = [
            c
            for c in (
                "total_attempts",
                "failed_attempts",
                "successful_attempts",
                "unique_accounts",
                "anomaly_score",
                "actual_attack_type",
            )
            if c in sub.columns
        ]
        with col:
            with st.expander(f"{mode_title.split(':')[0]} ({len(sub):,} ca | {note_label})", expanded=True):
                st.dataframe(
                    sub[short_cols].head(4),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "total_attempts": st.column_config.NumberColumn("tot"),
                        "failed_attempts": st.column_config.NumberColumn("fail"),
                        "successful_attempts": st.column_config.NumberColumn("succ"),
                        "unique_accounts": st.column_config.NumberColumn("acc"),
                        "anomaly_score": st.column_config.NumberColumn("score", format="%.3f"),
                        "actual_attack_type": st.column_config.TextColumn("loại"),
                    },
                )


def _render_tab_explorer_export(state: DashboardState) -> None:
    """Tab 4: Bộ lọc tương tác đa chiều trên Tập Test và Xuất báo cáo CSV."""
    results_df = state.results_df
    if results_df is None or results_df.empty:
        st.warning("Chưa có dữ liệu Tập Test để truy vết.")
        return

    st.subheader("4.1 Bộ lọc Sự kiện Tương tác & Phân tích Hậu kiểm (TP / FP / FN / TN)")

    view_options = [
        "Sự kiện bị gắn cờ Attack (Cả hai hoặc một trong hai)",
        "Tất cả sự kiện Test",
        "Tất cả ca bất đồng (Signature != Anomaly)",
        "Bất đồng 1: Chỉ Anomaly bắt được (Sig FN, Anom TP)",
        "Bất đồng 2: Chỉ Signature bắt được (Sig TP, Anom FN)",
        "Bất đồng 3: Anomaly báo nhầm trên Normal (Sig TN, Anom FP)",
        "Bỏ sót kép: Cả hai không bắt được (Sig FN, Anom FN)",
        "Sự kiện bị gắn cờ Attack (Signature)",
        "Sự kiện bị gắn cờ Attack (Anomaly)",
        "Signature: Phát hiện đúng (TP)",
        "Signature: Bỏ sót tấn công (FN)",
        "Anomaly: Phát hiện đúng (TP)",
        "Anomaly: Cảnh báo giả (FP)",
        "Anomaly: Bỏ sót tấn công (FN)",
    ]

    f_col1, f_col2, f_col3, f_col4 = st.columns([1.4, 1.0, 0.85, 1.05])
    with f_col1:
        view_mode = st.selectbox("Chế độ xem sự kiện", view_options, index=0, key="exp_view_mode")
    with f_col2:
        reason_choices = (
            sorted(results_df["signature_reason"].astype(str).unique().tolist())
            if "signature_reason" in results_df.columns
            else []
        )
        selected_reasons = st.multiselect(
            "Lọc theo signature_reason",
            options=reason_choices,
            default=[],
            key="exp_reasons",
        )
    with f_col3:
        selected_labels = st.multiselect(
            "Lọc nhãn thực tế (0=Normal, 1=Attack)",
            options=[0, 1],
            default=[],
            key="exp_labels",
        )
    with f_col4:
        type_choices = (
            sorted(results_df["actual_attack_type"].astype(str).unique().tolist())
            if "actual_attack_type" in results_df.columns
            else []
        )
        selected_types = st.multiselect(
            "Lọc theo actual_attack_type",
            options=type_choices,
            default=[],
            key="exp_types",
        )

    s_col1, s_col2, s_col3, s_col4 = st.columns([1.5, 1.0, 0.75, 0.75])
    score_range: tuple[float, float] | None = None
    with s_col1:
        if "anomaly_score" in results_df.columns:
            min_s = float(results_df["anomaly_score"].min())
            max_s = float(results_df["anomaly_score"].max())
            if min_s < max_s:
                score_range = st.slider(
                    "Khoảng anomaly_score (càng cao càng bất thường)",
                    min_value=round(min_s, 4),
                    max_value=round(max_s, 4),
                    value=(round(min_s, 4), round(max_s, 4)),
                    step=0.005,
                    key="exp_score_slider",
                )
    with s_col2:
        sortable_cols = [
            c
            for c in (
                "row_id",
                "anomaly_score",
                "total_attempts",
                "failed_attempts",
                "successful_attempts",
                "unique_accounts",
                "timestamp",
            )
            if c in results_df.columns
        ]
        sort_col = st.selectbox("Sắp xếp theo cột", sortable_cols, index=0, key="exp_sort_col")
    with s_col3:
        sort_desc = st.checkbox("Giảm dần", value=True, key="exp_sort_desc")
    with s_col4:
        max_rows = st.number_input(
            "Số dòng hiển thị",
            min_value=10,
            max_value=3000,
            value=100,
            step=25,
            key="exp_max_rows",
        )

    filtered_df = filter_events(
        results_df,
        view_mode=view_mode,
        signature_reasons=selected_reasons or None,
        actual_labels=selected_labels or None,
        actual_attack_types=selected_types or None,
        anomaly_score_range=score_range,
    )
    if sort_col in filtered_df.columns:
        filtered_df = filtered_df.sort_values(by=sort_col, ascending=not sort_desc)

    sig_cnt = int((filtered_df["signature_prediction"] == 1).sum()) if "signature_prediction" in filtered_df.columns else 0
    anom_cnt = int((filtered_df["anomaly_prediction"] == 1).sum()) if "anomaly_prediction" in filtered_df.columns else 0
    atk_cnt = int((filtered_df["actual_label"] == 1).sum()) if "actual_label" in filtered_df.columns else 0

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Kết quả khớp bộ lọc", f"{len(filtered_df):,} / {len(results_df):,}")
    m2.metric("Attack thực tế trong tập lọc", f"{atk_cnt:,}")
    m3.metric("Signature gắn cờ", f"{sig_cnt:,}")
    m4.metric("Anomaly gắn cờ", f"{anom_cnt:,}")

    st.subheader("4.2 Xuất Dữ liệu & Kết quả Đánh giá (CSV Export)")
    metrics_export_df = _build_metrics_comparison_df(state.signature_metrics, state.anomaly_metrics)
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label=f"⬇️ Tải tập sự kiện đang lọc ({len(filtered_df):,} dòng .csv)",
            data=_to_csv_bytes(filtered_df),
            file_name="intrusion_filtered_events.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
            key="dl_filtered_csv",
        )
    with dl2:
        st.download_button(
            label=f"⬇️ Tải toàn bộ Tập Test ({len(results_df):,} dòng .csv)",
            data=_to_csv_bytes(results_df),
            file_name="intrusion_test_all_results.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_all_csv",
        )
    with dl3:
        st.download_button(
            label="⬇️ Tải bảng tổng hợp Metrics (.csv)",
            data=_to_csv_bytes(metrics_export_df),
            file_name="model_evaluation_comparison.csv",
            mime="text/csv",
            use_container_width=True,
            key="dl_metrics_csv",
        )

    preferred_order = [
        c
        for c in (
            "row_id",
            "actual_label",
            "actual_attack_type",
            "signature_prediction",
            "signature_reason",
            "anomaly_prediction",
            "anomaly_score",
            "agreement_status",
            "total_attempts",
            "failed_attempts",
            "successful_attempts",
            "unique_accounts",
            "source_ip",
            "timestamp",
        )
        if c in filtered_df.columns
    ]
    st.dataframe(
        filtered_df.head(int(max_rows)),
        use_container_width=True,
        hide_index=True,
        column_order=preferred_order,
        column_config={
            "row_id": st.column_config.NumberColumn("row_id", format="%d"),
            "anomaly_score": st.column_config.NumberColumn("anomaly_score", format="%.4f"),
            "signature_prediction": st.column_config.NumberColumn("sig_pred", format="%d"),
            "anomaly_prediction": st.column_config.NumberColumn("anom_pred", format="%d"),
            "actual_label": st.column_config.NumberColumn("actual", format="%d"),
        },
    )


def _render_tab_theory_limits(state: DashboardState) -> None:
    """Tab 5: Cơ sở lý thuyết, Ưu/Nhược điểm, Sai lệch tỷ lệ cơ sở & Giới hạn số liệu."""
    sig = state.signature_metrics
    anom = state.anomaly_metrics

    st.subheader("5.1 So sánh Ưu điểm & Nhược điểm theo Thực nghiệm")
    pros_cons = pd.DataFrame(
        [
            {
                "Tiêu chí đánh giá": "Độ tin cậy cảnh báo (Precision / FPR)",
                "Signature Detector (Rule-based)": (
                    f"Trên Tập Test hiện tại: Precision={sig.precision:.4f}, FPR={sig.fpr:.4f} (FP={sig.fp}). Không ghi nhận báo giả ở tập kiểm thử này; vẫn phụ thuộc chất lượng luật ngoài thực tế."
                    if sig is not None
                    else "Precision cao trên tập kiểm thử; phụ thuộc chặt vào bộ luật."
                ),
                "Anomaly Detector (Isolation Forest)": (
                    f"Phát sinh báo giả theo tham số contamination=0.05: Precision={anom.precision:.4f}, FPR={anom.fpr:.4f} (FP={anom.fp})."
                    if anom is not None
                    else "Phát sinh FP trên vùng đuôi phân phối Normal."
                ),
            },
            {
                "Tiêu chí đánh giá": "Khả năng phủ tấn công (Recall / FNR)",
                "Signature Detector (Rule-based)": (
                    f"Dễ bỏ sót biến thể nằm sát ngưỡng cứng: Recall={sig.recall:.4f}, FN={sig.fn} (nhất là Abnormal Login Behavior)."
                    if sig is not None
                    else "Phụ thuộc ngưỡng cố định."
                ),
                "Anomaly Detector (Isolation Forest)": (
                    f"Phát hiện cả biến thể không khớp rule nhờ tách biệt mật độ: Recall={anom.recall:.4f}, FN={anom.fn}."
                    if anom is not None
                    else "Khái quát tốt trên mẫu bất thường mới."
                ),
            },
            {
                "Tiêu chí đánh giá": "Khả năng giải thích (Explainability)",
                "Signature Detector (Rule-based)": "Minh bạch tuyệt đối qua signature_reason (Brute Force, Password Spraying, Abnormal Login).",
                "Anomaly Detector (Isolation Forest)": "Chỉ trả về anomaly_score và dự đoán nhị phân; cần kiểm tra đặc trưng đóng góp mới giải thích được.",
            },
            {
                "Tiêu chí đánh giá": "Dữ liệu huấn luyện & bảo trì",
                "Signature Detector (Rule-based)": "Không cần huấn luyện ML, nhưng đòi hỏi chuyên gia cập nhật luật khi mẫu tấn công thay đổi.",
                "Anomaly Detector (Isolation Forest)": "Cần tập Normal sạch (X_train_normal) định kỳ tái huấn luyện khi hành vi người dùng hợp lệ dịch chuyển (concept drift).",
            },
        ]
    )
    st.table(pros_cons.set_index("Tiêu chí đánh giá"))

    st.divider()
    st.subheader("5.2 Minh họa Định lượng: Sai lệch Tỷ lệ Cơ sở (Base-Rate Fallacy)")
    base_rate_measured = (
        f"{state.dataset_summary.test_attack_rate * 100:.1f}%"
        if state.dataset_summary is not None
        else "mức đánh giá"
    )
    st.markdown(
        f"""
        Trong mạng doanh nghiệp thực tế, lưu lượng tấn công chỉ chiếm tỉ lệ nền rất nhỏ (ví dụ `0.5% - 2%`),
        thay vì `{base_rate_measured}` như trong Tập Test phục vụ đánh giá. Theo định lý Bayes, xác suất một cảnh báo là
        tấn công thật (**Precision thực tế / PPV**) giảm mạnh khi tỉ lệ cơ sở $p$ giảm, nếu mô hình có **FPR > 0**:
        """
    )
    st.latex(r"\text{PPV} = P(\text{Attack} \mid \text{Alert}) = \frac{\text{TPR} \cdot p}{\text{TPR} \cdot p + \text{FPR} \cdot (1 - p)}")

    p_pct = st.slider(
        "Giả lập tỉ lệ tấn công thực tế trong môi trường vận hành p (%):",
        min_value=0.1,
        max_value=30.0,
        value=1.0,
        step=0.1,
        key="base_rate_slider",
    )
    p = p_pct / 100.0
    volume = 10_000

    sim_rows = []
    for metrics in (sig, anom):
        if metrics is None:
            continue
        expected_atk = volume * p
        expected_norm = volume * (1.0 - p)
        exp_tp = expected_atk * metrics.tpr
        exp_fp = expected_norm * metrics.fpr
        exp_fn = expected_atk * metrics.fnr
        denom = exp_tp + exp_fp
        ppv = (exp_tp / denom) if denom > 0 else 1.0
        sim_rows.append(
            {
                "Thuật toán": metrics.detector_name,
                "TPR (đo trên Test)": round(metrics.tpr, 4),
                "FPR (đo trên Test)": round(metrics.fpr, 4),
                f"TP kỳ vọng / {volume:,} log": round(exp_tp, 1),
                f"FP báo giả kỳ vọng / {volume:,} log": round(exp_fp, 1),
                f"FN bỏ sót kỳ vọng / {volume:,} log": round(exp_fn, 1),
                "Precision Bayes (PPV)": f"{ppv * 100:.2f}%",
            }
        )
    if sim_rows:
        st.dataframe(pd.DataFrame(sim_rows), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("5.3 Dữ liệu Kiểm toán, Giới hạn Số liệu Đánh giá & Hướng Kết hợp Hybrid")
    both_fn_txt = ""
    if (
        state.results_df is not None
        and {"signature_prediction", "anomaly_prediction", "actual_label"}.issubset(state.results_df.columns)
    ):
        both_fn_df = filter_events(
            state.results_df,
            view_mode="Bỏ sót kép: Cả hai không bắt được (Sig FN, Anom FN)",
        )
        if not both_fn_df.empty:
            top_missed_types = ", ".join(
                f"{k} ({int(v):,} ca)" for k, v in both_fn_df["actual_attack_type"].value_counts().items()
            )
            both_fn_txt = f" Đây là nguyên nhân khiến {len(both_fn_df):,} ca tấn công ({top_missed_types}) lọt qua cả 2 bộ phát hiện."

    anom_fpr_txt = (
        f"Recall={anom.recall:.4f} nhưng FPR={anom.fpr * 100:.2f}%"
        if anom is not None
        else "Recall cao hơn nhưng có FPR dương tính giả"
    )
    sig_prec_txt = (
        f"Precision={sig.precision:.4f}, FPR={sig.fpr:.4f} (không ghi nhận FP trên Tập Test hiện tại)"
        if sig is not None
        else "Precision cao trên tập kiểm thử"
    )
    st.markdown(
        f"""
        - **Giới hạn dữ liệu kiểm toán & nguồn PCAP/Traffic:** Dữ liệu hiện tại (`data/raw/login_intrusion_dataset.csv`) là **dữ liệu sự kiện đăng nhập tổng hợp** (tái lập từ `data/generate_dataset.py`), chỉ ghi nhận 4 bộ đếm phiên (`total_attempts`, `failed_attempts`, `successful_attempts`, `unique_accounts`) và **chưa có file PCAP, Zeek log hay Suricata alert từ mạng/lab**. Thiếu ngữ cảnh (GeoIP, ASN, thiết bị, giờ truy cập) kết hợp độ tách biệt ranh giới nhân tạo (`Normal` chỉ từ 1–7 lượt) khiến các con số thực nghiệm chỉ có giá trị minh họa cơ chế trên tập demo.{both_fn_txt}
        - **Giới hạn của chỉ số tổng hợp đơn lẻ & diễn giải FPR:** Dù hai mô hình có `F1-score` hay `Accuracy` gần nhau, bản chất sai số hoàn toàn khác nhau. Với `{sig_prec_txt}`, **không thể kết luận FPR thực tế luôn bằng 0 hay có thể auto-block an toàn** trên lưu lượng thật; ngược lại `{anom_fpr_txt}` đòi hỏi chi phí rà soát cảnh báo giả (alert fatigue) và tinh chỉnh ngưỡng/hồ sơ hành vi liên tục.
        - **Phương án chuyển đổi sang dữ liệu PCAP / Lab Traffic & kiến trúc Hybrid:**
          1. Để đáp ứng đầy đủ rubric dữ liệu mạng/PCAP, cần bổ sung adapter trích xuất bộ đếm phiên/flow từ PCAP/Zeek (hoặc bộ dữ liệu lưu lượng lab đã kiểm chứng nguồn và giấy phép) theo cùng chuẩn đầu vào của `modules/data_processor.py` mà không làm hỏng pipeline demo hiện tại.
          2. Trên hệ thống thực, **Signature Detector** giữ vai trò tầng cảnh báo ưu tiên có lý do tường minh (`signature_reason`), còn **Anomaly Detector** (`anomaly_score > 0`) đóng vai trò tầng phát hiện bổ trợ các biến thể sát ngưỡng để chuyên viên SOC rà soát kết hợp ngữ cảnh IP/tài khoản.
        """
    )


def main() -> None:
    """Điểm khởi chạy giao diện Dashboard Streamlit cho Đề tài 7."""
    _inject_custom_css()

    h_col1, h_col2 = st.columns([5.2, 1.1])
    with h_col1:
        st.markdown(
            """
            <div class="hero-box">
                <div class="hero-title">🛡️ Đề tài 7: So sánh Phát hiện theo Dấu hiệu (Signature) và Phát hiện Bất thường (Anomaly)</div>
                <p class="hero-sub">
                    Đánh giá định lượng hai phương pháp phát hiện xâm nhập trên cùng tập dữ liệu xác thực đăng nhập,
                    tập trung vào quy trình <b>Data Preparation & Feature Engineering</b>, các chỉ số <b>Precision / Recall / FPR / F1</b>,
                    <b>Ma trận nhầm lẫn</b>, phân tích <b>Trường hợp bất đồng</b> và <b>Sai lệch tỷ lệ cơ sở</b>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with h_col2:
        st.write("")
        if st.button("🔄 Chạy lại Pipeline", use_container_width=True, key="rerun_pipeline_btn"):
            _load_cached_pipeline.clear()
            st.rerun()

    state = _load_cached_pipeline()
    _render_status_strip(state)
    st.write("")
    _render_overview_kpis(state)
    st.write("")

    tabs = st.tabs(
        [
            "1. Chuẩn bị Dữ liệu & Feature Engineering",
            "2. Đánh giá & So sánh Mô hình",
            "3. Phân tích Bất đồng (Disagreement Demo)",
            "4. Truy vết Sự kiện & Xuất CSV",
            "5. Lý thuyết, Ưu/Nhược & Giới hạn",
        ]
    )

    with tabs[0]:
        _render_tab_data_engineering(state)
    with tabs[1]:
        _render_tab_model_comparison(state)
    with tabs[2]:
        _render_tab_disagreement_demo(state)
    with tabs[3]:
        _render_tab_explorer_export(state)
    with tabs[4]:
        _render_tab_theory_limits(state)


if __name__ == "__main__":
    main()
