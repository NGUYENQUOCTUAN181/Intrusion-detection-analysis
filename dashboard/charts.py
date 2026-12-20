"""
Các hàm trực quan hóa cho Dashboard Phân tích Phát hiện Xâm nhập (Streamlit).

Thiết kế bám sát 5 nguyên tắc của học phần Trực quan hóa dữ liệu (Schwabish 2021):
1. Cho thấy dữ liệu (Show the data): hiển thị đầy đủ bối cảnh, phân phối và ngoại lệ.
2. Giảm nhiễu (Reduce clutter): bỏ viền trên/phải, bỏ lưới thừa, tối đa hóa tỉ lệ data-ink.
3. Gắn chữ với hình (Graphics + text): tiêu đề chủ động nêu kết luận, nhãn trực tiếp, chú thích rõ.
4. Tránh biểu đồ spaghetti: dùng lưới nhỏ (small multiples) cùng thang và bảng màu nhất quán.
5. Bắt đầu từ màu xám (Start with gray): dùng xám cho nền/bình thường, chỉ nhấn màu teal/đỏ có chủ đích.

Ghi chú kỹ thuật: mọi hàm trả về đối tượng ``matplotlib.figure.Figure`` độc lập gắn
``FigureCanvasAgg`` để ``st.pyplot(fig, use_container_width=True)`` hiển thị an toàn.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import Patch

# Bảng màu tuân thủ nguyên tắc "Bắt đầu từ màu xám" + hỗ trợ người mù màu (kèm hatch/marker)
GRAY_COLOR = "#9CA3AF"       # Xám trung tính: dữ liệu nền / Normal
GRAY_LIGHT = "#D1D5DB"       # Xám nhạt: thanh tham chiếu tổng
GRAY_EDGE = "#4B5563"
TEAL_COLOR = "#008689"       # Teal nhấn tích cực: hiệu năng tốt / phát hiện đúng
TEAL_DARK = "#0F5257"
CRIMSON_COLOR = "#DC2626"    # Đỏ nhấn cảnh báo: Attack / điểm nghẽn bỏ sót
CRIMSON_DARK = "#991B1B"
AMBER_COLOR = "#D97706"      # Cam hổ phách: kịch bản tấn công thứ cấp
VIOLET_COLOR = "#6D28D9"     # Tím đậm: kịch bản thứ ba trong scatter

# Giữ tên biến tương thích ngược cho caller/test
NORMAL_COLOR = GRAY_COLOR
ATTACK_COLOR = CRIMSON_COLOR
ATTACK_EDGE_COLOR = CRIMSON_DARK
SERIES_COLORS = (TEAL_COLOR, CRIMSON_COLOR, AMBER_COLOR, GRAY_COLOR)
SERIES_HATCHES = ("", "///", "...", "xxx")

TEXT_COLOR = "#1E293B"
MUTED_TEXT_COLOR = "#475569"
GRID_COLOR = "#E2E8F0"
SPINE_COLOR = "#94A3B8"

# Tên tiếng Việt kèm tên cột gốc để người đọc dễ kiểm soát
MODEL_FEATURES = (
    ("total_attempts", "Tổng số lần thử (total_attempts)"),
    ("failed_attempts", "Số lần thất bại (failed_attempts)"),
    ("successful_attempts", "Số lần thành công (successful_attempts)"),
    ("unique_accounts", "Số tài khoản khác nhau (unique_accounts)"),
)

METRIC_SPECS = (
    ("accuracy", "Accuracy"),
    ("precision", "Precision"),
    ("recall", "Recall (TPR)"),
    ("f1_score", "F1-score"),
    ("fpr", "FPR (Báo giả)"),
)

# Bảng màu phân kỳ (Diverging) teal - trắng - đỏ quanh mốc 0 (dùng cho Correlation Heatmap)
_DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "teal_white_crimson",
    [CRIMSON_COLOR, "#F8FAFC", TEAL_COLOR],
)

_DEFAULT_SOURCE_NOTE = (
    "Nguồn: Dữ liệu đăng nhập tổng hợp v1.0 (seed 42, IP giả lập 192.0.2.x)"
)


def _create_figure(figsize: tuple[float, float], dpi: int = 120) -> Figure:
    """Tạo đối tượng Figure độc lập với Agg backend (không chạm global pyplot state)."""
    fig = Figure(figsize=figsize, dpi=dpi, facecolor="white")
    FigureCanvasAgg(fig)
    return fig


def _style_axes(ax: Any, grid_axis: str = "y") -> None:
    """Áp dụng chuẩn tối giản (giảm nhiễu): ẩn viền trên/phải, giữ lưới rất nhạt."""
    ax.set_facecolor("white")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(SPINE_COLOR)
    ax.spines["bottom"].set_color(SPINE_COLOR)
    ax.tick_params(colors=TEXT_COLOR, labelsize=9.8)
    ax.xaxis.label.set_color(TEXT_COLOR)
    ax.yaxis.label.set_color(TEXT_COLOR)
    ax.title.set_color(TEXT_COLOR)
    if grid_axis in ("x", "y", "both"):
        ax.grid(axis=grid_axis, linestyle="--", linewidth=0.65, color=GRID_COLOR, alpha=0.8)
        ax.set_axisbelow(True)


def _add_source_footer(fig: Figure, source_text: str = _DEFAULT_SOURCE_NOTE) -> None:
    """Thêm dòng nguồn/ngữ cảnh gọn ở chân biểu đồ để người đọc nắm rõ phạm vi dữ liệu."""
    fig.text(
        0.015,
        0.012,
        source_text,
        ha="left",
        va="bottom",
        fontsize=8.6,
        color=MUTED_TEXT_COLOR,
        style="italic",
    )


def _empty_figure(title: str, message: str, figsize: tuple[float, float] = (8.0, 4.2)) -> Figure:
    """Tạo biểu đồ thông báo rỗng an toàn khi không có dữ liệu hợp lệ."""
    fig = _create_figure(figsize)
    ax = fig.subplots()
    ax.axis("off")
    ax.set_title(title, fontsize=11.5, fontweight="bold", color=TEXT_COLOR, pad=12)
    ax.text(
        0.5,
        0.5,
        message,
        ha="center",
        va="center",
        fontsize=10.2,
        color=MUTED_TEXT_COLOR,
        transform=ax.transAxes,
    )
    fig.tight_layout()
    return fig


def _validate_non_negative_counts(**counts: int) -> None:
    """Kiểm tra các giá trị đếm không được âm."""
    for name, value in counts.items():
        if value < 0:
            raise ValueError(f"{name} phải là số không âm, nhận được {value}.")


def plot_split_overview(
    train_normal: int,
    train_attack: int,
    test_normal: int,
    test_attack: int,
) -> Figure:
    """
    Biểu đồ cột nhóm so sánh cấu trúc Train vs Test (trục bắt đầu từ 0).
    Áp dụng nguyên tắc "bắt đầu từ màu xám": Normal dùng xám, Attack nhấn đỏ kèm vân gạch chéo.
    """
    _validate_non_negative_counts(
        train_normal=train_normal,
        train_attack=train_attack,
        test_normal=test_normal,
        test_attack=test_attack,
    )

    train_total = train_normal + train_attack
    test_total = test_normal + test_attack
    grand_total = train_total + test_total

    train_atk_pct = (train_attack / train_total * 100.0) if train_total > 0 else 0.0
    test_atk_pct = (test_attack / test_total * 100.0) if test_total > 0 else 0.0

    fig = _create_figure((8.4, 4.8))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="y")

    splits = [
        f"Tập Train (70%)\nn={train_total:,}",
        f"Tập Test (30%)\nn={test_total:,}",
    ]
    normal_vals = [train_normal, test_normal]
    attack_vals = [train_attack, test_attack]
    totals = [train_total, test_total]

    x = np.arange(len(splits))
    width = 0.34

    bars_normal = ax.bar(
        x - width / 2,
        normal_vals,
        width=width,
        label="Normal (0 — Bình thường)",
        color=GRAY_COLOR,
        edgecolor=GRAY_EDGE,
        linewidth=0.8,
    )
    bars_attack = ax.bar(
        x + width / 2,
        attack_vals,
        width=width,
        label="Attack (1 — Tấn công)",
        color=CRIMSON_COLOR,
        edgecolor=CRIMSON_DARK,
        linewidth=0.8,
        hatch="///",
    )

    max_val = max(normal_vals + attack_vals + [1])
    ax.set_ylim(0, max_val * 1.24)  # Luôn bắt đầu từ gốc 0

    for bars, split_totals in ((bars_normal, totals), (bars_attack, totals)):
        for bar, split_total in zip(bars, split_totals):
            height = int(bar.get_height())
            pct = (height / split_total * 100.0) if split_total > 0 else 0.0
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                height + max_val * 0.02,
                f"{height:,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
                color=TEXT_COLOR,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(splits, fontsize=9.8)
    ax.set_xlabel("Phân tập dữ liệu (Dataset Split)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Số lượng bản ghi", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Cả hai tập Train ({train_atk_pct:.1f}%) và Test ({test_atk_pct:.1f}%) giữ nguyên tỉ lệ Attack\n"
        f"Tổng quy mô: {grand_total:,} bản ghi — không bị lệch phân bố khi chia tập",
        fontsize=11.0,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.legend(
        title="Nhãn lớp",
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
        fontsize=8.8,
        loc="upper right",
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Phạm vi: Train & Test")
    return fig


def plot_test_class_distribution(normal_count: int, attack_count: int) -> Figure:
    """
    Biểu đồ cột phân bố Normal vs Attack trong tập Test (gắn nhãn trực tiếp, không cần legend thừa).
    """
    _validate_non_negative_counts(normal_count=normal_count, attack_count=attack_count)
    total = normal_count + attack_count
    if total == 0:
        return _empty_figure(
            "Phân bố lớp trên Tập Test (n=0)",
            "Không có bản ghi nào trong tập Test.",
        )

    atk_pct = attack_count / total * 100.0
    nrm_pct = normal_count / total * 100.0

    fig = _create_figure((7.4, 4.6))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="y")

    categories = ["Normal (0)\nBình thường", "Attack (1)\nTấn công"]
    counts = [normal_count, attack_count]
    colors = [GRAY_COLOR, CRIMSON_COLOR]
    edge_colors = [GRAY_EDGE, CRIMSON_DARK]
    hatches = ["", "///"]

    x = np.arange(len(categories))
    bars = ax.bar(x, counts, width=0.46, color=colors, edgecolor=edge_colors, linewidth=0.9)
    for bar, hatch in zip(bars, hatches):
        if hatch:
            bar.set_hatch(hatch)

    max_val = max(counts + [1])
    ax.set_ylim(0, max_val * 1.22)  # Gốc trục = 0

    for bar, count, pct in zip(bars, counts, (nrm_pct, atk_pct)):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            count + max_val * 0.025,
            f"{count:,} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.8,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=10)
    ax.set_xlabel("Nhãn thực tế (Ground Truth)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Số lượng bản ghi", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Tập Test có {attack_count:,} ca tấn công ({atk_pct:.1f}%) làm chuẩn đánh giá chung\n"
        f"Tổng mẫu kiểm thử: n={total:,} ({normal_count:,} Normal vs {attack_count:,} Attack)",
        fontsize=10.8,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Phạm vi: Tập Test (n={total:,})")
    return fig


def plot_attack_type_distribution(attack_type_counts: Mapping[str, int]) -> Figure:
    """
    Biểu đồ cột ngang xếp hạng giảm dần các kịch bản attack_type trên tập Test.
    Nhấn màu đỏ cho các kịch bản tấn công, giữ xám cho nhóm Normal.
    """
    if not attack_type_counts:
        return _empty_figure(
            "Cơ cấu kịch bản tấn công trên Tập Test",
            "Không có dữ liệu phân loại attack_type.",
        )

    items = sorted(
        ((str(k), int(v)) for k, v in attack_type_counts.items()),
        key=lambda item: (-item[1], item[0]),
    )
    for name, count in items:
        if count < 0:
            raise ValueError(f"Số lượng của '{name}' không được âm, nhận được {count}.")

    total = sum(count for _, count in items)
    if total == 0:
        return _empty_figure(
            "Cơ cấu kịch bản tấn công trên Tập Test (n=0)",
            "Tất cả các nhóm đều có số lượng bằng 0.",
        )

    labels = [item[0] for item in items]
    counts = [item[1] for item in items]

    attack_items = [(name, cnt) for name, cnt in items if name.strip().lower() != "normal"]
    top_atk_text = (
        f"Nhóm tấn công nhiều nhất: {attack_items[0][0]} ({attack_items[0][1]:,} bản ghi)"
        if attack_items
        else f"Tất cả {total:,} bản ghi đều là Normal"
    )

    fig = _create_figure((8.8, max(4.0, 0.78 * len(labels) + 2.0)))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="x")

    y = np.arange(len(labels))
    bars = ax.barh(y, counts, height=0.56, linewidth=0.85)

    for bar, label in zip(bars, labels):
        is_normal = label.strip().lower() == "normal"
        if is_normal:
            bar.set_facecolor(GRAY_COLOR)
            bar.set_edgecolor(GRAY_EDGE)
        else:
            bar.set_facecolor(CRIMSON_COLOR)
            bar.set_edgecolor(CRIMSON_DARK)
            bar.set_hatch("///")

    max_val = max(counts + [1])
    ax.set_xlim(0, max_val * 1.28)
    ax.invert_yaxis()

    for bar, count in zip(bars, counts):
        pct = count / total * 100.0
        ax.text(
            count + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            ha="left",
            va="center",
            fontsize=9.4,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.6, fontweight="bold")
    ax.set_xlabel("Số lượng bản ghi", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Kịch bản (Ground Truth)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Ba kịch bản tấn công trên Tập Test phân bố cân bằng (~9–10% mỗi loại)\n"
        f"{top_atk_text} | Tổng mẫu Test: n={total:,}",
        fontsize=10.8,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Phạm vi: Tập Test (n={total:,})")
    return fig


def plot_feature_distributions(results_df: pd.DataFrame) -> Figure:
    """
    Lưới Small Multiples 2x2 hiển thị Histogram phân phối 4 đặc trưng trên tập Test:
    so sánh Normal (xám) vs Attack (đỏ gạch chéo) kèm vạch trung vị (median).
    """
    label_col = (
        "actual_label"
        if "actual_label" in results_df.columns
        else ("label" if "label" in results_df.columns else None)
    )
    if label_col is None:
        raise ValueError("results_df phải chứa cột 'actual_label' (hoặc 'label').")

    missing = [col for col, _ in MODEL_FEATURES if col not in results_df.columns]
    if missing:
        raise ValueError(f"results_df bị thiếu các cột đặc trưng bắt buộc: {missing}")

    total_n = len(results_df)
    if total_n == 0:
        return _empty_figure(
            "Phân phối 4 đặc trưng đầu vào trên Tập Test (n=0)",
            "Không có bản ghi Test để vẽ phân phối.",
            figsize=(10.5, 6.5),
        )

    normal_df = results_df.loc[results_df[label_col] == 0]
    attack_df = results_df.loc[results_df[label_col] == 1]

    fig = _create_figure((11.2, 7.8))
    axes = fig.subplots(2, 2).ravel()

    for ax, (col, display_name) in zip(axes, MODEL_FEATURES):
        _style_axes(ax, grid_axis="y")
        series_all = results_df[col].dropna()
        if series_all.empty:
            ax.text(0.5, 0.5, "Không có dữ liệu", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(display_name, fontsize=10.2, fontweight="bold")
            continue

        min_val = int(np.floor(series_all.min()))
        max_val = int(np.ceil(series_all.max()))
        span = max(max_val - min_val, 1)
        step = max(1, int(np.ceil(span / 20)))
        bins = np.arange(min_val - 0.5, max_val + step + 0.5, step)

        normal_vals = normal_df[col].dropna().to_numpy()
        attack_vals = attack_df[col].dropna().to_numpy()

        stats_parts = []
        if len(normal_vals) > 0:
            ax.hist(
                normal_vals,
                bins=bins,
                alpha=0.72,
                color=GRAY_COLOR,
                edgecolor=GRAY_EDGE,
                linewidth=0.6,
                label=f"Normal (0), n={len(normal_vals):,}",
            )
            med_n = float(np.median(normal_vals))
            ax.axvline(med_n, color=GRAY_EDGE, linestyle="--", linewidth=1.3)
            stats_parts.append(f"Trung vị Normal={med_n:.0f}")

        if len(attack_vals) > 0:
            ax.hist(
                attack_vals,
                bins=bins,
                alpha=0.58,
                color=CRIMSON_COLOR,
                edgecolor=CRIMSON_DARK,
                linewidth=0.7,
                hatch="///",
                label=f"Attack (1), n={len(attack_vals):,}",
            )
            med_a = float(np.median(attack_vals))
            ax.axvline(med_a, color=CRIMSON_DARK, linestyle=":", linewidth=1.6)
            stats_parts.append(f"Trung vị Attack={med_a:.0f}")

        ax.set_title(display_name, fontsize=10.2, fontweight="bold", pad=6)
        ax.set_xlabel(col, fontsize=9.2, fontweight="bold")
        ax.set_ylabel("Số bản ghi", fontsize=9.2, fontweight="bold")

        if stats_parts:
            ax.text(
                0.98,
                0.95,
                " | ".join(stats_parts),
                transform=ax.transAxes,
                ha="right",
                va="top",
                fontsize=8.1,
                color=TEXT_COLOR,
                bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=GRID_COLOR, alpha=0.95),
            )

    legend_handles = [
        Patch(
            facecolor=GRAY_COLOR,
            edgecolor=GRAY_EDGE,
            alpha=0.8,
            label=f"Normal (0) — n={len(normal_df):,} (nét đứt = trung vị)",
        ),
        Patch(
            facecolor=CRIMSON_COLOR,
            edgecolor=CRIMSON_DARK,
            hatch="///",
            alpha=0.75,
            label=f"Attack (1) — n={len(attack_df):,} (nét chấm = trung vị)",
        ),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.93),
        ncol=2,
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
        fontsize=9.2,
    )
    fig.suptitle(
        f"Nhóm Attack lệch phải mạnh ở số lần thử và tài khoản duy nhất (Tập Test, n={total_n:,})",
        fontsize=12.0,
        fontweight="bold",
        color=TEXT_COLOR,
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.88))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Phạm vi: Tập Test (n={total_n:,})")
    return fig


def plot_feature_boxplots_by_attack_type(results_df: pd.DataFrame) -> Figure:
    """
    Lưới Small Multiples 2x2 Boxplot so sánh phân phối (Q1, trung vị, Q3, 1.5×IQR và ngoại lệ)
    của 4 đặc trưng theo từng kịch bản `actual_attack_type` (áp dụng bài học Chương 2 & 3).
    """
    cat_col = (
        "actual_attack_type"
        if "actual_attack_type" in results_df.columns
        else ("attack_type" if "attack_type" in results_df.columns else None)
    )
    if cat_col is None:
        raise ValueError("results_df phải chứa cột 'actual_attack_type' (hoặc 'attack_type').")

    missing = [col for col, _ in MODEL_FEATURES if col not in results_df.columns]
    if missing:
        raise ValueError(f"results_df bị thiếu các cột đặc trưng bắt buộc: {missing}")

    total_n = len(results_df)
    if total_n == 0:
        return _empty_figure(
            "Boxplot phân phối đặc trưng theo kịch bản (n=0)",
            "Không có dữ liệu để vẽ Boxplot.",
            figsize=(11.2, 7.8),
        )

    preferred_order = ["Normal", "Brute Force", "Password Spraying", "Abnormal Login Behavior"]
    present = results_df[cat_col].astype(str).unique().tolist()
    categories = [c for c in preferred_order if c in present] + sorted(
        c for c in present if c not in preferred_order
    )

    color_map = {
        "Normal": GRAY_COLOR,
        "Brute Force": CRIMSON_COLOR,
        "Password Spraying": AMBER_COLOR,
        "Abnormal Login Behavior": TEAL_COLOR,
    }
    short_labels = {
        "Normal": "Normal",
        "Brute Force": "Brute\nForce",
        "Password Spraying": "Password\nSpraying",
        "Abnormal Login Behavior": "Abnormal\nLogin",
    }

    fig = _create_figure((11.4, 8.0))
    axes = fig.subplots(2, 2).ravel()

    for ax, (col, display_name) in zip(axes, MODEL_FEATURES):
        _style_axes(ax, grid_axis="y")
        groups = [results_df.loc[results_df[cat_col].astype(str) == cat, col].dropna().to_numpy() for cat in categories]

        bp = ax.boxplot(
            groups,
            patch_artist=True,
            widths=0.52,
            flierprops=dict(marker="o", markersize=3.2, alpha=0.45, markeredgecolor=GRAY_EDGE),
            medianprops=dict(color="white", linewidth=1.8),
            whiskerprops=dict(color=GRAY_EDGE, linewidth=1.1),
            capprops=dict(color=GRAY_EDGE, linewidth=1.1),
        )

        for patch, cat in zip(bp["boxes"], categories):
            fill = color_map.get(cat, TEAL_COLOR)
            patch.set_facecolor(fill)
            patch.set_edgecolor(TEXT_COLOR)
            patch.set_alpha(0.85)
            patch.set_linewidth(0.9)

        ax.set_xticks(np.arange(1, len(categories) + 1))
        ax.set_xticklabels([short_labels.get(c, c) for c in categories], fontsize=8.8)
        ax.set_title(display_name, fontsize=10.2, fontweight="bold", pad=6)
        ax.set_ylabel("Giá trị quan sát", fontsize=9.0, fontweight="bold")

    fig.suptitle(
        f"Boxplot 4 đặc trưng theo kịch bản: Abnormal Login chồng lấp nhiều nhất với Normal (n={total_n:,})",
        fontsize=11.8,
        fontweight="bold",
        color=TEXT_COLOR,
        y=0.97,
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    _add_source_footer(
        fig,
        f"{_DEFAULT_SOURCE_NOTE} | Hộp: Q1–Q3, vạch trắng: trung vị, râu: 1,5×IQR",
    )
    return fig


def plot_behavior_scatter(results_df: pd.DataFrame) -> Figure:
    """
    Biểu đồ phân tán (Scatter Plot) giữa failed_attempts và unique_accounts trên tập Test.
    Áp dụng kỹ thuật 'Start with gray': vẽ Normal bằng màu xám mờ làm nền, rồi vẽ đè các nhóm Attack.
    """
    required = {"failed_attempts", "unique_accounts", "actual_attack_type"}
    missing = sorted(required - set(results_df.columns))
    if missing:
        raise ValueError(f"results_df bị thiếu cột cho scatter plot: {missing}")

    total_n = len(results_df)
    if total_n == 0:
        return _empty_figure(
            "Quan hệ failed_attempts và unique_accounts (n=0)",
            "Không có dữ liệu để vẽ scatter plot.",
        )

    fig = _create_figure((9.2, 5.5))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="both")

    # Bước 1: Vẽ nền Normal bằng màu xám trung tính (Start with gray), giảm alpha để hạn chế overplotting
    normal_sub = results_df.loc[results_df["actual_attack_type"] == "Normal"]
    if not normal_sub.empty:
        ax.scatter(
            normal_sub["failed_attempts"],
            normal_sub["unique_accounts"],
            c=GRAY_COLOR,
            alpha=0.20,
            s=22,
            marker="o",
            edgecolors="none",
            label=f"Normal (n={len(normal_sub):,})",
            zorder=2,
        )

    # Bước 2: Nhấn màu + hình dạng khác nhau cho 3 kịch bản tấn công
    attack_styles = (
        ("Brute Force", CRIMSON_COLOR, "^", 34, 0.58),
        ("Password Spraying", AMBER_COLOR, "s", 34, 0.60),
        ("Abnormal Login Behavior", TEAL_COLOR, "D", 32, 0.62),
    )
    for atk_name, color, marker, size, alpha in attack_styles:
        sub = results_df.loc[results_df["actual_attack_type"] == atk_name]
        if not sub.empty:
            ax.scatter(
                sub["failed_attempts"],
                sub["unique_accounts"],
                c=color,
                alpha=alpha,
                s=size,
                marker=marker,
                edgecolors="white",
                linewidths=0.4,
                label=f"{atk_name} (n={len(sub):,})",
                zorder=3,
            )

    # Vẽ đường ngưỡng tham chiếu hành vi để giải thích ranh giới phân tách
    ax.axvline(10, color=CRIMSON_DARK, linestyle="--", linewidth=1.0, alpha=0.65)
    ax.axhline(5, color=AMBER_COLOR, linestyle="--", linewidth=1.0, alpha=0.65)

    max_x = max(float(results_df["failed_attempts"].max()), 12.0)
    max_y = max(float(results_df["unique_accounts"].max()), 6.0)
    ax.set_xlim(-1.0, max_x + 2.0)
    ax.set_ylim(0.2, max_y + 1.5)

    # Chú thích trực tiếp ngay trên hình (Graphics + text)
    ax.annotate(
        "Vùng chồng lấp thấp\n(Abnormal Login & Normal)",
        xy=(3.5, 2.0),
        xytext=(12.5, 3.2),
        fontsize=8.6,
        fontweight="bold",
        color=TEAL_DARK,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=TEAL_COLOR, alpha=0.92),
        arrowprops=dict(arrowstyle="->", color=TEAL_COLOR, lw=1.2),
        zorder=5,
    )
    ax.text(
        10.4,
        max_y + 0.8,
        "Mốc failed >= 10\n(chưa gồm failure_rate)",
        fontsize=7.8,
        color=CRIMSON_DARK,
        va="top",
    )
    ax.text(
        max_x + 1.2,
        5.25,
        "Mốc unique_accounts >= 5\n(chưa gồm failure_rate)",
        fontsize=7.8,
        color="#92400E",
        ha="right",
        va="bottom",
    )

    ax.set_xlabel("Số lần đăng nhập thất bại (failed_attempts)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Số tài khoản khác nhau (unique_accounts)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Brute Force và Password Spraying tách cụm rõ, còn Abnormal Login nằm sát vùng Normal\n"
        f"Quan hệ failed_attempts vs unique_accounts trên Tập Test (n={total_n:,})",
        fontsize=10.8,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
        fontsize=8.6,
        markerscale=1.15,
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_source_footer(
        fig,
        f"{_DEFAULT_SOURCE_NOTE} | Tập Test (n={total_n:,}); điểm đếm nguyên có thể trùng tọa độ",
    )
    return fig


def plot_correlation_heatmap(corr_df: pd.DataFrame) -> Figure:
    """
    Heatmap ma trận tương quan Pearson trên tập Test dùng bảng màu phân kỳ (diverging) quanh 0.
    """
    if corr_df.empty:
        return _empty_figure(
            "Ma trận tương quan Pearson (n=0)",
            "Không có dữ liệu tương quan.",
        )

    labels_map = {
        "total_attempts": "total_attempts",
        "failed_attempts": "failed_attempts",
        "successful_attempts": "successful_attempts",
        "unique_accounts": "unique_accounts",
        "actual_label": "actual_label\n(Attack=1)",
    }
    cols = [labels_map.get(c, str(c)) for c in corr_df.columns]
    vals = corr_df.to_numpy(dtype=float)

    fig = _create_figure((7.4, 5.6))
    ax = fig.subplots()

    im = ax.imshow(vals, cmap=_DIVERGING_CMAP, vmin=-1.0, vmax=1.0, aspect="auto")

    n = len(cols)
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(cols, fontsize=8.8, rotation=22, ha="right", color=TEXT_COLOR)
    ax.set_yticklabels(cols, fontsize=8.8, color=TEXT_COLOR)

    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(0.8)

    for i in range(n):
        for j in range(n):
            v = vals[i, j]
            txt_color = "white" if abs(v) >= 0.65 else TEXT_COLOR
            ax.text(
                j,
                i,
                f"{v:+.2f}",
                ha="center",
                va="center",
                fontsize=9.2,
                fontweight="bold",
                color=txt_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5, colors=TEXT_COLOR)
    cbar.set_label("Hệ số tương quan Pearson (r)", fontsize=8.8, color=TEXT_COLOR)

    # Lấy tương quan lớn nhất với actual_label nếu có
    title_sub = "Phân tích tương quan giữa 4 đặc trưng hành vi và nhãn thực tế"
    if "actual_label" in corr_df.columns:
        lbl_corr = corr_df["actual_label"].drop(labels=["actual_label"], errors="ignore")
        if not lbl_corr.empty:
            top_feat = str(lbl_corr.abs().idxmax())
            top_val = float(lbl_corr[top_feat])
            title_sub = f"`{top_feat}` tương quan thuận mạnh nhất với Attack (r = {top_val:+.3f})"

    ax.set_title(
        f"{title_sub}\nMa trận tương quan Pearson trên Tập Test (bảng màu phân kỳ quanh 0)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_source_footer(
        fig,
        f"{_DEFAULT_SOURCE_NOTE} | Pearson r chỉ đo quan hệ tuyến tính, không chứng minh nhân quả",
    )
    return fig


def plot_signature_reason_distribution(results_df: pd.DataFrame) -> Figure:
    """
    Biểu đồ cột ngang thể hiện số bản ghi theo từng `signature_reason` trên tập Test.
    Normal giữ màu xám; các luật tấn công nhấn màu teal/đỏ kèm nhãn trực tiếp.
    """
    if "signature_reason" not in results_df.columns:
        raise ValueError("results_df phải chứa cột 'signature_reason'.")

    total = len(results_df)
    if total == 0:
        return _empty_figure(
            "Phân bổ lý do kích hoạt Signature (n=0)",
            "Không có dữ liệu dự đoán.",
        )

    counts_series = results_df["signature_reason"].fillna("Thiếu").astype(str).value_counts()
    labels = counts_series.index.tolist()
    counts = [int(v) for v in counts_series.values]

    attack_rows = [
        (lbl, cnt)
        for lbl, cnt in zip(labels, counts)
        if not (lbl.strip().lower().startswith("normal") and "detected" not in lbl.lower())
    ]
    if "signature_prediction" in results_df.columns:
        total_flagged = int((results_df["signature_prediction"] == 1).sum())
    else:
        total_flagged = sum(cnt for _, cnt in attack_rows)
    top_rule = f"{attack_rows[0][0]} ({attack_rows[0][1]:,} ca)" if attack_rows else "Chưa gắn cờ Attack"

    fig = _create_figure((9.0, max(4.0, 0.78 * len(labels) + 2.0)))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="x")

    y = np.arange(len(labels))
    bars = ax.barh(y, counts, height=0.56, linewidth=0.85)

    for bar, label in zip(bars, labels):
        low = label.strip().lower()
        is_normal = low.startswith("normal") and "detected" not in low
        if is_normal:
            bar.set_facecolor(GRAY_COLOR)
            bar.set_edgecolor(GRAY_EDGE)
        else:
            bar.set_facecolor(CRIMSON_COLOR)
            bar.set_edgecolor(CRIMSON_DARK)
            bar.set_hatch("///")

    max_val = max(counts + [1])
    ax.set_xlim(0, max_val * 1.28)
    ax.invert_yaxis()

    for bar, count in zip(bars, counts):
        pct = count / total * 100.0
        ax.text(
            count + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)",
            ha="left",
            va="center",
            fontsize=9.3,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.4, fontweight="bold")
    ax.set_xlabel("Số lượng bản ghi", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Lý do phát hiện (signature_reason)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title(
        f"Signature Detector gắn cờ {total_flagged:,}/{total:,} bản ghi ({total_flagged/total*100:.1f}%)\n"
        f"Luật kích hoạt nhiều nhất: {top_rule}",
        fontsize=10.8,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Nguồn: modules/signature_detector.py")
    return fig


def plot_confusion_matrix(cm: Sequence[Sequence[int]], detector_name: str) -> Figure:
    """
    Ma trận nhầm lẫn 2x2 chuẩn cho nhãn [0, 1] (Normal, Attack).
    Trục dọc = Nhãn Thực tế (Actual); Trục ngang = Nhãn Dự đoán (Predicted).
    Mỗi ô ghi rõ TN/FP/FN/TP, số bản ghi và tỉ lệ % theo hàng Thực tế.
    """
    arr = np.asarray(cm, dtype=int)
    if arr.shape != (2, 2):
        raise ValueError(f"Confusion matrix phải có kích thước (2, 2), nhận được {arr.shape}.")

    total = int(arr.sum())
    fp_val = int(arr[0, 1])
    fn_val = int(arr[1, 0])

    fig = _create_figure((6.4, 5.4))
    ax = fig.subplots()

    vmax = max(int(arr.max()), 1)
    im = ax.imshow(arr, cmap="Blues", aspect="auto", vmin=0, vmax=vmax)

    class_labels = ["Normal (0)", "Attack (1)"]
    quadrants = (("TN", "FP"), ("FN", "TP"))

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_labels, fontsize=9.8, fontweight="bold", color=TEXT_COLOR)
    ax.set_yticklabels(class_labels, fontsize=9.8, fontweight="bold", color=TEXT_COLOR)

    ax.set_xticks([-0.5, 0.5, 1.5], minor=True)
    ax.set_yticks([-0.5, 0.5, 1.5], minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2.5)
    ax.tick_params(which="minor", bottom=False, left=False)

    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(1.0)

    threshold = vmax * 0.55
    for row in range(2):
        row_total = int(arr[row].sum())
        for col in range(2):
            val = int(arr[row, col])
            row_pct = (val / row_total * 100.0) if row_total > 0 else 0.0
            quad = quadrants[row][col]
            text_color = "white" if val > threshold else TEXT_COLOR
            ax.text(
                col,
                row,
                f"{quad}\n{val:,}\n({row_pct:.1f}% hàng)",
                ha="center",
                va="center",
                fontsize=10.2,
                fontweight="bold",
                color=text_color,
            )

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5, colors=TEXT_COLOR)
    cbar.set_label("Số bản ghi", fontsize=8.8, color=TEXT_COLOR)

    ax.set_xlabel("Nhãn Dự đoán (Predicted Class)", fontsize=10.0, fontweight="bold", labelpad=10)
    ax.set_ylabel("Nhãn Thực tế (Actual Class)", fontsize=10.0, fontweight="bold", labelpad=10)
    ax.set_title(
        f"{detector_name}: {fp_val:,} cảnh báo giả (FP), bỏ sót {fn_val:,} ca Attack (FN)\n"
        f"Ma trận nhầm lẫn trên Tập Test (n={total:,}, Positive = Attack 1)",
        fontsize=10.4,
        fontweight="bold",
        loc="left",
        color=TEXT_COLOR,
        pad=12,
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Thứ tự nhãn cố định: [0=Normal, 1=Attack]")
    return fig


def plot_single_detector_metrics(metrics: Any) -> Figure:
    """
    Biểu đồ cột 4 chỉ số đánh giá (Accuracy, Precision, Recall, F1-score) cho một detector.
    Nhấn đỏ vào chỉ số thấp nhất nếu có khoảng trống đáng kể so với Precision.
    """
    detector_name = str(getattr(metrics, "detector_name"))
    values = [float(getattr(metrics, attr)) for attr, _ in METRIC_SPECS]
    labels = [label for _, label in METRIC_SPECS]

    fig = _create_figure((7.6, 4.6))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="y")

    min_idx = int(np.argmin(values))
    bar_colors = []
    bar_edges = []
    bar_hatches = []
    for idx, val in enumerate(values):
        if idx == min_idx and val < max(values) - 0.05:
            bar_colors.append(CRIMSON_COLOR)
            bar_edges.append(CRIMSON_DARK)
            bar_hatches.append("///")
        else:
            bar_colors.append(TEAL_COLOR)
            bar_edges.append(TEAL_DARK)
            bar_hatches.append("")

    x = np.arange(len(labels))
    bars = ax.bar(x, values, width=0.48, color=bar_colors, edgecolor=bar_edges, linewidth=0.9)
    for bar, hatch in zip(bars, bar_hatches):
        if hatch:
            bar.set_hatch(hatch)

    ax.set_ylim(0.0, 1.16)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.025,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=9.6,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    acc_v, prec_v, rec_v, f1_v, fpr_v = values
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9.4, fontweight="bold")
    ax.set_xlabel("Chỉ số đánh giá (Positive = Attack 1)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Tỉ lệ (0.000 – 1.000)", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title(
        f"{detector_name}: Precision {prec_v:.3f} | Recall {rec_v:.3f} | FPR {fpr_v:.3f}\n"
        f"Accuracy: {acc_v:.3f} | F1-score: {f1_v:.3f} (Tập Test, n={getattr(metrics, 'total_samples', 0):,})",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | {getattr(metrics, 'source', 'Evaluation')}")
    return fig


def plot_metrics_comparison(metrics_list: Sequence[Any]) -> Figure | None:
    """
    Biểu đồ cột nhóm so sánh nhiều detector qua 5 chỉ số (Accuracy, Precision, Recall, F1, FPR).
    Trả về None nếu số detector < 2 để tránh tạo biểu đồ so sánh giả.
    """
    if len(metrics_list) < 2:
        return None

    metric_labels = [label for _, label in METRIC_SPECS]
    n_metrics = len(metric_labels)
    n_detectors = len(metrics_list)

    fig = _create_figure((max(9.4, 1.8 * n_metrics + 0.8 * n_detectors), 5.0))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="y")

    x = np.arange(n_metrics)
    total_group_width = 0.72
    bar_width = total_group_width / n_detectors
    detector_palette = (TEAL_COLOR, AMBER_COLOR, CRIMSON_COLOR, GRAY_COLOR)

    for idx, metrics in enumerate(metrics_list):
        detector_name = str(getattr(metrics, "detector_name"))
        values = [float(getattr(metrics, attr, 0.0)) for attr, _ in METRIC_SPECS]
        offset = (idx - (n_detectors - 1) / 2.0) * (bar_width * 1.06)
        color = detector_palette[idx % len(detector_palette)]
        hatch = SERIES_HATCHES[idx % len(SERIES_HATCHES)]

        bars = ax.bar(
            x + offset,
            values,
            width=bar_width * 0.80,
            label=detector_name,
            color=color,
            edgecolor=TEXT_COLOR,
            linewidth=0.75,
            hatch=hatch,
        )

        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 0.022,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color=TEXT_COLOR,
            )

    ax.set_ylim(0.0, 1.18)
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=9.6, fontweight="bold")
    ax.set_xlabel("Chỉ số đánh giá (FPR càng thấp càng tốt; các chỉ số khác càng cao càng tốt)", fontsize=9.4, fontweight="bold", labelpad=8)
    ax.set_ylabel("Tỉ lệ (0.000 – 1.000)", fontsize=9.8, fontweight="bold", labelpad=8)
    m0, m1 = metrics_list[0], metrics_list[1]
    title_top = (
        f"{getattr(m0, 'detector_name', 'Detector 1')}: Precision={float(getattr(m0, 'precision', 0.0)):.3f}, "
        f"Recall={float(getattr(m0, 'recall', 0.0)):.3f}, FPR={float(getattr(m0, 'fpr', 0.0)):.3f} | "
        f"{getattr(m1, 'detector_name', 'Detector 2')}: Precision={float(getattr(m1, 'precision', 0.0)):.3f}, "
        f"Recall={float(getattr(m1, 'recall', 0.0)):.3f}, FPR={float(getattr(m1, 'fpr', 0.0)):.3f}"
    )
    ax.set_title(
        f"{title_top}\n"
        "Đối chiếu 5 chỉ số đánh giá chuẩn trên cùng Tập Test (Positive = Attack 1)",
        fontsize=10.8,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.legend(
        title="Thuật toán phát hiện",
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
        fontsize=8.6,
    )

    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Đánh giá công bằng trên cùng X_test & y_test")
    return fig


def _resolve_breakdown_columns(breakdown_df: pd.DataFrame) -> pd.DataFrame:
    """Chuẩn hóa bảng tổng hợp hoặc dữ liệu từng dòng thành category/total_count/signature_flagged."""
    cat_col = next(
        (c for c in ("actual_attack_type", "attack_type") if c in breakdown_df.columns),
        None,
    )
    if cat_col is None:
        raise ValueError(
            "breakdown_df phải chứa cột 'actual_attack_type' (hoặc 'attack_type')."
        )

    total_col = next(
        (c for c in ("total_count", "total_records", "total", "count") if c in breakdown_df.columns),
        None,
    )
    flagged_col = next(
        (
            c
            for c in (
                "signature_flagged_count",
                "signature_flagged",
                "flagged_count",
                "detected_count",
                "flagged",
                "detected",
                "signature_detected",
            )
            if c in breakdown_df.columns
        ),
        None,
    )

    if total_col is not None and flagged_col is not None:
        normalized = pd.DataFrame(
            {
                "actual_attack_type": breakdown_df[cat_col].astype(str),
                "total_count": breakdown_df[total_col].astype(int),
                "signature_flagged": breakdown_df[flagged_col].astype(int),
            }
        )
    elif "signature_prediction" in breakdown_df.columns:
        grouped = (
            breakdown_df.assign(
                _cat=breakdown_df[cat_col].astype(str),
                _flagged=(breakdown_df["signature_prediction"] == 1).astype(int),
            )
            .groupby("_cat", as_index=False)
            .agg(total_count=("_cat", "size"), signature_flagged=("_flagged", "sum"))
            .rename(columns={"_cat": "actual_attack_type"})
        )
        normalized = grouped
    else:
        raise ValueError(
            "breakdown_df phải chứa cặp cột tổng hợp (ví dụ 'total_records' & 'signature_flagged_count') "
            "hoặc cột 'signature_prediction'."
        )

    return normalized.sort_values(
        by=["total_count", "actual_attack_type"], ascending=[False, True]
    ).reset_index(drop=True)


def plot_attack_type_detection_breakdown(breakdown_df: pd.DataFrame) -> Figure:
    """
    Biểu đồ cột ngang nhóm so sánh tổng số mẫu thực tế với số mẫu gắn cờ của từng detector
    (hỗ trợ cả chế độ chỉ có Signature và chế độ so sánh đầy đủ Signature vs Anomaly).
    """
    if breakdown_df.empty:
        return _empty_figure(
            "Khả năng phát hiện theo từng kịch bản trên Tập Test (n=0)",
            "Không có dữ liệu tổng hợp.",
        )

    has_anom = "anomaly_flagged_count" in breakdown_df.columns
    if has_anom:
        data = breakdown_df.sort_values(
            by=["total_records", "actual_attack_type"], ascending=[False, True]
        ).reset_index(drop=True)
        categories = data["actual_attack_type"].astype(str).tolist()
        totals = data["total_records"].astype(int).tolist()
        sig_flagged = data["signature_flagged_count"].astype(int).tolist()
        anom_flagged = data["anomaly_flagged_count"].astype(int).tolist()
        total_records = int(sum(totals))

        fig = _create_figure((9.8, max(4.8, 1.15 * len(categories) + 2.0)))
        ax = fig.subplots()
        _style_axes(ax, grid_axis="x")

        y = np.arange(len(categories))
        h = 0.25

        bars_tot = ax.barh(
            y - h,
            totals,
            height=h,
            label="Tổng mẫu thực tế (Test Set)",
            color=GRAY_LIGHT,
            edgecolor=GRAY_EDGE,
            linewidth=0.8,
        )
        bars_sig = ax.barh(
            y,
            sig_flagged,
            height=h,
            label="Signature Detector gắn cờ",
            color=TEAL_COLOR,
            edgecolor=TEAL_DARK,
            linewidth=0.8,
        )
        bars_anom = ax.barh(
            y + h,
            anom_flagged,
            height=h,
            label="Anomaly Detector (Isolation Forest) gắn cờ",
            color=AMBER_COLOR,
            edgecolor="#92400E",
            linewidth=0.8,
            hatch="///",
        )

        max_val = max(totals + sig_flagged + anom_flagged + [1])
        ax.set_xlim(0, max_val * 1.32)
        ax.invert_yaxis()

        for b_tot, b_sig, b_anom, tot, sig_v, anom_v in zip(
            bars_tot, bars_sig, bars_anom, totals, sig_flagged, anom_flagged
        ):
            sig_pct = (sig_v / tot * 100.0) if tot > 0 else 0.0
            anom_pct = (anom_v / tot * 100.0) if tot > 0 else 0.0
            ax.text(
                tot + max_val * 0.012,
                b_tot.get_y() + b_tot.get_height() / 2,
                f"{tot:,}",
                ha="left",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=MUTED_TEXT_COLOR,
            )
            ax.text(
                sig_v + max_val * 0.012,
                b_sig.get_y() + b_sig.get_height() / 2,
                f"{sig_v:,} ({sig_pct:.1f}%)",
                ha="left",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color=TEAL_DARK,
            )
            ax.text(
                anom_v + max_val * 0.012,
                b_anom.get_y() + b_anom.get_height() / 2,
                f"{anom_v:,} ({anom_pct:.1f}%)",
                ha="left",
                va="center",
                fontsize=8.6,
                fontweight="bold",
                color="#92400E",
            )

        ax.set_yticks(y)
        ax.set_yticklabels(categories, fontsize=9.6, fontweight="bold")
        ax.set_xlabel("Số lượng bản ghi", fontsize=9.8, fontweight="bold", labelpad=8)
        ax.set_ylabel("Loại kịch bản thực tế", fontsize=9.8, fontweight="bold", labelpad=8)
        ax.set_title(
            "So sánh tỉ lệ gắn cờ theo từng kịch bản: Signature vs Anomaly Detector\n"
            f"Trên Normal là FPR (càng thấp càng tốt); trên các kịch bản Attack là Recall (n={total_records:,})",
            fontsize=10.5,
            fontweight="bold",
            loc="left",
            pad=12,
        )
        ax.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor=GRID_COLOR,
            fontsize=8.5,
        )
        fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
        _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Đối chiếu 2 phương pháp trên Tập Test")
        return fig

    data = _resolve_breakdown_columns(breakdown_df)
    total_records = int(data["total_count"].sum())
    if total_records == 0:
        return _empty_figure(
            "Khả năng phát hiện theo từng kịch bản trên Tập Test (n=0)",
            "Tất cả các nhóm đều bằng 0.",
        )

    categories = data["actual_attack_type"].tolist()
    totals = data["total_count"].tolist()
    flagged = data["signature_flagged"].tolist()

    attack_rows = [
        (idx, cat, tot, flg, (flg / tot * 100.0) if tot > 0 else 0.0)
        for idx, (cat, tot, flg) in enumerate(zip(categories, totals, flagged))
        if cat.strip().lower() != "normal" and tot > 0
    ]
    weakest = min(attack_rows, key=lambda r: r[4]) if attack_rows else None
    strongest = max(attack_rows, key=lambda r: r[4]) if attack_rows else None

    fig = _create_figure((9.4, max(4.4, 0.96 * len(categories) + 2.0)))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="x")

    y = np.arange(len(categories))
    height = 0.36

    bars_total = ax.barh(
        y - height / 2,
        totals,
        height=height,
        label="Tổng bản ghi thực tế (Test Set)",
        color=GRAY_LIGHT,
        edgecolor=GRAY_EDGE,
        linewidth=0.8,
    )

    flagged_colors = [
        CRIMSON_COLOR if (weakest is not None and idx == weakest[0] and weakest[4] < 80.0) else TEAL_COLOR
        for idx in range(len(categories))
    ]
    flagged_edges = [
        CRIMSON_DARK if (weakest is not None and idx == weakest[0] and weakest[4] < 80.0) else TEAL_DARK
        for idx in range(len(categories))
    ]
    bars_flagged = ax.barh(
        y + height / 2,
        flagged,
        height=height,
        label="Số ca bị Signature gắn cờ (Attack = 1)",
        color=flagged_colors,
        edgecolor=flagged_edges,
        linewidth=0.85,
        hatch="///",
    )

    max_val = max(totals + flagged + [1])
    ax.set_xlim(0, max_val * 1.36)
    ax.invert_yaxis()

    for idx, (bar_tot, bar_flg, tot, flg) in enumerate(zip(bars_total, bars_flagged, totals, flagged)):
        rate = (flg / tot * 100.0) if tot > 0 else 0.0
        is_weak = weakest is not None and idx == weakest[0] and weakest[4] < 80.0
        ax.text(
            tot + max_val * 0.015,
            bar_tot.get_y() + bar_tot.get_height() / 2,
            f"{tot:,}",
            ha="left",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color=MUTED_TEXT_COLOR,
        )
        ax.text(
            flg + max_val * 0.015,
            bar_flg.get_y() + bar_flg.get_height() / 2,
            f"{flg:,} ({rate:.1f}%)",
            ha="left",
            va="center",
            fontsize=9.2,
            fontweight="bold",
            color=CRIMSON_DARK if is_weak else TEAL_DARK,
        )

    if weakest is not None and weakest[4] < 80.0:
        w_idx, w_cat, w_tot, w_flg, w_rate = weakest
        missed = w_tot - w_flg
        ax.annotate(
            f"Điểm nghẽn: chỉ bắt {w_rate:.1f}%\n(bỏ sót {missed:,}/{w_tot:,} ca)",
            xy=(w_flg + max_val * 0.01, w_idx + height / 2),
            xytext=(max_val * 0.50, max(w_idx - 0.55, 0.35)),
            fontsize=8.8,
            fontweight="bold",
            color=CRIMSON_DARK,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=CRIMSON_COLOR, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color=CRIMSON_COLOR, lw=1.3),
            zorder=5,
        )

    title_line = "Tỉ lệ gắn cờ của riêng Signature Detector theo kịch bản (Tập Test)"
    if strongest is not None and weakest is not None:
        title_line = (
            f"Signature bắt {strongest[1]} tới {strongest[4]:.1f}%, "
            f"nhưng chỉ bắt {weakest[4]:.1f}% nhóm {weakest[1]}"
        )

    ax.set_yticks(y)
    ax.set_yticklabels(categories, fontsize=9.6, fontweight="bold")
    ax.set_xlabel("Số lượng bản ghi", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_ylabel("Loại kịch bản thực tế", fontsize=9.8, fontweight="bold", labelpad=8)
    ax.set_title(
        f"{title_line}\nKết quả riêng Signature Detector: tổng mẫu thực tế vs số mẫu gắn cờ (n={total_records:,})",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.legend(
        loc="lower right",
        frameon=True,
        facecolor="white",
        edgecolor=GRID_COLOR,
        fontsize=8.6,
    )

    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Đối chiếu hậu kiểm trên Tập Test")
    return fig


def plot_anomaly_score_distribution(results_df: pd.DataFrame) -> Figure:
    """
    Histogram phân phối `anomaly_score` (-decision_function) giữa Normal (0) và Attack (1)
    kèm đường ngưỡng quyết định 0.0 (score > 0 là dự đoán Anomaly).
    """
    if "anomaly_score" not in results_df.columns or "actual_label" not in results_df.columns:
        return _empty_figure(
            "Phân phối điểm bất thường (anomaly_score)",
            "Chưa có cột anomaly_score hoặc actual_label.",
        )
    if results_df.empty:
        return _empty_figure(
            "Phân phối điểm bất thường (n=0)",
            "Không có dữ liệu để vẽ biểu đồ.",
        )

    normal_scores = results_df.loc[results_df["actual_label"] == 0, "anomaly_score"].dropna().to_numpy()
    attack_scores = results_df.loc[results_df["actual_label"] == 1, "anomaly_score"].dropna().to_numpy()

    fig = _create_figure((8.8, 4.6))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="y")

    all_scores = results_df["anomaly_score"].dropna().to_numpy()
    bins = np.linspace(float(all_scores.min()), float(all_scores.max()), 32)

    if len(normal_scores) > 0:
        ax.hist(
            normal_scores,
            bins=bins,
            alpha=0.72,
            color=GRAY_COLOR,
            edgecolor=GRAY_EDGE,
            linewidth=0.6,
            label=f"Normal thực tế (0), n={len(normal_scores):,} (trung vị={np.median(normal_scores):.3f})",
        )
    if len(attack_scores) > 0:
        ax.hist(
            attack_scores,
            bins=bins,
            alpha=0.62,
            color=CRIMSON_COLOR,
            edgecolor=CRIMSON_DARK,
            linewidth=0.7,
            hatch="///",
            label=f"Attack thực tế (1), n={len(attack_scores):,} (trung vị={np.median(attack_scores):.3f})",
        )

    ax.axvline(0.0, color=CRIMSON_DARK, linestyle="--", linewidth=1.6, label="Ngưỡng quyết định (score = 0.0)")
    ax.set_xlabel("Điểm bất thường anomaly_score = -decision_function(X) (càng cao càng bất thường)", fontsize=9.4, fontweight="bold")
    ax.set_ylabel("Số lượng bản ghi", fontsize=9.6, fontweight="bold")
    ax.set_title(
        "Phân phối Anomaly Score tách biệt phần lớn Attack (> 0) khỏi vùng Normal (< 0)\n"
        f"Tổng mẫu kiểm thử: n={len(results_df):,} (Isolation Forest huấn luyện trên X_train_normal)",
        fontsize=10.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=GRID_COLOR, fontsize=8.4)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Nguồn: modules/anomaly_detector.py")
    return fig


def plot_disagreement_summary(disagreement_df: pd.DataFrame) -> Figure:
    """
    Biểu đồ cột ngang tóm tắt các nhóm đồng thuận và bất đồng giữa Signature và Anomaly Detector.
    """
    if disagreement_df.empty:
        return _empty_figure(
            "Tổng hợp các trường hợp đồng thuận & bất đồng (n=0)",
            "Chưa có dữ liệu so sánh hai thuật toán.",
        )

    df = disagreement_df.sort_values(by="count", ascending=False).reset_index(drop=True)
    labels = df["agreement_status"].astype(str).tolist()
    counts = df["count"].astype(int).tolist()
    pcts = df["share_pct"].astype(float).tolist()

    fig = _create_figure((9.6, max(4.2, 0.65 * len(labels) + 1.8)))
    ax = fig.subplots()
    _style_axes(ax, grid_axis="x")

    y = np.arange(len(labels))
    bars = ax.barh(y, counts, height=0.58, linewidth=0.8)

    for bar, lbl in zip(bars, labels):
        if "Bất đồng 1" in lbl:
            bar.set_facecolor(TEAL_COLOR)
            bar.set_edgecolor(TEAL_DARK)
        elif "Bất đồng 2" in lbl:
            bar.set_facecolor(AMBER_COLOR)
            bar.set_edgecolor("#92400E")
        elif "Bất đồng 3" in lbl or "Bỏ sót kép" in lbl:
            bar.set_facecolor(CRIMSON_COLOR)
            bar.set_edgecolor(CRIMSON_DARK)
            bar.set_hatch("///")
        else:
            bar.set_facecolor(GRAY_COLOR)
            bar.set_edgecolor(GRAY_EDGE)

    max_val = max(counts + [1])
    ax.set_xlim(0, max_val * 1.28)
    ax.invert_yaxis()

    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            cnt + max_val * 0.015,
            bar.get_y() + bar.get_height() / 2,
            f"{cnt:,} ({pct:.2f}%)",
            ha="left",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color=TEXT_COLOR,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8, fontweight="bold")
    ax.set_xlabel("Số lượng bản ghi", fontsize=9.6, fontweight="bold")
    ax.set_title(
        "Phân loại kết quả đối chiếu giữa Signature Detector và Anomaly Detector\n"
        f"Làm nổi bật các nhóm bất đồng giữa hai phương pháp (Tổng n={sum(counts):,})",
        fontsize=10.6,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    _add_source_footer(fig, f"{_DEFAULT_SOURCE_NOTE} | Đối chiếu Signature vs Anomaly trên Tập Test")
    return fig
