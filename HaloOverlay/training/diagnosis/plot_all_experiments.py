"""SoundCompass 전체 실험 데이터 시각화 스크립트 (12종 종합 차트 생성).

Reads verified JSON/CSV results under HaloOverlay/training/diagnosis/ and outputs
clean, high-DPI Korean editorial charts under Docs/charts/.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DIAG = Path(__file__).resolve().parent
OUT_DIR = DIAG.parents[2] / "Docs" / "charts"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean editorial styling with Korean font support
plt.rcParams.update({
    "font.family": "Malgun Gothic",
    "axes.unicode_minus": False,
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.9,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.0,
    "figure.titlesize": 14.5,
    "figure.titleweight": "bold",
})

PAL = {
    "navy": "#1E3A8A",
    "blue": "#2563EB",
    "sky": "#0284C7",
    "teal": "#0D9488",
    "green": "#16A34A",
    "amber": "#D97706",
    "orange": "#EA580C",
    "red": "#DC2626",
    "purple": "#7C3AED",
    "slate": "#475569",
    "gray": "#94A3B8",
}


def load_json(name: str):
    return json.loads((DIAG / name).read_text(encoding="utf-8"))


def load_csv(name: str) -> list[dict]:
    with open(DIAG / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def style_ax(ax, grid_axis: str = "y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, alpha=0.8)
    ax.set_axisbelow(True)


def save_fig(fig, fname: str):
    out = OUT_DIR / fname
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="#FFFFFF", pad_inches=0.22)
    plt.close(fig)
    print(f"Saved {out.name} ({out.stat().st_size / 1024:.1f} KB)")


def pct(v: float) -> float:
    return float(v) * 100.0


# ---------------------------------------------------------------------------
# 1. Model Evolution on data_test2 (binaural / pan / sadie)
# ---------------------------------------------------------------------------
def plot_01_model_evolution():
    base = {r["name"]: r for r in load_json("gpu_baselines.json")}
    exp_a = {r["name"]: r for r in load_json("gpu_exp_a_fusion.json")}
    exp_c = {r["name"]: r in load_json("gpu_exp_c_clap_ft.json") and r or r for r in load_json("gpu_exp_c_clap_ft.json")}
    exp_d = {r["name"]: r for r in load_json("gpu_exp_d_ensemble.json")}
    seld_v2_ab = load_json("seld_2026_ab_v2.json")["systems"]
    v3 = load_json("v3_comprehensive_ab.json")["tier1_strong_stereo"]
    v4 = load_json("v4_all9_ab.json")["part_b_stereo_v4"]

    entries = [
        ("mn10_short\n(단축 1s)", pct(base["head_efficientat_mn10_short"]["bin_all"]), pct(base["head_efficientat_mn10_short"]["pan_all"]), pct(base["head_efficientat_mn10_short"]["sadie_all"]), pct(base["head_efficientat_mn10_short"]["bin_macro_f1"])),
        ("mn10_game\n(초기 기본)", pct(base["head_efficientat_mn10_game"]["bin_all"]), pct(base["head_efficientat_mn10_game"]["pan_all"]), pct(base["head_efficientat_mn10_game"]["sadie_all"]), pct(base["head_efficientat_mn10_game"]["bin_macro_f1"])),
        ("CLAP_game\n(대조 백본)", pct(base["head_clap_general_game"]["bin_all"]), pct(base["head_clap_general_game"]["pan_all"]), pct(base["head_clap_general_game"]["sadie_all"]), pct(base["head_clap_general_game"]["bin_macro_f1"])),
        ("Fusion\nCLAP+EAT", pct(exp_a["fusion_clap_eat_cal"]["bin_all"]), pct(exp_a["fusion_clap_eat_cal"]["pan_all"]), pct(exp_a["fusion_clap_eat_cal"]["sadie_all"]), pct(exp_a["fusion_clap_eat_cal"]["bin_macro_f1"])),
        ("CLAP FT\n(파인튜닝)", pct(exp_c["clap_general_ft_cal"]["bin_all"]), pct(exp_c["clap_general_ft_cal"]["pan_all"]), pct(exp_c["clap_general_ft_cal"]["sadie_all"]), pct(exp_c["clap_general_ft_cal"]["bin_macro_f1"])),
        ("GPU Ensemble\n(mn10+CLAP)", pct(exp_d["fusion_ft_mlp"]["bin_all"]), pct(exp_d["fusion_ft_mlp"]["pan_all"]), pct(exp_d["fusion_ft_mlp"]["sadie_all"]), pct(exp_d["fusion_ft_mlp"]["bin_macro_f1"])),
        ("Frame SELD v1\n(mn10 2.9ms)", pct(seld_v2_ab["3_frame_stereo_seld"]["test2"]["binaural"]["overall_acc"]), pct(seld_v2_ab["3_frame_stereo_seld"]["test2"]["pan"]["overall_acc"]), pct(seld_v2_ab["3_frame_stereo_seld"]["test2"]["sadie"]["overall_acc"]), pct(seld_v2_ab["3_frame_stereo_seld"]["test2"]["binaural"]["macro_f1"])),
        ("Frame SELD v2\n(mn40 4.0ms)", pct(v4["frame_stereo_seld_v2"]["test2"]["binaural"]["overall_acc"]), pct(v4["frame_stereo_seld_v2"]["test2"]["pan"]["overall_acc"]), pct(v4["frame_stereo_seld_v2"]["test2"]["sadie"]["overall_acc"]), pct(v4["frame_stereo_seld_v2"]["test2"]["binaural"]["macro_f1"])),
        ("Hybrid SELD\n(1세대+SELD)", pct(seld_v2_ab["4_head_hybrid_seld"]["test2"]["binaural"]["overall_acc"]), pct(seld_v2_ab["4_head_hybrid_seld"]["test2"]["pan"]["overall_acc"]), pct(seld_v2_ab["4_head_hybrid_seld"]["test2"]["sadie"]["overall_acc"]), pct(seld_v2_ab["4_head_hybrid_seld"]["test2"]["binaural"]["macro_f1"])),
        ("Strong Ens\n(EAT+mn40)", pct(v3["head_strong_ensemble_plus_gcc"]["test2"]["binaural"]["overall_acc"]), pct(v3["head_strong_ensemble_plus_gcc"]["test2"]["pan"]["overall_acc"]), pct(v3["head_strong_ensemble_plus_gcc"]["test2"]["sadie"]["overall_acc"]), pct(v3["head_strong_ensemble_plus_gcc"]["test2"]["binaural"]["macro_f1"])),
        ("Strong Hybrid\n(v4 최강조합)", pct(v4["head_strong_hybrid_seld_v1"]["test2"]["binaural"]["overall_acc"]), pct(v4["head_strong_hybrid_seld_v1"]["test2"]["pan"]["overall_acc"]), pct(v4["head_strong_hybrid_seld_v1"]["test2"]["sadie"]["overall_acc"]), pct(v4["head_strong_hybrid_seld_v1"]["test2"]["binaural"]["macro_f1"])),
    ]

    labels = [e[0] for e in entries]
    b_vals = [e[1] for e in entries]
    p_vals = [e[2] for e in entries]
    s_vals = [e[3] for e in entries]
    f1_vals = [e[4] for e in entries]

    x = np.arange(len(labels))
    w = 0.25

    fig, ax = plt.subplots(figsize=(14.5, 6.4))
    style_ax(ax, "y")
    r1 = ax.bar(x - w, b_vals, w, label="data_test2_binaural (전체 정확도 %)", color=PAL["blue"], alpha=0.92)
    r2 = ax.bar(x, p_vals, w, label="data_test2_pan (패닝 정확도 %)", color=PAL["teal"], alpha=0.88)
    r3 = ax.bar(x + w, s_vals, w, label="data_test2_sadie (SADIE HRTF 정확도 %)", color=PAL["sky"], alpha=0.82)
    line = ax.plot(x, f1_vals, color=PAL["orange"], marker="o", lw=2.3, ms=6.5, label="Binaural Macro-F1 (%)", zorder=5)

    for idx, val in enumerate(b_vals):
        ax.text(x[idx] - w, val + 0.8, f"{val:.1f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=PAL["navy"])
    for idx, val in enumerate(f1_vals):
        ax.text(x[idx], val - 3.3, f"{val:.1f}", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#9A3412",
                bbox=dict(boxstyle="round,pad=0.15", fc="#FFF7ED", ec="none", alpha=0.85))

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(28, 72)
    ax.set_ylabel("정확도 / Macro-F1 (%)")
    ax.set_title("SoundCompass 모델 세대별 성능 진화 (data_test2 3종 각 960장면, 총 2,880장면)")
    ax.legend(loc="upper left", ncol=4, frameon=True, facecolor="#F8FAFC")
    fig.text(0.5, 0.01, "출처: gpu_baselines.json, gpu_exp_*.json, seld_2026_ab_v2.json, v3_comprehensive_ab.json, v4_all9_ab.json", ha="center", fontsize=8.5, color=PAL["slate"])
    save_fig(fig, "01_model_evolution_test2.png")


# ---------------------------------------------------------------------------
# 2. Pareto Frontier: Latency vs Accuracy & Macro-F1 (VRAM bubble)
# ---------------------------------------------------------------------------
def plot_02_pareto_latency():
    pts = [
        ("mn10_short", 1.35, 49.8, 40.6, 33, PAL["gray"], (-8, -32), (-10, 14)),
        ("mn10_game", 1.70, 50.5, 42.1, 75, PAL["slate"], (-8, 16), (-6, 18)),
        ("Frame SELD v1", 2.96, 45.7, 39.7, 63, PAL["teal"], (16, -6), (18, -10)),
        ("Frame SELD v2", 3.97, 49.9, 40.7, 309, PAL["sky"], (22, 12), (24, 14)),
        ("Hybrid SELD (v3)", 11.13, 61.0, 52.1, 837, PAL["blue"], (-25, -26), (-22, -24)),
        ("Strong Hybrid (v4)", 12.45, 64.3, 55.4, 1525, PAL["navy"], (14, 10), (14, 10)),
        ("Strong Ens (그래프)", 9.11, 64.2, 54.8, 1480, PAL["green"], (-86, 12), (-86, 12)),
        ("GPU Ens + GCC", 33.37, 61.4, 48.4, 800, PAL["amber"], (-82, -16), (-76, -18)),
        ("CLAP_game", 31.75, 53.3, 43.1, 857, PAL["orange"], (-58, 13), (-54, 13)),
        ("Strong Ens + GCC", 34.27, 64.2, 54.8, 1480, PAL["red"], (-88, 14), (-88, 14)),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6.2), sharex=True)
    for ax, idx, ylabel, title in [
        (axes[0], 2, "data_test2_binaural Overall Acc (%)", "(A) 추론 지연(ms) vs 전체 정확도 (버블 크기 = VRAM)"),
        (axes[1], 3, "data_test2_binaural Macro-F1 (%)", "(B) 추론 지연(ms) vs Macro-F1 (클래스 균형)"),
    ]:
        style_ax(ax, "both")
        ax.axvline(15.0, color=PAL["teal"], ls=":", lw=1.6, label="실시간 목표 상한 (15 ms)")
        ax.axvspan(0, 15.0, color="#ECFDF5", alpha=0.45)
        for name, lat, acc, f1, vram, col, off_a, off_b in pts:
            val = acc if idx == 2 else f1
            offset = off_a if idx == 2 else off_b
            ax.scatter(lat, val, s=max(70, vram * 0.40), color=col, alpha=0.84, edgecolors="#0F172A", linewidth=1.0, zorder=4)
            ax.annotate(
                f"{name}\n({lat:.1f}ms, {vram}MB)", (lat, val), xytext=offset, textcoords="offset points",
                fontsize=7.8, fontweight="bold", color="#0F172A",
                arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7, shrinkA=0, shrinkB=4),
            )
        ax.set_xlabel("CUDA k=1 추론 지연 시간 (ms/hop, 낮을수록 빠름)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(-2.0, 40.5)
        ax.set_ylim(37, 69 if idx == 2 else 60)
        ax.legend(loc="lower right", frameon=True)

    fig.suptitle("추론 속도 · 정확도 · VRAM 파레토 프론티어 (RTX 4070 Ti SUPER CUDA)", y=1.02)
    save_fig(fig, "02_pareto_accuracy_latency_vram.png")


# ---------------------------------------------------------------------------
# 3. Spatial Azimuth, Distance MAE & Zero-Target FPR
# ---------------------------------------------------------------------------
def plot_03_spatial_and_zt():
    s2 = load_json("seld_2026_ab_v2.json")["systems"]
    v4 = load_json("v4_all9_ab.json")["part_b_stereo_v4"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))

    # A: Single & Multi Azimuth MAE
    ax = axes[0]
    style_ax(ax, "y")
    models = ["GCC-PHAT\n(비학습)", "SELD v1\n(mn10)", "SELD v2\n(mn40)", "Hybrid\n(v3)", "Strong Hybrid\n(v4)"]
    az1 = [18.53, 12.22, 15.82, 12.01, 11.33]
    azm = [50.55, 37.22, 37.84, 34.49, 35.63]
    x = np.arange(len(models))
    w = 0.35
    ax.bar(x - w/2, az1, w, label="단일 음원 Az MAE (°)", color=PAL["blue"])
    ax.bar(x + w/2, azm, w, label="다중 음원 Az MAE (°)", color=PAL["orange"])
    for i, (a, b) in enumerate(zip(az1, azm)):
        ax.text(x[i] - w/2, a + 0.8, f"{a:.1f}°", ha="center", fontsize=8, fontweight="bold")
        ax.text(x[i] + w/2, b + 0.8, f"{b:.1f}°", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontsize=8.5)
    ax.set_ylim(0, 60)
    ax.set_ylabel("방위각 오차 MAE (°, 낮을수록 정밀)")
    ax.set_title("(A) Binaural 방위각 오차 비교")
    ax.legend(loc="upper right", fontsize=8.5)

    # B: Distance MAE across 3 layouts
    ax = axes[1]
    style_ax(ax, "y")
    d_models = ["SELD v1", "SELD v2", "Hybrid (v3)", "Strong Hybrid (v4)"]
    d_bin = [s2["3_frame_stereo_seld"]["test2"]["binaural"]["dist_mae"], v4["frame_stereo_seld_v2"]["test2"]["binaural"]["dist_mae"], s2["4_head_hybrid_seld"]["test2"]["binaural"]["dist_mae"], v4["head_strong_hybrid_seld_v1"]["test2"]["binaural"]["dist_mae"]]
    d_pan = [s2["3_frame_stereo_seld"]["test2"]["pan"]["dist_mae"], v4["frame_stereo_seld_v2"]["test2"]["pan"]["dist_mae"], s2["4_head_hybrid_seld"]["test2"]["pan"]["dist_mae"], v4["head_strong_hybrid_seld_v1"]["test2"]["pan"]["dist_mae"]]
    d_sad = [s2["3_frame_stereo_seld"]["test2"]["sadie"]["dist_mae"], v4["frame_stereo_seld_v2"]["test2"]["sadie"]["dist_mae"], s2["4_head_hybrid_seld"]["test2"]["sadie"]["dist_mae"], v4["head_strong_hybrid_seld_v1"]["test2"]["sadie"]["dist_mae"]]
    xd = np.arange(len(d_models))
    wd = 0.25
    ax.bar(xd - wd, d_bin, wd, label="Binaural (m)", color=PAL["teal"])
    ax.bar(xd, d_pan, wd, label="Pan (m)", color=PAL["sky"])
    ax.bar(xd + wd, d_sad, wd, label="SADIE (m)", color=PAL["purple"])
    for i in range(len(xd)):
        ax.text(xd[i] - wd, d_bin[i] + 0.15, f"{d_bin[i]:.2f}", ha="center", fontsize=7.8, fontweight="bold")
        ax.text(xd[i], d_pan[i] + 0.15, f"{d_pan[i]:.2f}", ha="center", fontsize=7.8)
        ax.text(xd[i] + wd, d_sad[i] + 0.15, f"{d_sad[i]:.2f}", ha="center", fontsize=7.8)
    ax.set_xticks(xd)
    ax.set_xticklabels(d_models, fontsize=8.5)
    ax.set_ylim(0, 10.8)
    ax.set_ylabel("거리 추정 오차 MAE (m, GCC-PHAT=모형없음)")
    ax.set_title("(B) 3D SELD 거리 추정 오차 (1–34 m 범위)")
    ax.legend(loc="upper right", fontsize=8.5)

    # C: Zero-Target False Positive Rate drop
    ax = axes[2]
    style_ax(ax, "y")
    zt_names = ["mn10\n(No Gate)", "GPU Ens\n(No Gate)", "Strong Ens\n(No Gate)", "SELD v2\n(SAD Gate)", "Hybrid v3\n(SAD Gate)", "Strong Hyb\n(SAD Gate)"]
    zt_vals = [
        pct(s2["1_eat_game_plus_gcc"]["val"]["zt_fpr"]),
        pct(s2["2_gpu_ensemble_plus_gcc"]["val"]["zt_fpr"]),
        pct(load_json("v3_comprehensive_ab.json")["tier1_strong_stereo"]["head_strong_ensemble_plus_gcc"]["val"]["zt_fpr"]),
        pct(v4["frame_stereo_seld_v2"]["val"]["zt_fpr"]),
        pct(s2["4_head_hybrid_seld"]["val"]["zt_fpr"]),
        pct(v4["head_strong_hybrid_seld_v1"]["val"]["zt_fpr"]),
    ]
    colors = [PAL["red"], PAL["red"], PAL["amber"], PAL["teal"], PAL["green"], PAL["navy"]]
    xz = np.arange(len(zt_names))
    ax.bar(xz, zt_vals, 0.56, color=colors, alpha=0.9)
    for i, val in enumerate(zt_vals):
        ax.text(xz[i], val + 1.5, f"{val:.1f}%", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xz)
    ax.set_xticklabels(zt_names, fontsize=8.0, rotation=15, ha="right")
    ax.set_ylim(0, 86)
    ax.set_ylabel("배경 소음 오탐률 zt_fpr (%, 낮을수록 우수)")
    ax.set_title("(C) Zero-Target SAD 배경 오탐률 감소")

    fig.suptitle("공간 음향(방위각·거리) 정확도 및 Zero-Target 오탐 억제 비교", y=1.03)
    save_fig(fig, "03_spatial_az_dist_ztfpr.png")


# ---------------------------------------------------------------------------
# 4. collect_map Real UE Session: OnsetGate vs Streaming A/B
# ---------------------------------------------------------------------------
def plot_04_collect_map_streaming():
    v3 = load_json("v3_comprehensive_ab.json")
    s2 = load_json("seld_2026_ab_v2.json")["systems"]
    st = v3["streaming_ab"]
    t1 = v3["tier1_strong_stereo"]
    cf4 = load_json("v4_all9_ab.json")["part_d_causal_sweep"]["cf_4"]

    rows = [
        ("mn10_game\n(OnsetGate)", s2["1_eat_game_plus_gcc"]["real_session"]["fair_180s"]),
        ("GPU Ens\n(OnsetGate)", s2["2_gpu_ensemble_plus_gcc"]["real_session"]["fair_180s"]),
        ("Hybrid SELD\n(OnsetGate)", st["hybrid_onset_hop0.1"]["fair_180s"]),
        ("Hybrid SELD\n(--streaming 0.1)", st["hybrid_streaming_hop0.1"]["fair_180s"]),
        ("Hybrid SELD\n(--streaming 0.05)", st["hybrid_streaming_hop0.05"]["fair_180s"]),
        ("Strong Hybrid\n(OnsetGate)", t1["head_strong_hybrid_seld"]["collect_map"]["fair_180s"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))

    # Panel A: R / P / F1 / cls_acc (excl other) + SELD v2 cf=4 highlight
    ax = axes[0]
    style_ax(ax, "y")
    names = [r[0] for r in rows] + ["SELD v2\n(--streaming cf=4)"]
    f1s = [pct(r[1]["f1"]) for r in rows] + [pct(cf4["collect_map_fair180_f1"])]
    precs = [pct(r[1]["precision"]) for r in rows] + [pct(cf4["collect_map_fair180_precision"])]
    recs = [pct(r[1]["recall"]) for r in rows] + [pct(cf4["collect_map_fair180_recall"])]
    clss = [pct(r[1]["class_acc_excl_other"]) for r in rows] + [pct(cf4["collect_map_fair180_class_acc"])]

    x = np.arange(len(names))
    w = 0.2
    ax.bar(x - 1.5*w, recs, w, label="Recall (%)", color=PAL["sky"])
    ax.bar(x - 0.5*w, precs, w, label="Precision (%)", color=PAL["teal"])
    ax.bar(x + 0.5*w, f1s, w, label="검출 F1 (%)", color=PAL["navy"])
    ax.bar(x + 1.5*w, clss, w, label="매칭 클래스 정확도 (%)", color=PAL["orange"])
    for i in range(len(names)):
        ax.text(x[i] + 0.5*w, f1s[i] + 1.0, f"{f1s[i]:.1f}", ha="center", fontsize=7.5, fontweight="bold", color=PAL["navy"])
        ax.text(x[i] + 1.5*w, clss[i] + 1.0, f"{clss[i]:.1f}", ha="center", fontsize=7.5, fontweight="bold", color="#9A3412")
    ax.set_xticks(x)
    ax.set_xticklabels(names, fontsize=8.0, rotation=16, ha="right")
    ax.set_ylim(0, 86)
    ax.set_ylabel("백분율 (%)")
    ax.set_title("(A) 실전 녹음(collect_map 180s) OnsetGate vs --streaming")
    ax.legend(loc="upper left", ncol=2, fontsize=8.3)

    # Panel B: Footstep & GlassBreak correct counts + absent_class_fps
    ax = axes[1]
    style_ax(ax, "y")
    foot = [r[1]["key_classes"]["Footstep"]["correct"] if "key_classes" in r[1] else r[1]["Footstep"]["n_correct"] for r in rows]
    glass = [r[1]["key_classes"]["GlassBreak"]["correct"] if "key_classes" in r[1] else r[1]["GlassBreak"]["n_correct"] for r in rows]
    absent = [r[1]["absent_class_fps"] for r in rows]

    xb = np.arange(len(rows))
    ax.bar(xb - 0.18, foot, 0.36, label="Footstep 정답 수 (/340)", color=PAL["green"])
    ax.bar(xb + 0.18, glass, 0.36, label="GlassBreak 정답 수 (/44)", color=PAL["purple"])
    ax2 = ax.twinx()
    ax2.plot(xb, absent, color=PAL["red"], marker="s", lw=2.0, ms=6, label="부재 클래스 오탐 (건, 우축)")
    for i, (fv, gv, ab) in enumerate(zip(foot, glass, absent)):
        ax.text(xb[i] - 0.18, max(3.5, fv * 0.55), f"{fv}", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
        ax.text(xb[i] + 0.18, gv + 1.5, f"{gv}", ha="center", fontsize=8.5, fontweight="bold", color="#5B21B6")
        ax2.text(xb[i], ab + 14, f"{ab}", ha="center", fontsize=8.2, color=PAL["red"], fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.12", fc="#FFFFFF", ec="none", alpha=0.8))

    ax.set_xticks(xb)
    ax.set_xticklabels([r[0] for r in rows], fontsize=8.0, rotation=16, ha="right")
    ax.set_ylim(0, 88)
    ax2.set_ylim(0, 440)
    ax.set_ylabel("정확히 탐지된 이벤트 수")
    ax2.set_ylabel("부재 클래스 오탐 수 (absent_class_fps)", color=PAL["red"])
    ax.set_title("(B) 핵심 난제 클래스 탐지 수 & 오탐 비교")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2)

    fig.suptitle("실제 UE 믹스 세션(collect_map 180s) 스트리밍 모드 개선 효과", y=1.02)
    save_fig(fig, "04_collect_map_streaming_ab.png")


# ---------------------------------------------------------------------------
# 5. 7.1 Surround Benchmark (data71 + collect_test 8ch + UDP Smoke)
# ---------------------------------------------------------------------------
def plot_05_surround71():
    pc = load_json("v4_all9_ab.json")["part_c_surround71_and_udp"]
    d71 = pc["data71"]
    ct8 = pc["collect_test_8ch_clips"]
    udp = pc["collect_test_8ch_udp_smoke_120s"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6))

    # Panel A: data71 (Pure Synth, Zero Leakage)
    ax = axes[0]
    style_ax(ax, "y")
    metrics = ["single_acc", "bg_acc", "multi_acc", "overall_acc", "macro_f1"]
    m_labels = ["Single (%)", "BG Noise (%)", "Multi Overlap (%)", "Overall Acc (%)", "Macro-F1 (%)"]
    seld_v = [pct(d71["frame_surround71_seld"][m]) for m in metrics]
    heur_v = [pct(d71["heuristic_surround_peaks_plus_eat"][m]) for m in metrics]
    hyb_v = [pct(d71["head_surround71_hybrid_synth"][m]) for m in metrics]

    x = np.arange(len(metrics))
    w = 0.25
    ax.bar(x - w, seld_v, w, label="frame_surround71_seld 단독 (순수합성)", color=PAL["gray"])
    ax.bar(x, heur_v, w, label="기존 물리 휴리스틱 (peaks+steer+EAT)", color=PAL["teal"])
    ax.bar(x + w, hyb_v, w, label="head_surround71_hybrid (물리+AI+거리)", color=PAL["navy"])
    for i in range(len(metrics)):
        ax.text(x[i] - w, seld_v[i] + 1.1, f"{seld_v[i]:.1f}", ha="center", fontsize=7.8)
        ax.text(x[i], heur_v[i] + 1.1, f"{heur_v[i]:.1f}", ha="center", fontsize=7.8, color="#0F766E", fontweight="bold")
        ax.text(x[i] + w, hyb_v[i] + 1.1, f"{hyb_v[i]:.1f}", ha="center", fontsize=8.0, color=PAL["navy"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.8)
    ax.set_ylim(0, 105)
    ax.set_ylabel("정확도 / Macro-F1 (%)")
    ax.set_title("(A) 7.1 무누수 벤치마크 data71 (600장면 / 904이벤트)")
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel B: Real 8ch collect_test (315 events) UE domain adaptation + UDP summary box
    ax = axes[1]
    style_ax(ax, "y")
    c_names = ["SELD 7.1\n(순수합성)", "SELD 7.1 UE\n(실녹음 적응)", "7.1 Hybrid\n(순수합성)", "7.1 Hybrid\n(UE 적응)"]
    c_keys = ["frame_surround71_seld_synth", "frame_surround71_seld_ue", "head_surround71_hybrid_synth", "head_surround71_hybrid_ue"]
    top1s = [pct(ct8[k]["top1"]) for k in c_keys]
    mf1s = [pct(ct8[k]["macro_f1"]) for k in c_keys]
    azs = [ct8[k]["az_mae_360"] for k in c_keys]

    xb = np.arange(len(c_names))
    ax.bar(xb - 0.18, top1s, 0.36, label="Top-1 정확도 (%)", color=PAL["blue"])
    ax.bar(xb + 0.18, mf1s, 0.36, label="Macro-F1 (%)", color=PAL["amber"])
    for i, (t1, mf, az) in enumerate(zip(top1s, mf1s, azs)):
        ax.text(xb[i] - 0.18, t1 + 1.1, f"{t1:.1f}%\n(az {az:.1f}°)", ha="center", fontsize=7.8, fontweight="bold", color=PAL["navy"])
        ax.text(xb[i] + 0.18, mf + 1.1, f"{mf:.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#92400E")

    ax.annotate(
        f"8ch 실제 UE 120s UDP 리플레이 스모크\n"
        f"• 패킷 {udp['udp_packets']:,}개 (100% 7.1 surround, 전후혼동 0%)\n"
        f"• Recall {pct(udp['recall']):.1f}% | Class Acc {pct(udp['class_acc']):.1f}%\n"
        f"• 360° 방위각 오차 {udp['az_mae']:.2f}° | 홉 {udp['mean_hop_ms']:.1f} ms",
        xy=(0.02, 0.74), xycoords="axes fraction",
        fontsize=8.3, color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.45", fc="#EFF6FF", ec=PAL["blue"], lw=1.2)
    )
    ax.set_xticks(xb)
    ax.set_xticklabels(c_names, fontsize=8.8)
    ax.set_ylim(0, 74)
    ax.set_ylabel("정확도 / Macro-F1 (%)")
    ax.set_title("(B) 실제 8ch UE 녹음 surround71/collect_test (N=315) 도메인 적응")
    ax.legend(loc="upper right", fontsize=8.3)

    fig.suptitle("7.1 서라운드 8채널 성능 (합성 data71 + 실제 8ch UE 녹음 + UDP 스모크)", y=1.02)
    save_fig(fig, "05_surround71_benchmark.png")


# ---------------------------------------------------------------------------
# 6. Separation Reality Check: SI-SDR vs Downstream Classification & Latency
# ---------------------------------------------------------------------------
def plot_06_separation():
    n_train = load_json("neural_sep_train_metrics.json")["val_sisdri"]
    v3_jss = load_json("v3_comprehensive_ab.json")["jss_ab"]
    v4_tse = load_json("v4_all9_ab.json")["part_b_stereo_v4"]["spatial_tse_vs_dsp"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))

    # Panel A: SI-SDRi / SI-SDR waveform separation gains
    ax = axes[0]
    style_ax(ax, "y")
    s_labels = ["SuDoRM-RF\n(동방향 2음원 SI-SDRi)", "SuDoRM-RF\n(이방향 2음원 SI-SDRi)", "SuDoRM-RF\n(3음원 SI-SDRi)", "SpatialTSE UNet\n(합성 val SI-SDR 향상)"]
    s_vals = [n_train["2src_same"], n_train["2src_diff"], n_train["3src"], 10.36 - (-0.75)]
    cols = [PAL["sky"], PAL["blue"], PAL["teal"], PAL["purple"]]
    xs = np.arange(len(s_labels))
    ax.bar(xs, s_vals, 0.52, color=cols, alpha=0.9)
    for i, val in enumerate(s_vals):
        lbl = f"+{val:.2f} dB" if i < 3 else "+11.11 dB\n(-0.75→+10.36)"
        ax.text(xs[i], val + 0.25, lbl, ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(s_labels, fontsize=8.5)
    ax.set_ylim(0, 13.5)
    ax.set_ylabel("파형 분리 개선량 (dB)")
    ax.set_title("(A) 신경망 음원 분리기 자체 파형 복원(SI-SDR) 성능")

    # Panel B: Downstream classification & latency tradeoff
    ax = axes[1]
    style_ax(ax, "y")
    comp_labels = [
        "test2 multi\nDSP TF마스크", "test2 multi\nSpatialTSE",
        "collect_map\n미분리 (EAT)", "collect_map\nStage2 단순분리", "collect_map\n--jss 결합학습",
    ]
    acc_vals = [
        pct(v4_tse["dsp_test2_multi"]["multi_acc"]),
        pct(v4_tse["tse_test2_multi"]["multi_acc"]),
        pct(v3_jss["unseparated_eat"]["collect_map_fair_180s"]["class_acc_excl_other"]),
        pct(v3_jss["stage2_neural_sep_plus_eat"]["collect_map_fair_180s"]["class_acc_excl_other"]),
        pct(v3_jss["jss_sep_sed_plus_eat"]["collect_map_fair_180s"]["class_acc_excl_other"]),
    ]
    lat_vals = [1.5, v4_tse["latency"]["k3_ms"], v3_jss["unseparated_eat"]["collect_map_fair_180s"]["mean_hop_ms"], v3_jss["stage2_neural_sep_plus_eat"]["collect_map_fair_180s"]["mean_hop_ms"], v3_jss["jss_sep_sed_plus_eat"]["collect_map_fair_180s"]["mean_hop_ms"]]
    xc = np.arange(len(comp_labels))
    bar_cols = [PAL["green"], PAL["red"], PAL["slate"], PAL["amber"], PAL["blue"]]
    ax.bar(xc, acc_vals, 0.5, color=bar_cols, alpha=0.88, label="분류 정확도 (%)")
    ax2 = ax.twinx()
    ax2.plot(xc, lat_vals, color="#111827", marker="D", lw=2.0, ms=6, label="평균 지연 (ms, 우축)")
    for i, (a, l) in enumerate(zip(acc_vals, lat_vals)):
        ax.text(xc[i], max(6.0, a * 0.5), f"{a:.1f}%", ha="center", va="center", fontsize=8.8, fontweight="bold", color="white")
        ax2.text(xc[i], l + 2.2, f"{l:.1f}ms", ha="center", fontsize=8.3, color="#111827", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.14", fc="#FFFFFF", ec="none", alpha=0.85))
    ax.set_xticks(xc)
    ax.set_xticklabels(comp_labels, fontsize=8.2)
    ax.set_ylim(0, 84)
    ax2.set_ylim(0, 56)
    ax.set_ylabel("다운스트림 분류 정확도 (%)")
    ax2.set_ylabel("처리 지연 시간 (ms/hop)")
    ax.set_title("(B) 실제 분류 정확도 & 연산비용: 2ch에선 DSP가 신경망을 압도")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.2)

    fig.suptitle("음원 분리 기법 비교 (파형 복원 SI-SDR vs 실제 다운스트림 분류 성능)", y=1.02)
    save_fig(fig, "06_separation_jss_tse_ab.png")


# ---------------------------------------------------------------------------
# 7. GPU Inference Acceleration (Eager vs compile vs Manual CUDAGraph)
# ---------------------------------------------------------------------------
def plot_07_gpu_accel():
    pa = load_json("v4_all9_ab.json")["part_a_gpu_accel"]
    mods = [("head_strong_ensemble", "head_strong_ensemble\n(EAT-large+mn40)"), ("frame_stereo_seld_v2", "frame_stereo_seld_v2\n(mn40+FDY+SDPA)"), ("spatial_tse", "SpatialTSE\n(FiLM CRM UNet)")]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), sharey=True)
    for ax, batch_key, title in [
        (axes[0], "k1_ms", "(A) 단일 창 k=1 추론 지연 단축 (ms)"),
        (axes[1], "k3_ms", "(B) 다중 빔 배치 k=3 추론 지연 단축 (ms)"),
    ]:
        style_ax(ax, "y")
        eager = [pa[m[0]][f"eager_{batch_key}"] for m in mods]
        comp = [pa[m[0]][f"compile_cudagraphs_{batch_key}"] for m in mods]
        manual = [pa[m[0]][f"manual_graph_{batch_key}"] for m in mods]

        x = np.arange(len(mods))
        w = 0.25
        ax.bar(x - w, eager, w, label="Eager PyTorch AMP", color=PAL["gray"])
        ax.bar(x, comp, w, label="torch.compile(cudagraphs)", color=PAL["amber"])
        ax.bar(x + w, manual, w, label="Manual CUDAGraph + SDPA", color=PAL["green"])
        for i in range(len(mods)):
            sp = eager[i] / manual[i]
            ax.text(x[i] - w, eager[i] + 0.5, f"{eager[i]:.2f}", ha="center", fontsize=8.2)
            ax.text(x[i], comp[i] + 0.5, f"{comp[i]:.2f}", ha="center", fontsize=8.2)
            ax.text(x[i] + w, manual[i] + 0.5, f"{manual[i]:.2f}ms\n({sp:.2f}x↑)", ha="center", fontsize=8.2, fontweight="bold", color="#166534")
        ax.set_xticks(x)
        ax.set_xticklabels([m[1] for m in mods], fontsize=9.0)
        ax.set_ylabel("추론 지연 시간 (ms)")
        ax.set_title(title)
        ax.set_ylim(0, 30)
        ax.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("GPU 추론 가속 벤치마크 (Fused SDPA + 수동 CUDA Graph, 최대 수치 오차 = 0.0)", y=1.02)
    save_fig(fig, "07_gpu_acceleration_cudagraph.png")


# ---------------------------------------------------------------------------
# 8. Per-Class Accuracy Heatmap (h7_per_class.csv) + collect_test per-class
# ---------------------------------------------------------------------------
def plot_08_per_class():
    rows = load_csv("h7_per_class.csv")
    classes = [r["cls"] for r in rows]
    cols = ["efficientat_mn10", "panns_cnn14", "eat", "clap_general", "head_efficientat_mn10", "head_clap_general"]
    col_names = ["mn10\n(Zero-shot)", "PANNs\nCNN14", "EAT\n(AS2M)", "CLAP\n(Zero-shot)", "mn10\n게임헤드", "CLAP\n게임헤드"]
    mat = np.array([[pct(float(r[c])) for c in cols] for r in rows], dtype=float)

    base = {r["name"]: r for r in load_json("gpu_baselines.json")}
    exp_d = {r["name"]: r for r in load_json("gpu_exp_d_ensemble.json")}
    c12 = sorted(base["head_efficientat_mn10_game"]["collect_per_class_1s"].keys())

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 6.8), gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.34})

    # Heatmap
    ax = axes[0]
    im = ax.imshow(mat, cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(np.arange(len(col_names)))
    ax.set_xticklabels(col_names, fontsize=8.5)
    ax.set_yticks(np.arange(len(classes)))
    ax.set_yticklabels(classes, fontsize=9.0)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.0, color=("white" if v >= 58 else "#0F172A"), fontweight="bold")
    ax.set_title("(A) 16개 클래스 × 6개 모델 정확도 히트맵 (h7_per_class)")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, label="정확도 (%)")

    # collect_test 1s per-class
    ax = axes[1]
    style_ax(ax, "x")
    y = np.arange(len(c12))
    h = 0.26
    v_mn = [pct(base["head_efficientat_mn10_game"]["collect_per_class_1s"][k]) for k in c12]
    v_cl = [pct(base["head_clap_general_game"]["collect_per_class_1s"][k]) for k in c12]
    v_en = [pct(exp_d["fusion_ft_mlp"]["collect_per_class_1s"][k]) for k in c12]
    ax.barh(y + h, v_mn, h, label="mn10_game (62.8%)", color=PAL["sky"])
    ax.barh(y, v_cl, h, label="CLAP_game (60.7%)", color=PAL["amber"])
    ax.barh(y - h, v_en, h, label="GPU Ensemble FT (58.1%)", color=PAL["navy"])
    ax.set_yticks(y)
    ax.set_yticklabels(c12, fontsize=9.0)
    ax.invert_yaxis()
    ax.set_xlim(0, 112)
    ax.set_xlabel("실제 UE 단일 클립(collect_test 1s) 정확도 (%)")
    ax.set_title("(B) collect_test 클래스별 1초 정확도 비교 (MetalHit·Whoosh 취약점 확인)")
    ax.legend(loc="lower right", fontsize=8.5)

    fig.suptitle("클래스별 세부 인식 성능 분석 (합성 16클래스 & 실제 UE 클립)", y=1.01)
    save_fig(fig, "08_per_class_heatmap_and_collect.png")


# ---------------------------------------------------------------------------
# 9. 16x16 Confusion Matrix (h1_confusion_test2.csv)
# ---------------------------------------------------------------------------
def plot_09_confusion_matrix():
    rows = load_csv("h1_confusion_test2.csv")
    labels = [r["true"] for r in rows]
    raw = np.array([[float(r[c]) for c in labels] for r in rows], dtype=float)
    row_sums = raw.sum(axis=1, keepdims=True)
    norm = np.divide(raw, np.maximum(row_sums, 1.0)) * 100.0

    fig, ax = plt.subplots(figsize=(11.5, 9.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=40, ha="right", fontsize=8.8)
    ax.set_yticks(np.arange(len(labels)))
    ax.set_yticklabels(labels, fontsize=8.8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            cnt = int(raw[i, j])
            pct_v = norm[i, j]
            if cnt == 0:
                continue
            txt = f"{pct_v:.0f}%\n({cnt})" if i == j or pct_v >= 8.0 else f"{cnt}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7.2,
                    color=("white" if pct_v >= 52 else "#0F172A"), fontweight=("bold" if i == j else "normal"))
    ax.set_xlabel("예측 클래스 (Predicted)")
    ax.set_ylabel("실제 클래스 (Ground Truth)")
    ax.set_title("16×16 혼동 행렬 (h1_confusion_test2: 행 정규화 % 및 건수)")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03, label="비율 (%)")
    save_fig(fig, "09_confusion_matrix_test2.png")


# ---------------------------------------------------------------------------
# 10. Training Curves (h2_curves.csv) & Chunk Length / Latency (h3 & latency)
# ---------------------------------------------------------------------------
def plot_10_curves_and_chunk():
    c_rows = load_csv("h2_curves.csv")
    h3_rows = load_csv("h3_chunk_length.csv")
    lat_rows = load_csv("latency_chunk.csv")

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))

    # Panel A: h2_curves
    ax = axes[0]
    style_ax(ax, "both")
    for kind, col, label_prefix in [("mlp", PAL["navy"], "MLP 헤드"), ("linear", PAL["teal"], "Linear 헤드")]:
        sub = [r for r in c_rows if r["kind"] == kind]
        ep = [int(r["epoch"]) for r in sub]
        ax.plot(ep, [pct(float(r["val_top1"])) for r in sub], color=col, lw=2.1, marker="o", ms=3.5, label=f"{label_prefix} Val Top-1")
        ax.plot(ep, [pct(float(r["test_single"])) for r in sub], color=col, lw=1.7, ls="--", label=f"{label_prefix} Test Single")
        ax.plot(ep, [pct(float(r["test_single_bg"])) for r in sub], color=col, lw=1.4, ls=":", alpha=0.85, label=f"{label_prefix} Test Single+BG")
    ax.set_xlabel("학습 Epoch")
    ax.set_ylabel("정확도 (%)")
    ax.set_ylim(44.5, 66.5)
    ax.set_title("(A) 헤드 구조별 학습 곡선 (h2_curves: MLP vs Linear)")
    ax.legend(loc="lower left", ncol=2, fontsize=8.0, frameon=True, facecolor="#F8FAFC")

    # Panel B: h3_chunk_length + latency_chunk
    ax = axes[1]
    style_ax(ax, "y")
    chk = [f"{float(r['chunk_s']):g}s" for r in h3_rows]
    xh = np.arange(len(chk))
    for key, col, lbl in [
        ("single", PAL["blue"], "Single"), ("bg", PAL["amber"], "Background Noise"),
        ("multi_top1_in_set", PAL["green"], "Multi (in-set)"), ("occluded", PAL["red"], "Occluded (벽 차폐)")
    ]:
        ax.plot(xh, [pct(float(r[key])) for r in h3_rows], marker="o", lw=2.0, color=col, label=lbl)

    lat_str = "\n".join(f"• {r['backbone']} {float(r['chunk_s']):g}s: val {pct(float(r['val_top1'])):.1f}% (embed {float(r['embed_ms_mean']):.1f} ms)" for r in lat_rows[:4])
    ax.annotate(f"임베딩 창 길이별 효율 (latency_chunk):\n{lat_str}", xy=(0.03, 0.03), xycoords="axes fraction",
                fontsize=7.6, bbox=dict(boxstyle="round,pad=0.35", fc="#F8FAFC", ec="#CBD5E1"))
    ax.set_xticks(xh)
    ax.set_xticklabels(chk)
    ax.set_ylim(21, 73)
    ax.set_xlabel("오디오 분석 창 길이 (초)")
    ax.set_ylabel("정확도 (%)")
    ax.set_title("(B) 창 길이(1s/2s/4s) 및 음향 조건별 정확도 변화")
    ax.legend(loc="upper right", ncol=2, fontsize=8.2)

    fig.suptitle("학습 수렴 곡선 및 분석 창 길이·음향 조건 민감도", y=1.02)
    save_fig(fig, "10_training_curves_and_chunk_length.png")


# ---------------------------------------------------------------------------
# 11. Azimuth, Front-Back Coin Flip & Distance Cues (h4 / h5_h6 / h5_distance)
# ---------------------------------------------------------------------------
def plot_11_spatial_physics():
    h4 = load_csv("h4_azimuth.csv")
    fb = load_csv("h5_h6_frontback.csv")
    dc = load_csv("h5_distance_cues.csv")

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.2))

    # Panel A: h4_azimuth across key models & HRTF/pan layouts (acoustics=all)
    ax = axes[0]
    style_ax(ax, "y")
    sel_models = [
        ("gcc_phat", "GCC-PHAT"),
        ("dcase2025_seld", "DCASE25\nSELD"),
        ("einseld_einv2", "EINV2"),
        ("dspast", "DSpAST"),
        ("pseldnets_accdoa_htsat", "PSELDNets"),
        ("spatial_ast", "SpatialAST"),
    ]
    sub = [r for r in h4 if r["acoustics"] == "all"]
    sets = ["binaural", "pan", "sadie"]
    xa = np.arange(len(sel_models))
    wa = 0.25
    for idx_s, sname in enumerate(sets):
        vals = []
        for mk, _ in sel_models:
            match = [float(r["lat_mae"]) for r in sub if r["model"] == mk and r["set"] == sname]
            vals.append(match[0] if match else 0.0)
        ax.bar(xa + (idx_s - 1) * wa, vals, wa, label=sname, color=[PAL["blue"], PAL["teal"], PAL["amber"]][idx_s])
    ax.set_xticks(xa)
    ax.set_xticklabels([m[1] for m in sel_models], fontsize=8.0, rotation=14, ha="right")
    ax.set_ylim(0, 56)
    ax.set_ylabel("측면 방위각 오차 Lat MAE (°)")
    ax.set_title("(A) 주요 모델·HRTF별 측면 방위각 오차 (h4)")
    ax.legend(loc="upper right", ncol=3, fontsize=7.8)

    # Panel B: h5_h6_frontback proof (2ch coin flip)
    ax = axes[1]
    style_ax(ax, "y")
    mnames = [r["model"].replace("_cuda", "").replace("pseldnets_accdoa_htsat", "pseldnets").replace("einseld_einv2", "EINV2") for r in fb]
    fb_tot = [pct(float(r["fb_rate"])) for r in fb]
    fb_front = [pct(float(r["fb_on_front_gt"])) for r in fb]
    fb_rear = [pct(float(r["fb_on_rear_gt"])) for r in fb]
    xf = np.arange(len(mnames))
    wf = 0.26
    ax.axhline(50.0, color=PAL["red"], ls="--", lw=1.4, label="이론적 동전 던지기 (50%)")
    ax.bar(xf - wf, fb_tot, wf, label="전체 전후 오차율 (%)", color=PAL["navy"])
    ax.bar(xf, fb_front, wf, label="정면음 오차 (%)", color=PAL["sky"])
    ax.bar(xf + wf, fb_rear, wf, label="후면음 오차 (%)", color=PAL["orange"])
    for i, v in enumerate(fb_tot):
        y_pos = v * 0.55 if i % 2 == 1 else v * 0.45
        ax.text(xf[i] - wf, y_pos, f"{v:.0f}", ha="center", va="center", fontsize=6.8, fontweight="bold", color="white", rotation=90)
    ax.set_xticks(xf)
    ax.set_xticklabels(mnames, rotation=20, ha="right", fontsize=8.0)
    ax.set_ylim(0, 114)
    ax.set_ylabel("전후방 오인 비율 (%)")
    ax.set_title("(B) 2ch 스테레오 전후방 혼동 실측 (전 모델 ~50%)")
    ax.legend(loc="upper right", fontsize=7.5)

    # Panel C: h5_distance_cues scatter
    ax = axes[2]
    style_ax(ax, "both")
    ac_colors = {"dry": PAL["gray"], "atten": PAL["blue"], "room": PAL["teal"], "occluded": PAL["red"]}
    rng = np.random.default_rng(42)
    for ac in ("atten", "room", "occluded"):
        pts = [r for r in dc if r["acoustics"] == ac]
        if len(pts) > 350:
            sel = rng.choice(len(pts), 350, replace=False)
            pts = [pts[i] for i in sel]
        dists = [float(r["dist"]) for r in pts]
        lvls = [float(r["level_db"]) for r in pts]
        ax.scatter(dists, lvls, s=11, alpha=0.45, color=ac_colors[ac], label=ac)
    ax.set_xlabel("실제 음원 거리 (m)")
    ax.set_ylabel("청취 음압 레벨 (dBFS)")
    ax.set_title("(C) 거리 vs 음압 레벨 분포 (h5_distance_cues)")
    ax.legend(loc="upper right", markerscale=2.0, fontsize=8.5)

    fig.suptitle("공간 음향 물리 한계 진단: 방위각 · 2ch 전후방 혼동 · 거리 감쇠", y=1.03)
    save_fig(fig, "11_azimuth_frontback_and_distance_cues.png")


# ---------------------------------------------------------------------------
# 12. Causal Frames Sweep & Frame SELD v1 vs v2 Ablation
# ---------------------------------------------------------------------------
def plot_12_causal_and_seld_v2():
    v4 = load_json("v4_all9_ab.json")
    cs = v4["part_d_causal_sweep"]
    pb = v4["part_b_stereo_v4"]

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.2))

    # Panel A: Causal frames sweep (0, 2, 4, 6)
    ax = axes[0]
    style_ax(ax, "both")
    keys = ["cf_0", "cf_2", "cf_4", "cf_6"]
    xlbl = ["cf=0\n(전체 20f=1s)", "cf=2\n(100 ms)", "cf=4\n(200 ms)", "cf=6\n(300 ms)"]
    x = np.arange(len(keys))
    for field, col, lbl, dy in [
        ("collect_map_fair180_f1", PAL["navy"], "collect_map F1 (%)", -2.6),
        ("collect_map_fair180_precision", PAL["teal"], "collect_map Precision (%)", 1.6),
        ("collect_map_fair180_class_acc", PAL["orange"], "collect_map Class Acc (%)", 1.3),
        ("val_top1", PAL["sky"], "data_val Top-1 (%)", 1.4),
    ]:
        vals = [pct(cs[k][field]) for k in keys]
        ax.plot(x, vals, marker="o", lw=2.2, color=col, label=lbl)
        for i, v in enumerate(vals):
            off = (-2.6 if (field == "collect_map_fair180_precision" and i == 1) else (1.5 if (field == "collect_map_fair180_f1" and i == 1) else dy))
            ax.text(x[i], v + off, f"{v:.1f}", ha="center", fontsize=8.0, fontweight="bold", color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(xlbl)
    ax.set_ylim(22, 76)
    ax.set_ylabel("점수 (%)")
    ax.set_title("(A) Causal 프레임 수(cf) 스윕 (SELD v2, ~5.0 ms/hop)")
    ax.legend(loc="center right", bbox_to_anchor=(0.98, 0.42), fontsize=8.3, frameon=True, facecolor="#F8FAFC")

    # Panel B: SELD v1 vs v2 standalone & hybrid
    ax = axes[1]
    style_ax(ax, "y")
    comps = [
        ("val Top-1", pct(pb["frame_stereo_seld_v1"]["val"]["top1"]), pct(pb["frame_stereo_seld_v2"]["val"]["top1"]), pct(pb["head_strong_hybrid_seld_v1"]["val"]["top1"]), pct(pb["head_strong_hybrid_seld_v2"]["val"]["top1"])),
        ("test2_bin\nOverall", pct(pb["frame_stereo_seld_v1"]["test2"]["binaural"]["overall_acc"]), pct(pb["frame_stereo_seld_v2"]["test2"]["binaural"]["overall_acc"]), pct(pb["head_strong_hybrid_seld_v1"]["test2"]["binaural"]["overall_acc"]), pct(pb["head_strong_hybrid_seld_v2"]["test2"]["binaural"]["overall_acc"])),
        ("test2_bin\nMulti", pct(pb["frame_stereo_seld_v1"]["test2"]["binaural"]["multi_acc"]), pct(pb["frame_stereo_seld_v2"]["test2"]["binaural"]["multi_acc"]), pct(pb["head_strong_hybrid_seld_v1"]["test2"]["binaural"]["multi_acc"]), pct(pb["head_strong_hybrid_seld_v2"]["test2"]["binaural"]["multi_acc"])),
        ("collect_test\n1s", pct(pb["frame_stereo_seld_v1"]["collect_test"]["top1_1s"]), pct(pb["frame_stereo_seld_v2"]["collect_test"]["top1_1s"]), pct(pb["head_strong_hybrid_seld_v1"]["collect_test"]["top1_1s"]), pct(pb["head_strong_hybrid_seld_v2"]["collect_test"]["top1_1s"])),
    ]
    xb = np.arange(len(comps))
    wb = 0.2
    ax.bar(xb - 1.5*wb, [c[1] for c in comps], wb, label="SELD v1 단독", color=PAL["gray"])
    ax.bar(xb - 0.5*wb, [c[2] for c in comps], wb, label="SELD v2 단독 (mn40)", color=PAL["sky"])
    ax.bar(xb + 0.5*wb, [c[3] for c in comps], wb, label="Strong Hybrid (v1 채택)", color=PAL["navy"])
    ax.bar(xb + 1.5*wb, [c[4] for c in comps], wb, label="Strong Hybrid (v2)", color=PAL["amber"])
    for i, c in enumerate(comps):
        ax.text(xb[i] - 0.5*wb, c[2] + 0.9, f"{c[2]:.1f}", ha="center", fontsize=7.6, color="#0369A1", fontweight="bold")
        ax.text(xb[i] + 0.5*wb, c[3] + 0.9, f"{c[3]:.1f}", ha="center", fontsize=7.6, color=PAL["navy"], fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels([c[0] for c in comps])
    ax.set_ylim(30, 77)
    ax.set_ylabel("정확도 (%)")
    ax.set_title("(B) Frame SELD v1 vs v2 (단독 향상 vs 앙상블 다양성)")
    ax.legend(loc="upper right", ncol=2, fontsize=8.0)

    fig.suptitle("v4 세부 절제(Ablation): Causal 프레임 스윕 및 SELD v1/v2 비교", y=1.02)
    save_fig(fig, "12_causal_frames_and_seld_v1_v2.png")


def main():
    plot_01_model_evolution()
    plot_02_pareto_latency()
    plot_03_spatial_and_zt()
    plot_04_collect_map_streaming()
    plot_05_surround71()
    plot_06_separation()
    plot_07_gpu_accel()
    plot_08_per_class()
    plot_09_confusion_matrix()
    plot_10_curves_and_chunk()
    plot_11_spatial_physics()
    plot_12_causal_and_seld_v2()
    print("ALL 12 CHARTS GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
