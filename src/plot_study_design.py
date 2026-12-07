"""보고서 그림: 연구 설계 개요 (데이터 값 없이 설계만 그린 모식도).

(a) 앱 하나의 예측 시점 t 기준 창: 입력(t 이전 전체), 활동 판정 [t-6m, t), 정답 창 [t, t+12m)
(b) 시간 분할: 학습·검증·테스트의 예측 시점 구간과 정답 창, 격리 구간(2022, 2024)
출력: reports/overleaf/figures/study_design.pdf
실행: fdroid/ 폴더에서 python3 -I src/plot_study_design.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[1] / "reports" / "overleaf" / "figures" / "study_design.pdf"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID = "#222222", "#777777", "#dddddd"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 5.6), gridspec_kw={"height_ratios": [1.15, 1]})

# ---------------- (a) 한 시점의 창 ----------------
ax = ax1
ax.set_xlim(-30, 15.5); ax.set_ylim(-0.75, 3.6); ax.axis("off")
ax.text(-30, 3.45, "(a) One app-month observation at prediction time t", fontsize=10, fontweight="bold", color=INK)
ax.add_patch(Rectangle((-30, 0.3), 30, 2.25, color=BLUE, alpha=0.08, lw=0))
ax.add_patch(Rectangle((-6, 0.3), 6, 2.25, color=AQUA, alpha=0.18, lw=0))
ax.add_patch(Rectangle((0, 0.3), 12, 2.25, color=ORANGE, alpha=0.12, lw=0))
ax.plot([0, 0], [0.3, 2.85], color=INK, lw=1.5)
ax.text(0, 2.9, "t", ha="center", va="bottom", fontsize=11, fontweight="bold")
ax.text(-18, 2.62, "Input: release history before t (22 features)", ha="center", va="bottom", color=BLUE)
ax.text(-3, 0.22, "active window\n[t−6m, t)", ha="center", va="top", color="#00866b", fontsize=8)
ax.text(6.5, 2.62, "Label window [t, t+12m)", ha="center", va="bottom", color="#c4541c")
apps = [  # (이름, t 이전 릴리스, 정답 창 안 릴리스, 정답)
    ("App A", [-27, -22, -17, -13, -9, -4, -1.5], [2, 6.5, 10], "y = 0  (still releasing)"),
    ("App B", [-28, -20, -11, -5], [], "y = 1  (no release in 12 months)"),
]
for k, (name, past, fut, lab) in enumerate(apps):
    yy = 1.85 - k * 1.0
    ax.plot([-29.5, 12], [yy, yy], color=GRID, lw=1, zorder=1)
    ax.text(-30.3, yy, name, ha="right", va="center", fontsize=9, color=INK)
    ax.scatter(past, [yy] * len(past), marker="|", s=180, lw=2, color=BLUE, zorder=3)
    if fut:
        ax.scatter(fut, [yy] * len(fut), marker="|", s=180, lw=2, color=ORANGE, zorder=3)
    ax.text(12.4, yy, lab, ha="left", va="center", fontsize=8.5, color=INK)
ax.text(-30, -0.7, "| = a version added to F-Droid      time axis in months relative to t", fontsize=7.5, color=MUTED)

# ---------------- (b) 시간 분할 ----------------
ax = ax2
ax.set_xlim(2015.5, 2027.2); ax.set_ylim(-0.6, 3.6)
ax.set_title("(b) Temporal split: when prediction months t fall, and how far their labels reach", loc="left", fontsize=10, fontweight="bold", color=INK)
rows = [("Train", 2016, 2022, BLUE, "t = 2016-01 ... 2021-12 (72 months)"), ("Validation", 2023, 2024, AQUA, "t = 2023 (12)"), ("Test", 2025, 2026, ORANGE, "t = 2025 (12)")]
for k, (name, s, e, c, n) in enumerate(rows):
    yy = 2.6 - k * 1.1
    ax.add_patch(FancyBboxPatch((s, yy - 0.28), e - s, 0.56, boxstyle="round,pad=0,rounding_size=0.08", color=c, lw=0))
    ax.add_patch(Rectangle((e, yy - 0.28), 11 / 12, 0.56, facecolor="white", edgecolor=c, hatch="////", lw=1))
    ax.text(s - 0.12, yy, name, ha="right", va="center", fontsize=9, color=INK)
    if e - s > 2:
        ax.text((s + e) / 2, yy, n, ha="center", va="center", fontsize=8.5, color="white", fontweight="bold")
    else:  # 짧은 막대는 글자를 막대 아래에
        ax.text(s + 0.5, yy - 0.36, n, ha="center", va="top", fontsize=8, color=INK)
for gx in (2022, 2024):
    ax.axvspan(gx, gx + 1, color="#999999", alpha=0.10, lw=0)
    ax.text(gx + 0.5, -0.45, "gap year", ha="center", fontsize=8, color=MUTED)
ax.text(2015.6, 3.3, "solid = prediction months t (inputs: versions before each t);  hatched = how far the labels of the last t reach", ha="left", fontsize=7.5, color=MUTED)
ax.set_yticks([]); ax.set_xticks(range(2016, 2028)); ax.tick_params(axis="x", labelsize=8)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#999999")

fig.tight_layout(h_pad=1.2)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT); fig.savefig(OUT.with_suffix(".png"), dpi=150)
print("저장:", OUT)
