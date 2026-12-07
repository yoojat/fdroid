"""보고서 그림: 테스트(2025) 월별 AUROC 선 그래프.

입력: outputs/final_test_monthly_auc.csv (final_eval.py --split test 산출물, 다시 계산하지 않고 읽기만 함)
출력: reports/overleaf/figures/monthly_auc.pdf (Overleaf 프로젝트용)
실행: fdroid/ 폴더에서 python3 -I src/plot_monthly_auc.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "outputs" / "final_test_monthly_auc.csv"
OUT = ROOT / "reports" / "overleaf" / "figures" / "monthly_auc.pdf"

# 그림 글자는 영어 (KDISS 양식: Figure/Table 캡션 영어)
# 범주 색: dataviz 기본 팔레트 1~4번 (validate_palette.js 통과, 대비 경고 → 선 끝 직접 라벨 + 범례로 보완)
SERIES = [  # (열, 라벨, 색, 표식)
    ("logit", "Logistic (main)", "#257de0", "o"),
    ("xgb", "XGBoost", "#f47230", "s"),
    ("b2", "B2: releases in last 12 months", "#00b894", "^"),
    ("b1", "B1: months since last release", "#f2a600", "D"),
]

plt.rcParams.update({"pdf.fonttype": 42, "axes.unicode_minus": False})

d = pd.read_csv(SRC, encoding="utf-8-sig", parse_dates=["t"])
assert len(d) == 12, f"테스트 12개월이어야 함: {len(d)}"
print(f"입력 {SRC.name}: {len(d)}행, 평균 " + ", ".join(f"{c}={d[c].mean():.3f}" for c, *_ in SERIES))

fig, ax = plt.subplots(figsize=(7.5, 3.8))
x = range(len(d))
ends = []
for col, label, color, mk in SERIES:
    ax.plot(x, d[col], color=color, lw=2, marker=mk, ms=5, label=label, zorder=3)
    ends.append([d[col].iloc[-1], col, color])

# 선 끝 직접 라벨 (겹치지 않게 최소 간격 0.018)
names = {"logit": "Logistic", "xgb": "XGBoost", "b2": "B2", "b1": "B1"}
ends.sort(key=lambda e: e[0])
for i in range(1, len(ends)):
    ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.018)
for y, col, color in ends:
    ax.text(len(d) - 1 + 0.25, y, names[col], color="#333333", va="center", fontsize=9)

ax.set_xticks(list(x), list(d.t.dt.strftime("%b")))
ax.set_xlim(-0.4, len(d) + 0.9)
ax.set_ylim(0.55, 0.93)
ax.set_ylabel("Monthly AUROC")
ax.set_xlabel("Prediction month (2025)")
ax.grid(axis="y", color="#e5e5e5", lw=0.8)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.spines["left"].set_color("#999999")
ax.spines["bottom"].set_color("#999999")
ax.legend(loc="upper left", fontsize=8.5, frameon=False, ncol=2)
fig.tight_layout()
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT)
fig.savefig(OUT.with_suffix(".png"), dpi=150)  # 미리보기용
print("저장:", OUT)
