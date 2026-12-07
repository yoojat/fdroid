"""보고서 서론 그림: 월별 활동 앱 수와 '이후 12개월 릴리스 중단' 비율 추이 (기술 통계, 모형 없음).

입력: data/interim/releases.parquet (읽기만). build_panel()로 2012-01~2025-12 모든 달(격리 연도 포함)의 활동 앱-월을 만든다.
출력: reports/overleaf/figures/intro_trend.pdf, outputs/intro_trend_monthly.csv
주의: 정답 비율은 서술용이다. 테스트(2025) 구간의 정답은 이미 1회 평가 후 보고한 값(24.9%)과 같은 정의이며, 어떤 선택에도 쓰지 않는다.
실행: fdroid/ 폴더에서 python3 -I src/plot_intro_trend.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_panel import build_panel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "overleaf" / "figures" / "intro_trend.pdf"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#222222", "#777777"
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 9})

R = pd.read_parquet(ROOT / "data" / "interim" / "releases.parquet")
P = build_panel(R, horizon=12, t_first="2012-01-01", t_last="2025-12-01")
m = P.groupby("t").agg(active=("y", "size"), stopped=("y", "sum")).reset_index()
m["rate"] = m.stopped / m.active
m.to_csv(ROOT / "outputs" / "intro_trend_monthly.csv", index=False, encoding="utf-8-sig")
y = m.groupby(m.t.dt.year).agg(active=("active", "mean"), rate=("rate", "mean"))
print(f"패널 {len(P):,}행, 월 {len(m)}개")
print(y.round(3).to_string())

fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.4, 4.4), sharex=True, gridspec_kw={"height_ratios": [1, 1]})
a1.plot(m.t, m.active, color=BLUE, lw=2)
a1.set_ylabel("Active apps")
a1.set_title("(a) Apps that released in the previous 6 months, per month", loc="left", fontsize=9.5, fontweight="bold", color=INK)
a2.plot(m.t, m.rate * 100, color=ORANGE, lw=2)
a2.set_ylabel("Stopped within\nnext 12 months (%)")
a2.set_ylim(0, max(50, m.rate.max() * 100 + 5))
a2.set_title("(b) Share of those apps that released nothing in the next 12 months", loc="left", fontsize=9.5, fontweight="bold", color=INK)
for ax in (a1, a2):
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#999999"); ax.spines["bottom"].set_color("#999999")
last = m.iloc[-1]
a1.annotate(f"{int(last.active):,}", (last.t, last.active), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
a2.annotate(f"{last.rate*100:.0f}%", (last.t, last.rate * 100), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
a2.set_xlabel("Prediction month")
fig.tight_layout(h_pad=0.8)
OUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT); fig.savefig(OUT.with_suffix(".png"), dpi=150)
print("저장:", OUT)
