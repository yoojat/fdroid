"""사전에 정한 진행 기준 점검1~3 판정과 패널의 독립 재계산 검증. 테스트 구간의 성능은 계산하지 않는다 (건수·비율만).

사용법 (fdroid/ 폴더에서): python3 -I src/gating.py
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

P = pd.read_parquet("data/processed/panel_app_month.parquet")
R = pd.read_parquet("data/interim/releases.parquet")
D = 30.4375

# --- 독립 재계산: 무작위 25행을 releases에서 pandas로 다시 계산 (코드 경로가 다름)
rng = np.random.default_rng(0)
for _, r in P.sample(25, random_state=1).iterrows():
    d = R[R.pkg == r.pkg].sort_values("added"); t = pd.Timestamp(r.t)
    prev = d[d.added < t]
    assert len(prev) == r.n_versions
    assert (prev.added >= t - pd.DateOffset(months=6)).sum() == r.n_rel_6m and (prev.added >= t - pd.DateOffset(months=12)).sum() == r.n_rel_12m
    assert (prev.added >= t - pd.DateOffset(months=3)).sum() == r.n_rel_3m and (prev.added >= t - pd.DateOffset(months=24)).sum() == r.n_rel_24m
    assert abs((t - prev.added.max()).total_seconds() / 86400 / D - r.months_since_last) < 1e-9
    days = np.sort(prev.added.dt.normalize().unique())
    assert (pd.Series(days) >= (t - pd.DateOffset(months=12)).normalize()).sum() == r.n_days_12m
    gaps = np.diff(days).astype("timedelta64[D]").astype(float)[-5:]
    if len(gaps):
        assert abs(np.median(gaps) - r.gap_median) < 1e-9 and gaps.max() == r.gap_max
    nxt = d[(d.added >= t) & (d.added < t + pd.DateOffset(months=12))]
    assert int(len(nxt) == 0) == r.y, "정답 y 불일치"
print("독립 재계산 검증 통과: 무작위 25행의 입력(창별 릴리스 수, 경과, 간격)과 정답 y가 releases에서 다시 계산한 값과 일치")

# --- 점검1·2: 표본 크기와 사건 비율 (test는 건수만)
print("\n[점검1·2]")
ok = True
for sp in ("train", "valid", "test"):
    s = P[P.split == sp]; n, p = len(s), int(s.y.sum())
    c1 = (sp == "train") or (n >= 3000 and p >= 300 and n - p >= 300)
    c2 = 0.05 <= s.y.mean() <= 0.60
    ok &= c1 and c2
    print(f"  {sp}: 활동 앱-월 {n:,}, 앱 {s.pkg.nunique():,}, 방치 {p:,} ({s.y.mean():.1%}), 비방치 {n-p:,}  -> 점검1 {'통과' if c1 else '실패'}, 점검2 {'통과' if c2 else '실패'}")

# --- 점검3: valid에서 단순 기준 B1의 월평균 AUROC (test는 보지 않는다)
def monthly_auc(df, score):
    a = [roc_auc_score(g.y, g[score]) for _, g in df.groupby("t") if 0 < g.y.sum() < len(g)]
    return float(np.mean(a)), float(np.min(a)), float(np.max(a)), len(a)
P["b1"] = P.months_since_last           # 길수록 위험
P["b2"] = -P.n_rel_12m.astype(float)    # 적을수록 위험
print("\n[점검3] 단순 기준의 월평균 AUROC (월별 계산 후 평균; 범위는 월별 최소~최대)")
for sp in ("train", "valid"):
    s = P[P.split == sp]
    for name in ("b1", "b2"):
        m, lo, hi, k = monthly_auc(s, name)
        print(f"  {sp} {name}: {m:.3f} ({lo:.3f}~{hi:.3f}, {k}개월)")
v = monthly_auc(P[P.split == "valid"], "b1")[0]
print(f"\n점검3 판정: valid B1 월평균 AUROC {v:.3f} " + ("< 0.90 -> 통과 (모델이 더할 여지가 있음)" if v < 0.90 else ">= 0.90 -> 중단 기준에 해당, 모델링 전에 대상을 좁히거나 방향 전환"))
print("점검1·2 종합:", "통과" if ok else "실패")
print("\n[참고] 방치 비율의 월별(valid):", P[P.split == "valid"].groupby("t").y.mean().round(2).tolist())
print("[참고] 활동 앱 수의 월별(valid):", P[P.split == "valid"].groupby("t").size().tolist())
