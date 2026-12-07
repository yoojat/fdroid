"""확률 보정(calibration) 확인. valid 점수(outputs/valid_scores_H.parquet)만 사용한다. 새로 학습하지 않고 테스트는 열지 않는다.

사용법 (fdroid/ 폴더에서): python3 -I src/calibration.py
판정 기준은 docs/decisions.md '확률 보정 확인 방식'에 결과 전에 기록했다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def slope_intercept(p, y):
    m = LogisticRegression(C=1e6, max_iter=1000).fit(logit(p).reshape(-1, 1), y)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def ece(p, y, bins=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), bins, labels=False)
    d = pd.DataFrame({"p": p, "y": y, "q": q})
    g = d.groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return float((g.n * (g.p - g.y).abs()).sum() / g.n.sum()), g


def selftest() -> None:
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000); y = (rng.random(20000) < p).astype(int)   # 완벽히 보정된 확률
    a, b = slope_intercept(p, y); e, _ = ece(p, y)
    assert abs(a - 1) < 0.1 and abs(b) < 0.1 and e < 0.03, (a, b, e)
    y2 = (rng.random(20000) < np.clip(p - 0.2, 0.01, 1)).astype(int)                 # 일부러 과대추정
    assert p.mean() - y2.mean() > 0.15 and slope_intercept(p, y2)[1] < -0.3
    print("calibration selftest 통과: 보정된 확률은 기울기≈1·절편≈0·ECE 작음, 과대추정은 절편이 음수로 크게 나옴")


def main() -> None:
    S = pd.read_parquet("outputs/valid_scores_H.parquet"); S["t"] = pd.to_datetime(S.t)
    print(f"valid {len(S):,}행, 실제 방치율 {S.y.mean():.3f}, 월 {S.t.nunique()}개\n")
    rows = {}
    for lab, c in (("로지스틱", "logit"), ("XGBoost", "xgb")):
        p, y = S[c].to_numpy(), S.y.to_numpy()
        a, b = slope_intercept(p, y); e, g = ece(p, y)
        rows[lab] = {"평균 예측": p.mean(), "실제": y.mean(), "차이": p.mean() - y.mean(), "보정 기울기": a, "보정 절편": b, "ECE": e, "Brier": brier_score_loss(y, p)}
        ok = abs(p.mean() - y.mean()) <= 0.03 and 0.8 <= a <= 1.2
        rows[lab]["판정"] = "보정 양호" if ok else "보정 불량"
        print(f"[{lab}] 예측 확률 10분위별 (낮음→높음)"); print(g.rename(columns={"p": "평균예측", "y": "실제 방치율", "n": "행"}).round(3).T.to_string())
    print("\n[요약]"); print(pd.DataFrame(rows).T.to_string(float_format=lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)))
    # 월별 평균 예측 vs 실제 (시간에 따른 어긋남)
    m = S.groupby("t").agg(실제=("y", "mean"), 로지스틱=("logit", "mean"), XGBoost=("xgb", "mean"))
    print("\n[월별 평균 예측 vs 실제 방치율]"); print(m.round(3).to_string())
    # Platt 보정이 도움이 되는가: valid 앞 6개월로 맞추고 뒤 6개월 평가 (반대도)
    months = sorted(S.t.unique()); h1, h2 = S[S.t.isin(months[:6])], S[S.t.isin(months[6:])]
    print("\n[Platt 보정의 정직한 확인] 한쪽 6개월로 보정 기울기·절편을 맞추고 다른 6개월에서 평가 (Brier, 낮을수록 좋음)")
    for lab, c in (("로지스틱", "logit"), ("XGBoost", "xgb")):
        for name, a_, b_ in (("앞→뒤", h1, h2), ("뒤→앞", h2, h1)):
            a, b = slope_intercept(a_[c].to_numpy(), a_.y.to_numpy())
            q = 1 / (1 + np.exp(-(a * logit(b_[c].to_numpy()) + b)))
            print(f"  {lab} {name}: 원 확률 {brier_score_loss(b_.y, b_[c]):.4f} -> 보정 후 {brier_score_loss(b_.y, q):.4f} (기울기 {a:.2f}, 절편 {b:.2f}, 평균 예측 {b_[c].mean():.3f}->{q.mean():.3f}, 실제 {b_.y.mean():.3f})")
    # 사전 기준: 보정 불량일 때만 전체 valid로 맞춘 Platt 파라미터를 저장해 테스트에 고정 적용한다. 양호하면 쓰지 않는다.
    Path("outputs").mkdir(exist_ok=True)
    if any(r["판정"] == "보정 불량" for r in rows.values()):
        import json
        out = {c: dict(zip(("slope", "intercept"), slope_intercept(S[c].to_numpy(), S.y.to_numpy()))) for c in ("logit", "xgb")}
        json.dump(out, open("outputs/platt_params_valid.json", "w"), indent=2)
        print("\n보정 불량 -> Platt 파라미터 저장(테스트에 고정 적용):", out)
    else:
        print("\n두 모델 모두 보정 양호 -> Platt 보정은 사용하지 않는다 (파라미터 저장 안 함)")
    pd.DataFrame(rows).T.round(4).to_csv("outputs/calibration_valid.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    import sys
    selftest() if "--selftest" in sys.argv else main()
