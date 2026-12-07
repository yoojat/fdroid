"""최종 평가: 테스트 전에 확정한 모델(docs/decisions.md '테스트 전 확정 사항')을 학습 구간만으로 학습해 평가한다.

사용법 (fdroid/ 폴더에서):
    python3 -I src/final_eval.py --split valid   # 예행연습: 앞서 기록한 valid 숫자가 그대로 나오는지 확인
    python3 -I src/final_eval.py --split test    # 테스트: 단 한 번만. 실행 후 outputs/TEST_OPENED.json이 생기며 다시 실행하면 거부한다.

고정 설정(테스트 결과로 바꾸지 않음):
- 주 모델: 로지스틱 L2, C=0.01, H 묶음 22개 / 비교: XGBoost 깊이 5, min_child_weight 50, 트리 149개(조기 종료 없이 고정)
- 학습: train(t 2016-01~2021-12)만. valid를 합쳐 다시 학습하지 않는다. 확률 보정(Platt) 사용 안 함.
- 지표: 월별 AUROC 평균(최소·최대, 0.5 초과 달 수, B2보다 높은 달 수), precision@5/10/20%, recall@10%, Brier, 보정(평균 예측 vs 실제, 기울기, ECE),
        앱 단위 부트스트랩 300회 95% 구간(AUROC, B2와의 차이).
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
from calibration import ece, slope_intercept  # noqa: E402
from model_h import H, app_bootstrap, make_logit  # noqa: E402

LOCK = Path("outputs/TEST_OPENED.json")
# 앞서 기록한 valid 값 (docs/decisions.md '릴리스 이력(H 묶음 22개) 모델 결과') — 예행연습에서 재현 확인용
VALID_EXPECTED = {"logit": 0.7885, "xgb": 0.7893, "b2": 0.7384, "b1": 0.6936, "logit_p10": 0.6261, "logit_brier": 0.1475}


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--split", choices=["valid", "test"], required=True)
    split = ap.parse_args().split
    if split == "test" and LOCK.exists():
        sys.exit(f"테스트는 이미 한 번 열렸습니다 ({json.loads(LOCK.read_text())['opened_at_utc']}). 다시 실행하지 않습니다.")
    P = pd.read_parquet("data/processed/panel_app_month.parquet")
    tr = P[P.split == "train"].copy()
    ev = P[P.split == split].copy().reset_index(drop=True)
    assert len(tr) == 45913, "학습 행 수가 기록과 다름"
    print(f"[{split}] 학습 {len(tr):,}행 (t {tr.t.min():%Y-%m}~{tr.t.max():%Y-%m}) -> 평가 {len(ev):,}행, 앱 {ev.pkg.nunique():,}, 월 {ev.t.nunique()}개, 실제 방치율 {ev.y.mean():.3f}")

    lg = make_logit(0.01).fit(tr[H], tr["y"])
    xg = xgb.XGBClassifier(n_estimators=149, learning_rate=0.03, max_depth=5, min_child_weight=50, subsample=0.8, colsample_bytree=0.8,
                           tree_method="hist", n_jobs=-1, random_state=0).fit(tr[H], tr["y"])
    ev["logit"] = lg.predict_proba(ev[H])[:, 1]; ev["xgb"] = xg.predict_proba(ev[H])[:, 1]
    ev["b1"] = ev["months_since_last"]; ev["b2"] = -ev["n_rel_12m"].astype(float); b0 = float(tr["y"].mean())

    rows, mm = {}, {}
    for name, c in (("B1 마지막 릴리스 후 경과", "b1"), ("B2 최근 12개월 릴리스 수", "b2"), ("로지스틱 (주 모델)", "logit"), ("XGBoost (비교)", "xgb")):
        r = M.monthly(ev, c); m = r["monthly"].set_index("t").auc; mm[c] = m
        rows[name] = {"AUROC(월평균)": r["auc"], "월 최소": m.min(), "월 최대": m.max(), "0.5 초과 달": int((m > 0.5).sum()),
                      "p@5": r["p@5"], "p@10": r["p@10"], "p@20": r["p@20"], "r@10": r["r@10"],
                      "Brier": brier_score_loss(ev.y, ev[c]) if c in ("logit", "xgb") else np.nan}
    rows["B0 훈련 방치 비율(상수)"] = {"AUROC(월평균)": 0.5, "p@5": ev.y.mean(), "p@10": ev.y.mean(), "p@20": ev.y.mean(), "r@10": 0.10,
                                 "Brier": brier_score_loss(ev.y, np.full(len(ev), b0))}
    tab = pd.DataFrame(rows).T

    if split == "valid":  # 예행연습: 기록과 같은지 확인 (다르면 테스트로 가지 않는다)
        got = {"logit": tab.loc["로지스틱 (주 모델)", "AUROC(월평균)"], "xgb": tab.loc["XGBoost (비교)", "AUROC(월평균)"],
               "b2": tab.loc["B2 최근 12개월 릴리스 수", "AUROC(월평균)"], "b1": tab.loc["B1 마지막 릴리스 후 경과", "AUROC(월평균)"],
               "logit_p10": tab.loc["로지스틱 (주 모델)", "p@10"], "logit_brier": tab.loc["로지스틱 (주 모델)", "Brier"]}
        for k, v in VALID_EXPECTED.items():
            print(f"  재현 확인 {k}: 기록 {v:.4f} / 이번 {got[k]:.4f} -> {'일치' if abs(got[k] - v) < 6e-5 else '불일치'}")
        assert all(abs(got[k] - v) < 6e-5 for k, v in VALID_EXPECTED.items()), "예행연습에서 기록과 다른 값이 나옴 -> 테스트로 가지 않는다"
        print("예행연습 통과: 같은 코드로 기록된 valid 값이 재현됨")

    pd.set_option("display.width", 250)
    print(f"\n[{split}] 월별 계산 후 평균 (실제 방치율 월평균 {ev.groupby('t').y.mean().mean():.3f})"); print(tab.round(4).to_string())
    for c, lab in (("logit", "로지스틱"), ("xgb", "XGBoost")):
        d = mm[c] - mm["b2"]; print(f"  {lab} vs B2: 월 AUROC가 높은 달 {(d > 0).sum()}/{len(d)}, 평균 차이 {d.mean():+.4f} (최소 {d.min():+.4f}, 최대 {d.max():+.4f})")
    d = mm["xgb"] - mm["logit"]; print(f"  XGBoost vs 로지스틱: 높은 달 {(d > 0).sum()}/{len(d)}, 평균 {d.mean():+.4f}")
    print("\n[월별 AUROC]"); print(pd.DataFrame(mm).rename(columns={"b1": "B1", "b2": "B2", "logit": "로지스틱", "xgb": "XGBoost"}).round(3).to_string())

    cal = {}
    for c, lab in (("logit", "로지스틱"), ("xgb", "XGBoost")):
        a, b = slope_intercept(ev[c].to_numpy(), ev.y.to_numpy()); e, _ = ece(ev[c].to_numpy(), ev.y.to_numpy())
        cal[lab] = {"평균 예측": ev[c].mean(), "실제": ev.y.mean(), "차이": ev[c].mean() - ev.y.mean(), "기울기": a, "절편": b, "ECE": e}
    print("\n[확률 보정 (보고만, 다시 맞추지 않음)]"); print(pd.DataFrame(cal).T.round(4).to_string())

    print("\n[앱 단위 부트스트랩 300회: 월평균 AUROC 95% 구간, B2와의 차이]")
    bs = app_bootstrap(ev, ["logit", "xgb", "b1"], "b2", n_rep=300, seed=0)
    for c, (lo, hi, dlo, dhi, p) in bs.items():
        print(f"  {c}: AUROC {lo:.3f}~{hi:.3f} / B2와의 차이 {dlo:+.3f}~{dhi:+.3f} (차이>0 비율 {p:.0%})")
    bs2 = app_bootstrap(ev, ["xgb"], "logit", n_rep=300, seed=1)
    lo, hi, dlo, dhi, p = bs2["xgb"]; print(f"  XGBoost−로지스틱 차이 {dlo:+.3f}~{dhi:+.3f} (차이>0 비율 {p:.0%})")

    Path("outputs").mkdir(exist_ok=True)
    tab.round(4).to_csv(f"outputs/final_{split}_metrics.csv", encoding="utf-8-sig")
    pd.DataFrame(mm).to_csv(f"outputs/final_{split}_monthly_auc.csv", encoding="utf-8-sig")
    ev[["pkg", "t", "y", "b1", "b2", "logit", "xgb"]].to_parquet(f"outputs/final_{split}_scores.parquet", index=False)
    json.dump({k: {"auc_ci": [v[0], v[1]], "diff_vs_b2_ci": [v[2], v[3]], "share_diff_pos": v[4]} for k, v in bs.items()},
              open(f"outputs/final_{split}_bootstrap.json", "w"), indent=2)
    if split == "test":
        LOCK.write_text(json.dumps({"opened_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                    "rows": len(ev), "note": "테스트는 한 번만 연다. 이 파일이 있으면 final_eval.py --split test는 실행을 거부한다."}, ensure_ascii=False, indent=2))
        print(f"\n테스트를 열었음을 기록: {LOCK}")


if __name__ == "__main__":
    main()
