"""릴리스 이력 변수(H 묶음 22개)로 로지스틱·XGBoost 학습 -> 검증(valid)에서만 평가. 테스트(test)는 열지 않는다.

사용법 (fdroid/ 폴더에서): python3 -I src/model_h.py
설계·지표는 docs/decisions.md에 결과 전에 기록. 선택(규제, 트리 설정)은 valid 월평균 AUROC로 하며,
XGBoost 조기 종료도 valid를 쓰므로 valid 성능은 약간 낙관적일 수 있다.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402

LOG_COLS = ["months_since_last", "n_rel_3m", "n_rel_6m", "n_rel_12m", "n_rel_24m", "n_days_3m", "n_days_6m", "n_days_12m", "n_days_24m",
            "age_months", "n_versions", "gap_median", "gap_max", "last_gap_ratio", "overdue_ratio", "gap_cv", "min_sdk", "target_sdk", "size_mb", "n_perms"]
LIN_COLS = ["trend_6m"]
CAT = ["month"]
H = LOG_COLS + LIN_COLS + CAT


def make_logit(C: float) -> Pipeline:
    log = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])
    lin = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])
    ct = ColumnTransformer([("log", log, LOG_COLS), ("lin", lin, LIN_COLS), ("cat", OneHotEncoder(handle_unknown="ignore"), CAT)])
    return Pipeline([("prep", ct), ("clf", LogisticRegression(penalty="l2", C=C, max_iter=1000))])


def app_bootstrap(df, cols, ref, n_rep=300, seed=0):
    """앱 단위 부트스트랩: 각 col의 월평균 AUROC와 ref와의 차이의 95% 구간 (valid 확인용, 앱이 여러 달 반복되므로)."""
    rng = np.random.default_rng(seed)
    apps = df["pkg"].unique(); aidx = pd.Series(np.arange(len(apps)), index=apps)
    ai = aidx.loc[df["pkg"]].to_numpy()
    groups = [(g.index.to_numpy(), g["y"].to_numpy()) for _, g in df.groupby("t")]
    res = {c: [] for c in cols + [ref]}
    for _ in range(n_rep):
        w_app = np.bincount(rng.integers(0, len(apps), len(apps)), minlength=len(apps))
        w = w_app[ai]
        for c in res:
            s = df[c].to_numpy(dtype=float); a = []
            for ix, y in groups:
                pos = df.index.get_indexer(ix)
                ww = w[pos]
                if ww[y == 1].sum() > 0 and ww[y == 0].sum() > 0:
                    a.append(roc_auc_score(y, s[pos], sample_weight=ww))
            res[c].append(np.mean(a))
    out = {}
    for c in cols:
        d = np.array(res[c]) - np.array(res[ref])
        out[c] = (np.percentile(res[c], 2.5), np.percentile(res[c], 97.5), np.percentile(d, 2.5), np.percentile(d, 97.5), float((d > 0).mean()))
    return out


def main() -> None:
    t0 = time.time()
    P = pd.read_parquet("data/processed/panel_app_month.parquet")
    assert set(H) <= set(P.columns) and not {"y", "t", "pkg", "split"} & set(H) and len(H) == 22
    tr, va = P[P.split == "train"].copy(), P[P.split == "valid"].copy().reset_index(drop=True)  # test는 사용하지 않는다
    print(f"학습 {len(tr):,}행(방치 {tr.y.mean():.1%}) / 검증 {len(va):,}행(방치 {va.y.mean():.1%}) / 입력 {len(H)}개 / test 미사용")

    print("\n[로지스틱(L2) 후보]")
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        m = make_logit(C).fit(tr[H], tr["y"]); va["s"] = m.predict_proba(va[H])[:, 1]
        r = M.monthly(va, "s"); print(f"  C={C}: AUROC {r['auc']:.4f} p@10 {r['p@10']:.4f}", flush=True)
        if best is None or r["auc"] > best[0]:
            best = (r["auc"], m, C)
    lg = best[1]; print(f"-> 선택 C={best[2]}")

    print("\n[XGBoost 후보]")
    xb = None
    for depth in (2, 3, 5):
        for mcw in (10, 50):
            m = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=depth, min_child_weight=mcw, subsample=0.8, colsample_bytree=0.8,
                                  tree_method="hist", eval_metric="auc", early_stopping_rounds=50, n_jobs=-1, random_state=0)
            m.fit(tr[H], tr["y"], eval_set=[(va[H], va["y"])], verbose=False)
            va["s"] = m.predict_proba(va[H])[:, 1]; r = M.monthly(va, "s")
            print(f"  depth={depth} mcw={mcw}: 트리 {m.best_iteration+1} AUROC {r['auc']:.4f} p@10 {r['p@10']:.4f}", flush=True)
            if xb is None or r["auc"] > xb[0]:
                xb = (r["auc"], m, depth, mcw)
    xg = xb[1]; print(f"-> 선택 depth={xb[2]} mcw={xb[3]} 트리 {xg.best_iteration+1}개")

    va["logit"] = lg.predict_proba(va[H])[:, 1]; va["xgb"] = xg.predict_proba(va[H])[:, 1]
    va["b1"] = va["months_since_last"]; va["b2"] = -va["n_rel_12m"].astype(float)
    va["b0"] = tr["y"].mean()
    rows, mm = {}, {}
    for name, c in (("B1 마지막 릴리스 후 경과", "b1"), ("B2 최근 12개월 릴리스 수", "b2"), ("로지스틱 (H)", "logit"), ("XGBoost (H)", "xgb")):
        r = M.monthly(va, c)
        rows[name] = {"AUROC(월평균)": r["auc"], "p@5": r["p@5"], "p@10": r["p@10"], "p@20": r["p@20"], "r@10": r["r@10"],
                      "Brier": brier_score_loss(va.y, va[c]) if c in ("logit", "xgb") else np.nan}
        mm[name] = r["monthly"].set_index("t").auc
    rows["B0 훈련 방치 비율(상수)"] = {"AUROC(월평균)": 0.5, "p@5": va.y.mean(), "p@10": va.y.mean(), "p@20": va.y.mean(), "r@10": 0.10, "Brier": brier_score_loss(va.y, va.b0)}
    tab = pd.DataFrame(rows).T
    pd.set_option("display.width", 250)
    print("\n[검증 2025가 아닌 valid=2023, 월별 계산 후 12개월 평균]"); print(tab.round(4).to_string())
    print(f"검증 실제 방치 비율(월평균) {va.groupby('t').y.mean().mean():.3f} -> precision@k가 이보다 얼마나 높은지가 lift")
    mm = pd.DataFrame(mm)
    for a in ("로지스틱 (H)", "XGBoost (H)"):
        d = mm[a] - mm["B2 최근 12개월 릴리스 수"]
        print(f"  {a} vs B2: 월 AUROC가 높은 달 {(d > 0).sum()}/12, 평균 차이 {d.mean():+.4f} (최소 {d.min():+.4f}, 최대 {d.max():+.4f})")
    d = mm["XGBoost (H)"] - mm["로지스틱 (H)"]; print(f"  XGBoost vs 로지스틱: 월 {(d > 0).sum()}/12, 평균 {d.mean():+.4f}")
    print("\n[월별 AUROC]"); print(mm.round(3).to_string())

    print("\n[앱 단위 부트스트랩 300회, valid, 월평균 AUROC 95% 구간과 B2와의 차이]")
    bs = app_bootstrap(va, ["logit", "xgb", "b1"], "b2")
    for c, (lo, hi, dlo, dhi, p) in bs.items():
        print(f"  {c}: AUROC {lo:.3f}~{hi:.3f} / B2와의 차이 {dlo:+.3f}~{dhi:+.3f} (차이>0인 비율 {p:.0%})")

    imp = pd.Series(xg.get_booster().get_score(importance_type="total_gain")).reindex(H).fillna(0)
    print("\n[XGBoost 변수 중요도(total gain %)]"); print((imp / imp.sum() * 100).sort_values(ascending=False).round(1).head(10).to_string())
    coef = pd.Series(lg.named_steps["clf"].coef_[0], index=lg.named_steps["prep"].get_feature_names_out())
    print("\n[로지스틱 계수 상위(표준화, 절댓값)]"); print(coef.reindex(coef.abs().sort_values(ascending=False).index).head(8).round(3).to_string())

    Path("outputs").mkdir(exist_ok=True)
    tab.round(4).to_csv("outputs/valid_models_H.csv", encoding="utf-8-sig")
    va[["pkg", "t", "y", "b1", "b2", "logit", "xgb"]].to_parquet("outputs/valid_scores_H.parquet", index=False)
    print(f"\n총 {time.time()-t0:.0f}초")


if __name__ == "__main__":
    main()
