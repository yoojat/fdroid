"""M 묶음(카테고리·라이선스)과 민감도 분석. 학습 -> valid(2023)에서만 평가, 테스트는 열지 않는다.

사용법 (fdroid/ 폴더에서): python3 -I src/sensitivity.py
계획·판정 기준은 docs/decisions.md '다음 분석 계획'에 결과 전에 기록했다. 각 시나리오는 한 번씩만 돌리고 결과로 설계를 바꾸지 않는다.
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
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
from build_panel import build_panel  # noqa: E402
from model_h import H, LIN_COLS, LOG_COLS  # noqa: E402


def license_family(s: str) -> str:
    u = (s or "").upper()
    if "AGPL" in u: return "AGPL"
    if "LGPL" in u: return "LGPL"
    if "GPL" in u: return "GPL"
    if "APACHE" in u: return "Apache"
    if "MIT" in u: return "MIT"
    if "BSD" in u or "ISC" in u: return "BSD"
    if "MPL" in u: return "MPL"
    if any(k in u for k in ("UNLICENSE", "CC0", "WTFPL", "PUBLIC")): return "공개(PD)"
    return "기타"


def make_logit(C, cat_cols):
    log = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                    ("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])
    lin = Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())])
    ct = ColumnTransformer([("log", log, LOG_COLS), ("lin", lin, LIN_COLS), ("cat", OneHotEncoder(handle_unknown="ignore"), ["month"] + cat_cols)])
    return Pipeline([("prep", ct), ("clf", LogisticRegression(penalty="l2", C=C, max_iter=1000))])


def fit_models(tr, va, cat_cols):
    """valid 월평균 AUROC로 로지스틱 C와 XGBoost 설정을 고른다. 반환: 점수가 붙은 va, 선택 정보."""
    feats = H + cat_cols
    best_l = None
    for C in (0.01, 0.1, 1.0):
        m = make_logit(C, cat_cols).fit(tr[feats], tr["y"]); va["s"] = m.predict_proba(va[feats])[:, 1]
        a = M.monthly(va, "s", n_seeds=1)["auc"]
        if best_l is None or a > best_l[0]: best_l = (a, m, C)
    dummies = lambda d: pd.concat([d[H]] + [pd.get_dummies(pd.Series(pd.Categorical(d[c], categories=sorted(tr[c].unique())), index=d.index), prefix=c, dtype=float) for c in cat_cols], axis=1)
    Xtr, Xva = dummies(tr), dummies(va)
    assert len(Xtr) == len(tr) and len(Xva) == len(va) and Xtr.index.equals(tr.index) and Xva.index.equals(va.index), "더미 행이 원래 행과 맞지 않음"
    best_x = None
    for depth in (3, 5):
        for mcw in (10, 50):
            m = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=depth, min_child_weight=mcw, subsample=0.8, colsample_bytree=0.8,
                                  tree_method="hist", eval_metric="auc", early_stopping_rounds=50, n_jobs=-1, random_state=0)
            m.fit(Xtr, tr["y"], eval_set=[(Xva, va["y"])], verbose=False)
            va["s"] = m.predict_proba(Xva)[:, 1]; a = M.monthly(va, "s", n_seeds=1)["auc"]
            if best_x is None or a > best_x[0]: best_x = (a, m, depth, mcw)
    va = va.copy()
    va["logit"] = best_l[1].predict_proba(va[feats])[:, 1]; va["xgb"] = best_x[1].predict_proba(Xva)[:, 1]
    va["b2"] = -va["n_rel_12m"].astype(float); va["b1"] = va["months_since_last"]
    return va, f"C={best_l[2]}; XGB depth={best_x[2]} mcw={best_x[3]} 트리 {best_x[1].best_iteration+1}"


def summarize(name, tr, va, info):
    row = {"시나리오": name, "학습 행": len(tr), "검증 행": len(va), "검증 방치율": va.y.mean()}
    mm = {}
    for lab, c in (("B2", "b2"), ("로지스틱", "logit"), ("XGBoost", "xgb")):
        r = M.monthly(va, c, n_seeds=3); row[f"AUROC {lab}"] = r["auc"]; row[f"p@10 {lab}"] = r["p@10"]; mm[lab] = r["monthly"].set_index("t").auc
    row["로지스틱-B2"] = float((mm["로지스틱"] - mm["B2"]).mean()); row["XGB-B2"] = float((mm["XGBoost"] - mm["B2"]).mean())
    row["B2보다 높은 달(로지스틱)"] = f"{int((mm['로지스틱'] > mm['B2']).sum())}/{len(mm['B2'])}"
    row["XGB-로지스틱"] = float((mm["XGBoost"] - mm["로지스틱"]).mean()); row["선택"] = info
    return row


def main() -> None:
    t0 = time.time()
    R = pd.read_parquet("data/interim/releases.parquet"); A = pd.read_parquet("data/interim/apps.parquet")
    P = pd.read_parquet("data/processed/panel_app_month.parquet")
    A["license_family"] = A.license.map(license_family)
    tr0, va0 = P[P.split == "train"], P[P.split == "valid"]
    # 범주 합치기 기준은 학습 구간의 앱 수로만 정한다
    tr_apps = A[A.pkg.isin(tr0.pkg.unique())]
    cat_keep = set(tr_apps.category.value_counts()[lambda s: s >= 60].index); lic_keep = set(tr_apps.license_family.value_counts()[lambda s: s >= 40].index)
    A["cat"] = A.category.where(A.category.isin(cat_keep), "기타"); A["lic"] = A.license_family.where(A.license_family.isin(lic_keep), "기타")
    print(f"범주 기준(학습 구간 앱 {tr_apps.pkg.nunique():,}개): 카테고리 {len(cat_keep)}개 유지 + 기타, 라이선스 {sorted(lic_keep)} + 기타")
    print("학습 앱의 라이선스 분포:", tr_apps.license_family.value_counts().to_dict())
    print("카테고리(학습) 상위:", tr_apps.category.value_counts().head(8).to_dict())
    P = P.merge(A[["pkg", "cat", "lic", "in_repo_now"]], on="pkg", how="left", validate="m:1")
    assert P.cat.notna().all() and P.lic.notna().all()
    results, scored = [], {}

    def run(name, tr, va, cats=()):
        va, info = fit_models(tr.copy(), va.copy().reset_index(drop=True), list(cats))
        results.append(summarize(name, tr, va, info)); scored[name] = va
        print(f"  완료: {name} ({time.time()-t0:.0f}s)", flush=True)

    tr, va = P[P.split == "train"], P[P.split == "valid"]
    run("기본 H (22개)", tr, va)
    run("M = H + 카테고리·라이선스", tr, va, ("cat", "lic"))
    run("S1 활동 기준 3개월", tr[tr.n_rel_3m >= 1], va[va.n_rel_3m >= 1])
    run("S3 학습을 2019년부터", tr[tr.t >= "2019-01-01"], va)
    for h in (6, 18):  # S2: 정답 창을 바꿔 패널을 다시 만든다 (valid t는 2023-01~2023-12 그대로, 학습 끝은 정답 창이 2022-12 안에 끝나도록)
        Ph = build_panel(R, horizon=h, t_first="2016-01-01", t_last="2023-12-01")
        t_end = pd.Timestamp("2022-12-01") - pd.DateOffset(months=h)
        trh, vah = Ph[Ph.t <= t_end], Ph[(Ph.t >= "2023-01-01") & (Ph.t <= "2023-12-01")]
        run(f"S2 정답 창 {h}개월", trh, vah)
    tab = pd.DataFrame(results).set_index("시나리오")
    pd.set_option("display.width", 280); pd.set_option("display.max_columns", 30)
    show = tab[["학습 행", "검증 행", "검증 방치율", "AUROC B2", "AUROC 로지스틱", "AUROC XGBoost", "로지스틱-B2", "XGB-B2", "B2보다 높은 달(로지스틱)", "XGB-로지스틱", "p@10 B2", "p@10 로지스틱"]]
    print("\n[검증 2023, 월별 AUROC 평균] 시나리오별"); print(show.round(4).to_string())
    print("\n선택된 설정:"); print(tab["선택"].to_string())
    d = tab.loc["M = H + 카테고리·라이선스"]; b = tab.loc["기본 H (22개)"]
    for lab in ("로지스틱", "XGBoost"):
        dd = d[f"AUROC {lab}"] - b[f"AUROC {lab}"]
        print(f"\nM vs H ({lab}): {dd:+.4f} -> " + ("사전 기준 +0.005 이상: 효과 있음" if dd >= 0.005 else "+0.005 미만: 효과 없음으로 기록하고 변수를 바꿔 반복하지 않는다"))

    # S4: 현재 목록에서 사라진 앱(보관소로 간 앱)과 기존 방치 예측 점수의 관계 (참고용)
    sv = pd.read_parquet("outputs/valid_scores_H.parquet").merge(P[["pkg", "t", "in_repo_now"]], on=["pkg", "t"], how="left", validate="1:1")
    sv["gone"] = (~sv.in_repo_now.astype(bool)).astype(int)
    print(f"\n[S4 참고] valid 활동 앱-월 중 현재 F-Droid 목록에서 사라진 앱의 비율 {sv.gone.mean():.1%} (방치 정답 비율 {sv.y.mean():.1%}), 두 정답의 일치(둘 다 1 또는 둘 다 0) {(sv.gone == sv.y).mean():.1%}")
    sv["t"] = pd.to_datetime(sv.t)
    s4 = {}
    for lab, c in (("B1", "b1"), ("B2", "b2"), ("로지스틱", "logit"), ("XGBoost", "xgb")):
        a = [roc_auc_score(g.gone, g[c]) for _, g in sv.groupby("t") if 0 < g.gone.sum() < len(g)]
        s4[lab] = np.mean(a)
    print("S4 사라진 앱을 정답으로 본 월평균 AUROC:", {k: round(v, 4) for k, v in s4.items()})

    Path("outputs").mkdir(exist_ok=True)
    tab.round(4).to_csv("outputs/sensitivity_valid.csv", encoding="utf-8-sig")
    print(f"\n총 {time.time()-t0:.0f}초")


if __name__ == "__main__":
    main()
