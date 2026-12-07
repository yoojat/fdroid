"""변수 영향 설명 (사후 설명용, 모델 선택에 쓰지 않음). 학습(train)으로 적합하고 검증(valid=2023)에서만 본다. test는 열지 않는다.

1) 주 모델(로지스틱 L2, C=0.01)의 표준화 계수 전체
2) 변수 하나만으로 줄 세운 '1변수 규칙'의 검증 월평균 AUROC (B1·B2와 같은 방식)
3) 변수 묶음을 B2에서 시작해 차례로 더할 때, 그리고 전체에서 한 묶음씩 뺄 때의 검증 월평균 AUROC
실행: fdroid/ 폴더에서 python3 -I src/explain_features.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
from model_h import CAT, H, LIN_COLS, LOG_COLS, make_logit  # noqa: E402

KO = {"months_since_last": "마지막 릴리스 후 경과(개월)", "n_rel_3m": "최근 3개월 릴리스 수", "n_rel_6m": "최근 6개월 릴리스 수",
      "n_rel_12m": "최근 12개월 릴리스 수", "n_rel_24m": "최근 24개월 릴리스 수", "n_days_3m": "최근 3개월 릴리스 날짜 수",
      "n_days_6m": "최근 6개월 릴리스 날짜 수", "n_days_12m": "최근 12개월 릴리스 날짜 수", "n_days_24m": "최근 24개월 릴리스 날짜 수",
      "age_months": "앱 나이(개월)", "n_versions": "총 버전 수", "gap_median": "릴리스 간격 중앙값", "gap_max": "릴리스 간격 최댓값",
      "last_gap_ratio": "직전 간격 ÷ 중앙값", "overdue_ratio": "평소 간격 대비 현재 침묵", "gap_cv": "릴리스 간격 변동계수",
      "min_sdk": "minSdk", "target_sdk": "targetSdk", "size_mb": "APK 크기", "n_perms": "권한 수", "trend_6m": "최근 6개월 − 그 전 6개월 릴리스 수"}
GROUPS = {
    "최근성·빈도": ["months_since_last", "n_rel_3m", "n_rel_6m", "n_rel_24m", "n_days_3m", "n_days_6m", "n_days_12m", "n_days_24m", "trend_6m"],
    "규칙성(간격)": ["gap_median", "gap_max", "last_gap_ratio", "overdue_ratio", "gap_cv"],
    "누적(나이·버전 수)": ["age_months", "n_versions"],
    "기술(SDK·크기·권한)": ["min_sdk", "target_sdk", "size_mb", "n_perms"],
    "월": ["month"],
}


def logit_on(cols, C=0.01):
    lc = [c for c in cols if c in LOG_COLS]; li = [c for c in cols if c in LIN_COLS]; ca = [c for c in cols if c in CAT]
    tr = []
    if lc: tr.append(("log", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                                        ("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), lc))
    if li: tr.append(("lin", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)), ("sc", StandardScaler())]), li))
    if ca: tr.append(("cat", OneHotEncoder(handle_unknown="ignore"), ca))
    return Pipeline([("prep", ColumnTransformer(tr)), ("clf", LogisticRegression(penalty="l2", C=C, max_iter=1000))])


def main() -> None:
    P = pd.read_parquet("data/processed/panel_app_month.parquet")
    tr, va = P[P.split == "train"].copy(), P[P.split == "valid"].copy().reset_index(drop=True)  # test 미사용
    assert set(GROUPS["최근성·빈도"] + sum(list(GROUPS.values())[1:], []) + ["n_rel_12m"]) == set(H)
    print(f"학습 {len(tr):,}행 / 검증 {len(va):,}행 / test 미사용")

    # 1) 주 모델 계수
    lg = make_logit(0.01).fit(tr[H], tr["y"])
    va["s"] = lg.predict_proba(va[H])[:, 1]
    full_auc = M.monthly(va, "s")["auc"]
    print(f"\n주 모델 재현: 검증 월평균 AUROC {full_auc:.4f} (기록 0.789)")
    coef = pd.Series(lg.named_steps["clf"].coef_[0], index=lg.named_steps["prep"].get_feature_names_out())
    coef.index = [i.split("__", 1)[1] for i in coef.index]

    # 2) 1변수 규칙 (결측은 학습 중앙값으로 채움; AUROC<0.5면 방향을 뒤집어 '높을수록 위험/낮을수록 위험'을 표시)
    rows = []
    for c in LOG_COLS + LIN_COLS:
        v = va[c].astype(float).fillna(tr[c].median())
        va["_u"] = v
        a = M.monthly(va, "_u", n_seeds=1)["auc"]
        rows.append({"변수": c, "이름": KO[c], "계수(표준화)": coef.get(c, np.nan),
                     "1변수 AUROC": max(a, 1 - a), "방향": "클수록 위험" if a >= 0.5 else "작을수록 위험"})
    U = pd.DataFrame(rows).sort_values("1변수 AUROC", ascending=False).reset_index(drop=True)

    # 3) 묶음 쌓기 / 빼기
    va["b2"] = -va["n_rel_12m"].astype(float)
    steps = [("B2 규칙 (최근 12개월 릴리스 수만)", None)]
    cols = ["n_rel_12m"]
    for g in GROUPS:
        cols = cols + GROUPS[g]; steps.append((f"+ {g}", list(cols)))
    stack = []
    for name, cs in steps:
        if cs is None:
            a = M.monthly(va, "b2", n_seeds=1)["auc"]
        else:
            va["_m"] = logit_on(cs).fit(tr[cs], tr["y"]).predict_proba(va[cs])[:, 1]; a = M.monthly(va, "_m", n_seeds=1)["auc"]
        stack.append({"단계": name, "AUROC": a})
    S = pd.DataFrame(stack); S["더한 효과"] = S.AUROC.diff()
    drop = []
    for g, gc in GROUPS.items():
        cs = [c for c in H if c not in gc]
        va["_m"] = logit_on(cs).fit(tr[cs], tr["y"]).predict_proba(va[cs])[:, 1]
        a = M.monthly(va, "_m", n_seeds=1)["auc"]; drop.append({"뺀 묶음": g, "AUROC": a, "전체 대비": a - full_auc})
    D = pd.DataFrame(drop)

    pd.set_option("display.width", 200)
    print("\n[1변수 규칙 AUROC와 주 모델 계수 (검증 2023)]"); print(U.round(3).to_string())
    print("\n[결측 표시 열·월 계수]"); print(coef[[i for i in coef.index if i.startswith("missingindicator") or i.startswith("month")]].round(3).to_string())
    print(f"절편 {lg.named_steps['clf'].intercept_[0]:.3f}")
    print("\n[B2에서 시작해 묶음을 차례로 더하기]"); print(S.round(4).to_string())
    print("\n[전체에서 한 묶음씩 빼기]"); print(D.round(4).to_string())
    Path("outputs").mkdir(exist_ok=True)
    U.round(4).to_csv("outputs/explain_univariate_valid.csv", index=False, encoding="utf-8-sig")
    S.round(4).to_csv("outputs/explain_stack_valid.csv", index=False, encoding="utf-8-sig")
    D.round(4).to_csv("outputs/explain_drop_valid.csv", index=False, encoding="utf-8-sig")
    print("\n저장: outputs/explain_{univariate,stack,drop}_valid.csv")


if __name__ == "__main__":
    main()
