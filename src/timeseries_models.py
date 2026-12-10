"""시계열 방법 추가 분석: B3(TSB 간헐 수요 규칙)와 GRU(월별 시퀀스). 사전 기록: docs/decisions.md 2026-12-10.

- 학습: train(2016-01~2021-12 예측 시점). 평가: 검증 2023(주 비교) + 2024 보조 평가 구간(격리 연도, 처음 사용).
- 테스트(2025)는 열지 않는다. 기존 주 결과·주 모델은 바꾸지 않는다.
실행 (fdroid/ 폴더):  python3 -I src/timeseries_models.py --selftest   /   python3 -I src/timeseries_models.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
import metrics as M  # noqa: E402
from build_panel import build_panel  # noqa: E402
from model_h import H, app_bootstrap, make_logit  # noqa: E402

L = 48                      # 시퀀스 길이(개월)
BETAS = (0.05, 0.1, 0.2, 0.3, 0.5)
BASE = pd.Timestamp("2010-01-01")


def month_idx(ts) -> np.ndarray:
    ts = pd.to_datetime(pd.Series(ts))
    return ((ts.dt.year - BASE.year) * 12 + ts.dt.month - 1).to_numpy()


def monthly_counts(R: pd.DataFrame, n_months: int) -> dict:
    """앱별 월 배열: v=버전 수, d=릴리스 날짜 수, first=첫 버전 달."""
    R = R.assign(m=month_idx(R["added"]), day=pd.to_datetime(R["added"]).dt.floor("D"))
    out = {}
    for pkg, g in R.groupby("pkg", sort=False):
        v = np.bincount(g["m"], minlength=n_months)[:n_months].astype(float)
        d = np.bincount(g.drop_duplicates("day")["m"], minlength=n_months)[:n_months].astype(float)
        out[pkg] = (v, d, int(g["m"].min()))
    return out


def tsb_path(x: np.ndarray, first: int, beta: float) -> np.ndarray:
    """p_after[m] = 달 m까지 반영한 '이번 달 릴리스 확률'. 첫 버전 달 이전은 0.5."""
    p = np.full(len(x), 0.5)
    cur = 0.5
    for m in range(first, len(x)):
        cur = cur + beta * ((x[m] > 0) - cur)
        p[m] = cur
    return p


def make_sequences(df: pd.DataFrame, MC: dict) -> np.ndarray:
    """각 행(pkg, t)에 대해 t 직전 L개월 [log1p(v), log1p(d), 릴리스 여부, 관측 마스크]. 가장 오래된 달이 앞."""
    X = np.zeros((len(df), L, 4), dtype=np.float32)
    tm = month_idx(df["t"])
    for i, (pkg, t) in enumerate(zip(df["pkg"].to_numpy(), tm)):
        v, d, first = MC[pkg]
        lo = t - L
        ms = np.arange(lo, t)
        ok = ms >= 0
        vv = np.where(ok, v[np.clip(ms, 0, None)], 0); dd = np.where(ok, d[np.clip(ms, 0, None)], 0)
        X[i, :, 0] = np.log1p(vv); X[i, :, 1] = np.log1p(dd); X[i, :, 2] = vv > 0; X[i, :, 3] = ms >= first
    return X


def tsb_scores(df: pd.DataFrame, MC: dict, beta: float) -> np.ndarray:
    tm = month_idx(df["t"]); out = np.empty(len(df))
    cache = {}
    for i, (pkg, t) in enumerate(zip(df["pkg"].to_numpy(), tm)):
        if pkg not in cache:
            v, _, first = MC[pkg]; cache[pkg] = tsb_path(v, first, beta)
        out[i] = (1 - cache[pkg][t - 1]) ** 12   # t 직전 달까지 갱신한 p
    return out


class GRUNet(torch.nn.Module):
    def __init__(self, n_static: int = 0, hid: int = 32):
        super().__init__()
        self.gru = torch.nn.GRU(4, hid, batch_first=True)
        self.drop = torch.nn.Dropout(0.2)
        self.head = torch.nn.Linear(hid + n_static, 1)

    def forward(self, seq, static=None):
        _, h = self.gru(seq)
        z = self.drop(h[-1])
        if static is not None:
            z = torch.cat([z, static], 1)
        return self.head(z).squeeze(1)


def train_gru(Xtr, ytr, Str, Xva, va_df, Sva, seed, max_ep=30, patience=5):
    torch.manual_seed(seed); np.random.seed(seed)
    net = GRUNet(0 if Str is None else Str.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    lossf = torch.nn.BCEWithLogitsLoss()
    Xtr_t, ytr_t = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    Str_t = None if Str is None else torch.tensor(Str, dtype=torch.float32)
    best, best_state, bad, log = -1, None, 0, []
    for ep in range(max_ep):
        net.train(); perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            opt.zero_grad()
            loss = lossf(net(Xtr_t[b], None if Str_t is None else Str_t[b]), ytr_t[b]); loss.backward(); opt.step()
        s = predict(net, Xva, Sva); va_df = va_df.assign(_s=s)
        auc = M.monthly(va_df, "_s", n_seeds=1)["auc"]; log.append(round(auc, 4))
        if auc > best + 1e-5:
            best, best_state, bad = auc, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    return net, best, log


def predict(net, X, S=None) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        out = []
        for i in range(0, len(X), 4096):
            out.append(torch.sigmoid(net(torch.tensor(X[i:i + 4096]), None if S is None else torch.tensor(S[i:i + 4096], dtype=torch.float32))).numpy())
    return np.concatenate(out)


def selftest() -> None:
    # 앱 A: 2015-01에 2버전(같은 날), 2015-03에 1버전. t=2015-05-01
    R = pd.DataFrame({"pkg": ["A", "A", "A"], "added": pd.to_datetime(["2015-01-10 01:00", "2015-01-10 05:00", "2015-03-02 00:00"])})
    n = 12 * 17; MC = monthly_counts(R, n)
    v, d, first = MC["A"]; m0 = (2015 - 2010) * 12
    assert first == m0 and v[m0] == 2 and d[m0] == 1 and v[m0 + 2] == 1 and v.sum() == 3
    df = pd.DataFrame({"pkg": ["A"], "t": [pd.Timestamp("2015-05-01")]})
    X = make_sequences(df, MC)
    # 마지막 4개월 = 2015-01..04 : 릴리스 여부 1,0,1,0 / 마스크 1,1,1,1 / 그 이전 달 마스크 0
    assert X[0, -4:, 2].tolist() == [1, 0, 1, 0] and X[0, -4:, 3].tolist() == [1, 1, 1, 1] and X[0, -5, 3] == 0
    assert abs(X[0, -4, 0] - np.log1p(2)) < 1e-6 and abs(X[0, -4, 1] - np.log1p(1)) < 1e-6
    # TSB β=0.2: 0.5 → 1월(1) 0.6 → 2월(0) 0.48 → 3월(1) 0.584 → 4월(0) 0.4672 ; 점수 = (1-0.4672)^12
    s = tsb_scores(df, MC, 0.2)[0]
    assert abs(s - (1 - 0.4672) ** 12) < 1e-9, s
    print(f"selftest 통과: 월별 버전 수·날짜 수, 시퀀스 정렬·마스크, TSB 갱신(p=0.4672, 점수 {s:.4f})이 손계산과 일치")


def main() -> None:
    if "--selftest" in sys.argv:
        selftest(); return
    t0 = time.time()
    R = pd.read_parquet("data/interim/releases.parquet")
    P = pd.read_parquet("data/processed/panel_app_month.parquet")
    tr = P[P.split == "train"].reset_index(drop=True)
    va = P[P.split == "valid"].reset_index(drop=True)
    P24 = build_panel(R, horizon=12, t_first="2024-01-01", t_last="2024-12-01")  # 격리 연도, 처음 평가에 사용
    assert P24.t.min() == pd.Timestamp("2024-01-01") and P24.t.max() == pd.Timestamp("2024-12-01")
    print(f"행 수: 학습 {len(tr):,} / 검증2023 {len(va):,} (방치 {va.y.mean():.1%}) / 보조2024 {len(P24):,} (방치 {P24.y.mean():.1%}) / 테스트 미사용")
    n_months = int(month_idx([pd.Timestamp('2026-12-01')])[0]) + 1
    MC = monthly_counts(R, n_months)

    # ---- B3: TSB (β는 학습 구간에서 선택) ----
    print("\n[B3 TSB β 선택: 학습 구간 월평균 AUROC]")
    best = None
    for b in BETAS:
        tr["_s"] = tsb_scores(tr, MC, b); a = M.monthly(tr, "_s", n_seeds=1)["auc"]
        print(f"  β={b}: {a:.4f}")
        if best is None or a > best[0]:
            best = (a, b)
    beta = best[1]; print(f"-> β={beta}")

    # ---- 기존 모델 (설정 그대로 재학습) ----
    lg = make_logit(0.01).fit(tr[H], tr["y"])
    xg = xgb.XGBClassifier(n_estimators=149, learning_rate=0.03, max_depth=5, min_child_weight=50, subsample=0.8, colsample_bytree=0.8,
                           tree_method="hist", n_jobs=-1, random_state=0).fit(tr[H], tr["y"])

    # ---- GRU ----
    Xtr, Xva, X24 = (make_sequences(d, MC) for d in (tr, va, P24))
    prep = lg.named_steps["prep"]
    Str, Sva, S24 = (prep.transform(d[H]).astype(np.float32) for d in (tr, va, P24))
    gru = {"gru_seq": [], "gru_h": []}; logs = {}
    for seed in (0, 1, 2):
        for name, (a, b, c) in {"gru_seq": (None, None, None), "gru_h": (Str, Sva, S24)}.items():
            net, auc, log = train_gru(Xtr, tr["y"].to_numpy(), a, Xva, va, b, seed)
            gru[name].append((predict(net, Xva, b), predict(net, X24, c)))
            logs[f"{name}_seed{seed}"] = log
            print(f"  {name} seed{seed}: 검증 최고 AUROC {auc:.4f} (epoch별 {log})", flush=True)

    res, scores = {}, {}
    for nm, d, X in (("valid2023", va.copy(), 0), ("hold2024", P24.copy(), 1)):
        d["b1"] = d["months_since_last"]; d["b2"] = -d["n_rel_12m"].astype(float)
        d["b3"] = tsb_scores(d, MC, beta)
        d["logit"] = lg.predict_proba(d[H])[:, 1]; d["xgb"] = xg.predict_proba(d[H])[:, 1]
        for g in gru:
            d[g] = np.mean([p[X] for p in gru[g]], axis=0)
        rows = {}
        for c, lab in (("b1", "B1 경과"), ("b2", "B2 12개월 수"), ("b3", f"B3 TSB(β={beta})"), ("logit", "로지스틱"), ("xgb", "XGBoost"),
                       ("gru_seq", "GRU-seq"), ("gru_h", "GRU+H")):
            r = M.monthly(d, c)
            rows[lab] = {"AUROC": r["auc"], "p@5": r["p@5"], "p@10": r["p@10"], "p@20": r["p@20"], "r@10": r["r@10"],
                         "Brier": brier_score_loss(d.y, d[c]) if c in ("b3", "logit", "xgb", "gru_seq", "gru_h") else np.nan,
                         "월 최소": r["monthly"].auc.min(), "월 최대": r["monthly"].auc.max()}
        res[nm] = pd.DataFrame(rows).T; scores[nm] = d
    pd.set_option("display.width", 220)
    for nm in res:
        print(f"\n[{nm}] 월평균"); print(res[nm].round(4).to_string())

    print("\n[앱 단위 부트스트랩 300회: 차이의 95% 구간]")
    bs = {}
    for nm, d in scores.items():
        d = d.reset_index(drop=True)
        for ref, cols in (("logit", ["gru_seq", "gru_h", "xgb"]), ("b2", ["b3", "logit"])):
            out = app_bootstrap(d, cols, ref)
            for c, (lo, hi, dlo, dhi, p) in out.items():
                bs[f"{nm}:{c}-{ref}"] = [round(dlo, 4), round(dhi, 4), round(p, 3)]
                print(f"  {nm} {c} − {ref}: {dlo:+.4f} ~ {dhi:+.4f} (차이>0 비율 {p:.0%})", flush=True)

    Path("outputs").mkdir(exist_ok=True)
    for nm in res:
        res[nm].round(4).to_csv(f"outputs/ts_models_{nm}.csv", encoding="utf-8-sig")
        scores[nm][["pkg", "t", "y", "b1", "b2", "b3", "logit", "xgb", "gru_seq", "gru_h"]].to_parquet(f"outputs/ts_scores_{nm}.parquet", index=False)
    json.dump({"beta": beta, "bootstrap": bs, "gru_epoch_logs": logs, "rows": {"train": len(tr), "valid2023": len(va), "hold2024": len(P24)}},
              open("outputs/ts_models_summary.json", "w"), ensure_ascii=False, indent=1)
    print(f"\n저장: outputs/ts_models_*.csv, ts_scores_*.parquet, ts_models_summary.json  총 {time.time()-t0:.0f}초")


if __name__ == "__main__":
    main()
