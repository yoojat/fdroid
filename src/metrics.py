"""평가 지표 (docs/decisions.md '주제와 설계'의 지표 정의). 모든 순위 지표는 예측 시점 t(월)별로 계산한다.
입력 DataFrame은 t, y(1=방치) 열을 가져야 한다. 양성 = 방치.
"""
import math

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

KS = (0.05, 0.10, 0.20)


def topk(score: np.ndarray, y: np.ndarray, kf: float, rng) -> tuple[int, int]:
    n = len(score); k = math.ceil(kf * n)
    order = np.lexsort((rng.random(n), -score))  # 점수 내림차순, 동점은 무작위
    return k, int(y[order[:k]].sum())


def monthly(df: pd.DataFrame, col: str, n_seeds: int = 5) -> dict:
    rows = []
    for t, g in df.groupby("t"):
        y, s = g["y"].to_numpy(), g[col].to_numpy(dtype=float)
        pos = int(y.sum())
        if not 0 < pos < len(y):
            continue
        r = {"t": t, "n": len(g), "pos": pos, "auc": roc_auc_score(y, s)}
        for kf in KS:
            res = [topk(s, y, kf, np.random.default_rng(sd)) for sd in range(n_seeds)]
            r[f"p@{int(kf*100)}"] = float(np.mean([h / k for k, h in res]))
            r[f"r@{int(kf*100)}"] = float(np.mean([h / pos for k, h in res]))
        rows.append(r)
    m = pd.DataFrame(rows)
    out = {c: float(m[c].mean()) for c in m.columns if c not in ("t", "n", "pos")}
    out["months"] = len(m); out["monthly"] = m
    return out


def selftest() -> None:
    d = pd.DataFrame({"t": ["a"] * 10 + ["b"] * 10,
                      "y": [1, 1, 0, 0, 0, 0, 0, 0, 0, 0] + [0, 1, 0, 1, 0, 0, 0, 0, 0, 0],
                      "s": list(range(10, 0, -1)) * 2})
    m = monthly(d, "s")
    assert abs(m["monthly"].auc.iloc[0] - 1.0) < 1e-12 and abs(m["monthly"].auc.iloc[1] - 13 / 16) < 1e-12
    assert abs(m["p@20"] - 0.75) < 1e-12 and abs(m["r@20"] - 0.75) < 1e-12 and abs(m["auc"] - (1 + 13 / 16) / 2) < 1e-12
    print("metrics selftest 통과: 월별 AUROC(1.0, 0.8125), precision@20%, recall@20%가 손계산과 일치")


if __name__ == "__main__":
    selftest()
