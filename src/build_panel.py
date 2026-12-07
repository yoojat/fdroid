"""앱 x 월 패널 만들기 (활동 중인 앱만) + 정답 y. 기준·판정(점검1~3)은 gating.py에서 한다.

사용법 (fdroid/ 폴더에서):
    python3 -I src/build_panel.py --selftest
    python3 -I src/build_panel.py

입력: data/interim/releases.parquet (읽기만)
출력: data/processed/panel_app_month.parquet
정의 (docs/decisions.md '주제와 설계'):
- 예측 시점 t = 매월 1일 0시. 입력은 t 이전(added < t)에 추가된 버전만 쓴다.
- 활동 중 = [t-6개월, t) 안에 버전이 하나 이상 추가된 앱. 정답 y = [t, t+12개월) 안에 추가된 버전이 없으면 1.
- 릴리스 간격 통계는 '버전이 추가된 날'(고유 날짜) 기준, 최근 5개 간격.
- split: train t in [2016-01, 2021-12], valid [2023-01, 2023-12], test [2025-01, 2025-12], 2022·2024의 t는 격리 구간이라 저장하지 않는다.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = 30.4375  # 평균 월 길이(일)
SPLITS = [("train", "2016-01-01", "2021-12-01"), ("valid", "2023-01-01", "2023-12-01"), ("test", "2025-01-01", "2025-12-01")]
INF = np.inf


def to_days(ts) -> np.ndarray:
    return pd.to_datetime(pd.Series(ts)).to_numpy().astype("datetime64[ns]").astype("int64") / 86400e9


def make_grid(t_list, horizon: int = 12) -> dict:
    t = pd.DatetimeIndex(t_list)
    g = {"t": t, "T": to_days(t)}
    for k in (3, 6, 12, 24):
        g[f"b{k}"] = to_days([x - pd.DateOffset(months=k) for x in t])
    g["ahz"] = to_days([x + pd.DateOffset(months=horizon) for x in t])  # 정답 창의 끝
    g["Tday"] = np.floor(g["T"])
    return g


def app_rows(times: np.ndarray, attrs: np.ndarray, g: dict) -> list[dict]:
    """times: 앱의 버전 추가 시각(일 단위 실수, 오름차순). attrs: (n, 4) = min_sdk, target_sdk, size, n_perms."""
    T = g["T"]
    ss = lambda arr, v: np.searchsorted(arr, v, side="left")
    idx = ss(times, T)  # t 이전 버전 수
    n = {k: idx - ss(times, g[f"b{k}"]) for k in (3, 6, 12, 24)}
    active = (idx > 0) & (n[6] > 0)
    if not active.any():
        return []
    Dd = np.unique(np.floor(times)); gD = np.diff(Dd)
    nD = ss(Dd, g["Tday"])
    nxt = np.where(idx < len(times), times[np.minimum(idx, len(times) - 1)], INF)
    y = (~(nxt < g["ahz"])).astype(int)
    out = []
    for i in np.where(active)[0]:
        gaps = gD[: nD[i] - 1][-5:] if nD[i] >= 2 else np.array([])
        med = float(np.median(gaps)) if len(gaps) else np.nan
        cD = lambda k: int(nD[i] - ss(Dd, np.floor(g[f"b{k}"][i])))
        a = attrs[idx[i] - 1]
        out.append({
            "t": g["t"][i], "months_since_last": (T[i] - times[idx[i] - 1]) / D,
            "n_rel_3m": int(n[3][i]), "n_rel_6m": int(n[6][i]), "n_rel_12m": int(n[12][i]), "n_rel_24m": int(n[24][i]),
            "n_days_3m": cD(3), "n_days_6m": cD(6), "n_days_12m": cD(12), "n_days_24m": cD(24),
            "age_months": (T[i] - times[0]) / D, "n_versions": int(idx[i]),
            "gap_median": med,
            "gap_cv": float(np.std(gaps) / np.mean(gaps)) if len(gaps) >= 2 and np.mean(gaps) > 0 else np.nan,
            "gap_max": float(gaps.max()) if len(gaps) else np.nan,
            "last_gap_ratio": float(gaps[-1] / med) if len(gaps) >= 2 and med > 0 else np.nan,
            "overdue_ratio": float((g["Tday"][i] - Dd[nD[i] - 1]) / med) if len(gaps) and med > 0 else np.nan,
            "trend_6m": int(n[6][i] - (n[12][i] - n[6][i])),
            "min_sdk": a[0], "target_sdk": a[1], "size_mb": a[2] / 1e6, "n_perms": a[3],
            "month": g["t"][i].month, "y": int(y[i]),
        })
    return out


def selftest() -> None:
    ts = pd.to_datetime(["2020-01-10 12:00", "2020-02-10 12:00", "2020-03-10 12:00", "2020-09-20 12:00", "2021-03-05 12:00"])
    attrs = np.array([[9, 28, 1e6, 3], [9, 28, 2e6, 3], [9, 29, 3e6, 4], [9, 30, 4e6, 5], [9, 31, 5e6, 6]], dtype=float)
    g = make_grid(pd.to_datetime(["2020-06-01", "2020-10-01", "2021-04-01", "2021-10-01"]))
    rows = {pd.Timestamp(r["t"]): r for r in app_rows(to_days(ts), attrs, g)}
    assert pd.Timestamp("2021-10-01") not in rows, "6개월 안에 릴리스가 없으면 활동 중이 아님"
    a = rows[pd.Timestamp("2020-10-01")]   # 손계산: 이전 버전 4개, 마지막 릴리스 9/20 12시
    assert (a["n_versions"], a["n_rel_3m"], a["n_rel_6m"], a["n_rel_12m"], a["n_rel_24m"]) == (4, 1, 1, 4, 4)
    assert (a["n_days_3m"], a["n_days_6m"], a["n_days_12m"], a["n_days_24m"]) == (1, 1, 4, 4)
    assert abs(a["months_since_last"] - 10.5 / D) < 1e-9
    assert a["gap_median"] == 31 and a["gap_max"] == 194  # 간격 [31, 29, 194]일 (2020은 윤년)
    assert abs(a["last_gap_ratio"] - 194 / 31) < 1e-9 and abs(a["overdue_ratio"] - 11 / 31) < 1e-9
    assert abs(a["gap_cv"] - 0.9131) < 1e-3 and a["trend_6m"] == -2 and a["y"] == 0  # 다음 릴리스 2021-03-05 < 2021-10-01
    assert (a["min_sdk"], a["target_sdk"], a["size_mb"], a["n_perms"], a["month"]) == (9, 30, 4.0, 5, 10)
    b = rows[pd.Timestamp("2021-04-01")]   # 이후 릴리스 없음 -> 방치
    assert b["y"] == 1 and abs(b["months_since_last"] - 26.5 / D) < 1e-9 and b["n_rel_12m"] == 2 and b["n_rel_24m"] == 5 and b["trend_6m"] == 0
    c = rows[pd.Timestamp("2020-06-01")]   # 간격 [31, 29], 3월 10일 이후 83일
    assert c["n_versions"] == 3 and c["n_rel_6m"] == 3 and c["n_rel_3m"] == 1 and c["y"] == 0
    assert c["gap_median"] == 30 and abs(c["last_gap_ratio"] - 29 / 30) < 1e-9 and abs(c["overdue_ratio"] - 83 / 30) < 1e-9
    print("selftest 통과: 활동 앱 판정, 이전 버전 수·창별 릴리스 수(버전·고유일), 간격 통계, 정답 y(방치 1)가 손계산과 일치. 활동 아님은 제외됨")


def build_panel(R: pd.DataFrame, horizon: int = 12, t_first: str = "2016-01-01", t_last: str = "2025-12-01") -> pd.DataFrame:
    """releases 표 -> 활동 앱 x 월 패널. horizon은 정답 창(개월). t_last + horizon이 데이터 끝 이전이어야 한다."""
    R = R.assign(day=to_days(R["added"]))
    g = make_grid(pd.date_range(t_first, t_last, freq="MS"), horizon)
    rows = []
    for pkg, d in R.groupby("pkg", sort=False):
        d = d.sort_values("day")
        attrs = d[["min_sdk", "target_sdk", "size", "n_perms"]].to_numpy(dtype=float)
        for r in app_rows(d["day"].to_numpy(), attrs, g):
            r["pkg"] = pkg; rows.append(r)
    return pd.DataFrame(rows)


def main() -> None:
    if "--selftest" in sys.argv:
        selftest(); return
    R = pd.read_parquet("data/interim/releases.parquet")
    P = build_panel(R)
    P["split"] = None
    for name, a, b in SPLITS:
        P.loc[(P.t >= a) & (P.t <= b), "split"] = name
    n_gap = int(P.split.isna().sum())
    P = P[P.split.notna()].reset_index(drop=True)
    assert P.t.max() <= pd.Timestamp("2025-12-01") and (P.n_versions >= 1).all() and (P.n_rel_6m >= 1).all()
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    P.to_parquet("data/processed/panel_app_month.parquet", index=False)
    print(f"저장: data/processed/panel_app_month.parquet  ({len(P):,}행 x {P.shape[1]}열, 앱 {P.pkg.nunique():,}개), 격리 구간(2022·2024) 행 {n_gap:,}개는 제외")
    print(P.groupby("split").agg(앱_월=("y", "size"), 앱=("pkg", "nunique"), 방치=("y", "sum"), 방치비율=("y", "mean")).round(3).to_string())
    print("결측:", P.isna().sum()[lambda s: s > 0].to_dict())


if __name__ == "__main__":
    main()
