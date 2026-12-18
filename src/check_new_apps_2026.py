"""2026년 신규 등장 앱 급증 점검 (docs/decisions.md 한계 (4)의 근거).
입력: data/interim/apps.parquet, data/interim/releases.parquet (build_releases.py 산출물). 원자료는 읽지 않는다.
출력: 표준출력만. 모형·분할·지표에는 쓰지 않는 기술 통계다.
"""
import pandas as pd

a = pd.read_parquet("data/interim/apps.parquet").drop_duplicates("pkg")
r = pd.read_parquet("data/interim/releases.parquet")
first = r.groupby("pkg")["added"].min()
first = pd.to_datetime(first, unit="ms") if not pd.api.types.is_datetime64_any_dtype(first) else first
d = a.set_index("pkg").join(first.rename("first"), how="inner")
d["app_added"] = pd.to_datetime(d.app_added_ms, unit="ms")
print("첫 릴리스 연도별 앱 수:\n", d["first"].dt.year.value_counts().sort_index().to_string())
n = d[d["first"].dt.year == 2026]
print(f"\n2026 첫 등장 {len(n)}개 중 등록 시각(app_added)도 2026: {(n.app_added.dt.year == 2026).sum()}개")
print("\n월별:\n", n["first"].dt.to_period("M").value_counts().sort_index().to_string())
for y in (2024, 2025, 2026):
    s = a[pd.to_datetime(a.app_added_ms, unit="ms").dt.year == y]
    print(y, "하루 최다 등록:", pd.to_datetime(s.app_added_ms, unit="ms").dt.date.value_counts().head(3).to_dict())
pre = n.index.str.split(".").str[:2].str.join(".")
top = pd.Series(pre).loc[lambda s: ~s.isin(["io.github", "com.github"])].value_counts()
print(f"\n개발자 접두어 최대 묶음: {top.index[0]} {top.iloc[0]}개 ({top.iloc[0]/len(n):.1%})")
print("현재 목록/보관소:", n.src.value_counts().to_dict())
