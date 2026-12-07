"""F-Droid 색인 2개를 앱별 버전 표(releases)와 앱 메타(apps)로 정리한다. 점검4(데이터 오류) 점검 포함.

사용법 (fdroid/ 폴더에서): python3 -I src/build_releases.py
입력: data/raw/{repo,archive}_index_v1.json (읽기만 함)
출력: data/interim/releases.parquet, data/interim/apps.parquet
처리: (앱, versionCode) 중복은 가장 이른 added를 남긴다. added 결측·색인 시각 이후 값은 제외하고 개수를 출력한다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import json

RAW, INTERIM = Path("data/raw"), Path("data/interim")
FILES = {"repo": "repo_index_v1.json", "archive": "archive_index_v1.json"}


def main() -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    manifest = json.load(open(RAW / "_manifest.json", encoding="utf-8"))
    idx_end = max(f["index_timestamp_ms"] for f in manifest["files"].values())  # 색인 생성 시각(ms)
    rows, apps = [], []
    for src, fn in FILES.items():
        j = json.load(open(RAW / fn, encoding="utf-8"))
        for pn, vs in j["packages"].items():
            for v in vs:
                rows.append((pn, v.get("versionCode"), v.get("added"), src, v.get("minSdkVersion"), v.get("targetSdkVersion"),
                             v.get("size"), len(v.get("uses-permission") or [])))
        for a in j["apps"]:
            cats = a.get("categories") or []
            apps.append((a["packageName"], src, a.get("added"), a.get("lastUpdated"), cats[0] if cats else None, a.get("license")))
    R = pd.DataFrame(rows, columns=["pkg", "version_code", "added_ms", "src", "min_sdk", "target_sdk", "size", "n_perms"])
    print(f"읽은 버전 행 {len(R):,} (repo {int((R.src=='repo').sum()):,} / archive {int((R.src=='archive').sum()):,}), 앱 {R.pkg.nunique():,}개")
    # 점검4 점검
    n_na = int(R.added_ms.isna().sum()); n_future = int((R.added_ms > idx_end).sum())
    n_dup = int(R.duplicated(["pkg", "version_code"]).sum())
    print(f"[점검4] added 결측 {n_na:,}행 / 색인 시각({pd.to_datetime(idx_end, unit='ms')}) 이후 {n_future:,}행 / (앱, versionCode) 중복 {n_dup:,}행 / versionCode 결측 {int(R.version_code.isna().sum()):,}행")
    R = R.dropna(subset=["added_ms"]); R = R[R.added_ms <= idx_end]
    dup = R[R.duplicated(["pkg", "version_code"], keep=False)]
    if len(dup):
        print("  중복 예(앱, versionCode별 added 차이의 최대 일수):", ((dup.groupby(["pkg", "version_code"]).added_ms.max() - dup.groupby(["pkg", "version_code"]).added_ms.min()) / 86400000).describe().round(2).to_dict())
        print("  중복의 출처 조합:", dup.groupby(["pkg", "version_code"]).src.agg(lambda s: "+".join(sorted(set(s)))).value_counts().to_dict())
    R = R.sort_values("added_ms").drop_duplicates(["pkg", "version_code"], keep="first")
    R["added"] = pd.to_datetime(R.added_ms, unit="ms")
    R = R.drop(columns="added_ms").sort_values(["pkg", "added"]).reset_index(drop=True)
    A = pd.DataFrame(apps, columns=["pkg", "src", "app_added_ms", "last_updated_ms", "category", "license"])
    in_repo = set(A.loc[A.src == "repo", "pkg"])
    A = A.sort_values("src").drop_duplicates("pkg", keep="first")  # archive < repo 순이므로 archive 값이 남을 수 있어 아래에서 repo 우선으로 다시 정리
    A = pd.DataFrame(apps, columns=["pkg", "src", "app_added_ms", "last_updated_ms", "category", "license"]).assign(prio=lambda d: (d.src != "repo").astype(int)).sort_values("prio").drop_duplicates("pkg", keep="first").drop(columns="prio")
    A["in_repo_now"] = A.pkg.isin(in_repo)
    R.to_parquet(INTERIM / "releases.parquet", index=False); A.to_parquet(INTERIM / "apps.parquet", index=False)
    print(f"\n저장: releases {len(R):,}행, 앱 {R.pkg.nunique():,}개, apps {len(A):,}행 (현재 목록에 있는 앱 {int(A.in_repo_now.sum()):,}, 사라진 앱 {int((~A.in_repo_now).sum()):,})")
    print("기간:", R.added.min(), "~", R.added.max())
    print("앱 메타 결측: category", int(A.category.isna().sum()), "/ license", int(A.license.isna().sum()))
    print("버전 결측: min_sdk", int(R.min_sdk.isna().sum()), "target_sdk", int(R.target_sdk.isna().sum()), "size", int(R["size"].isna().sum()))


if __name__ == "__main__":
    main()
