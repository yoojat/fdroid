"""F-Droid 색인(index-v1.json) 2개를 data/raw/에 내려받고 취득 정보를 _manifest.json에 기록한다.

사용법 (fdroid/ 폴더에서): python3 -I src/fetch_fdroid.py
- repo    : 현재 저장소(활성 버전)
- archive : 과거 버전 보관소 (현재 목록에서 사라진 앱 포함)
원자료는 받은 그대로 저장하고 수정하지 않는다.
"""
import hashlib
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAW = Path("data/raw")
FILES = {"repo_index_v1.json": "https://f-droid.org/repo/index-v1.json",
         "archive_index_v1.json": "https://f-droid.org/archive/index-v1.json"}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {"fetched_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "files": {}}
    for name, url in FILES.items():
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (academic research)"})
        h, n = hashlib.sha256(), 0
        with urllib.request.urlopen(req, timeout=300) as r, open(RAW / name, "wb") as f:
            last_mod = r.headers.get("Last-Modified")
            while chunk := r.read(1 << 20):
                f.write(chunk); h.update(chunk); n += len(chunk)
        j = json.load(open(RAW / name, encoding="utf-8"))
        meta = j.get("repo", {})
        manifest["files"][name] = {"url": url, "bytes": n, "sha256": h.hexdigest(), "http_last_modified": last_mod,
                                   "index_timestamp_ms": meta.get("timestamp"),
                                   "index_timestamp_utc": datetime.fromtimestamp(meta["timestamp"] / 1000, timezone.utc).isoformat(timespec="seconds") if meta.get("timestamp") else None,
                                   "n_apps": len(j["apps"]), "n_package_apps": len(j["packages"]),
                                   "n_versions": sum(len(v) for v in j["packages"].values())}
        print(f"{name}: {n/1e6:.1f} MB, 앱 {len(j['apps']):,}, 버전 {manifest['files'][name]['n_versions']:,}, 색인 시각 {manifest['files'][name]['index_timestamp_utc']}")
    (RAW / "_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("매니페스트:", RAW / "_manifest.json")


if __name__ == "__main__":
    main()
