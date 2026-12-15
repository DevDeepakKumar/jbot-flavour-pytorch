"""Resumable, MD5-verified downloader for Zenodo 13350327 _small.root files."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

import requests


RECORD_ID = "13350327"
FILES = ["validate_small.root", "test_small.root", "train_small.root"]


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_with_resume(url: str, dest: Path, expected_size: int, expected_md5: str) -> None:
    if dest.exists() and dest.stat().st_size == expected_size:
        if md5_file(dest) == expected_md5:
            print(f"{dest.name}: already complete and MD5 verified", flush=True)
            return
        dest.unlink()

    attempt = 0
    while True:
        existing = dest.stat().st_size if dest.exists() else 0
        if existing >= expected_size:
            break

        headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
        if existing == 0:
            print(f"Downloading {dest.name} ({expected_size / (1024**3):.3f} GiB)...", flush=True)
        else:
            print(f"Resuming {dest.name} from {existing / (1024**2):.1f} MiB...", flush=True)

        try:
            with requests.get(url, headers=headers, stream=True, timeout=60) as r:
                if r.status_code == 200 and existing > 0:
                    # Server ignored Range header; restart cleanly.
                    existing = 0
                    mode = "wb"
                elif r.status_code in (200, 206):
                    mode = "ab" if existing > 0 else "wb"
                else:
                    r.raise_for_status()

                done = existing
                next_pct = min(100, (int(100 * done / expected_size) // 10 + 1) * 10)
                with open(dest, mode) as f:
                    for chunk in r.iter_content(chunk_size=2 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
                            done += len(chunk)
                            pct = int(100 * done / expected_size)
                            if pct >= next_pct:
                                print(f"  {dest.name}: {pct}%", flush=True)
                                next_pct += 10
            if dest.stat().st_size == expected_size:
                break
        except (requests.RequestException, OSError) as exc:
            attempt += 1
            wait = min(30, 3 * attempt)
            print(f"  {dest.name} interrupted ({exc}); retrying in {wait}s...", flush=True)
            time.sleep(wait)

    got_md5 = md5_file(dest)
    if got_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {dest.name}: {got_md5} != {expected_md5}")
    print(f"{dest.name}: DONE (MD5 verified)", flush=True)


def main() -> None:
    out_dir = Path("/Users/deepak/axis_college/JBOT_test/data/flavour")
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = requests.get(f"https://zenodo.org/api/records/{RECORD_ID}", timeout=30).json()
    info_map = {f["key"]: f for f in meta["files"]}
    for name in FILES:
        info = info_map[name]
        download_with_resume(
            url=info["links"]["self"],
            dest=out_dir / name,
            expected_size=int(info["size"]),
            expected_md5=info["checksum"].split(":")[-1],
        )


if __name__ == "__main__":
    main()
