"""Download the public PhysioNet 2019 Sepsis Challenge training files.

Uses the public PhysioNet Open Data S3 bucket. Files are written atomically and
checked against the object-list byte size so interrupted runs can be resumed.
"""

from __future__ import annotations

import json
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import s3fs
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "data" / "raw" / "physionet2019"
S3_PREFIX = "physionet-open/challenge-2019/1.0.0/training"
SPLITS = ("training_setA", "training_setB")
MAX_WORKERS = 10
_thread_local = threading.local()


def get_session() -> requests.Session:
    session = getattr(_thread_local, "session", None)
    if session is None:
        retry = Retry(
            total=4,
            connect=4,
            read=4,
            backoff_factor=0.4,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=frozenset(("GET",)),
        )
        adapter = HTTPAdapter(max_retries=retry, pool_connections=1, pool_maxsize=1)
        session = requests.Session()
        session.mount("https://", adapter)
        _thread_local.session = session
    return session


def download_one(item: dict, output_dir: Path) -> tuple[Path, int, bool]:
    key = item["name"]
    split = key.rsplit("/", 2)[-2]
    filename = key.rsplit("/", 1)[-1]
    expected_size = int(item.get("Size", item.get("size", 0)))
    destination = output_dir / split / filename
    if destination.exists() and destination.stat().st_size == expected_size:
        return destination, expected_size, True

    relative_key = key.removeprefix("physionet-open/")
    url = f"https://physionet-open.s3.amazonaws.com/{relative_key}"
    response = get_session().get(url, timeout=(15, 90))
    response.raise_for_status()
    payload = response.content
    if len(payload) != expected_size:
        raise IOError(f"Size mismatch for {key}: {len(payload)} != {expected_size}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    partial.write_bytes(payload)
    partial.replace(destination)
    return destination, expected_size, False


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True)
    all_items: list[dict] = []
    for split in SPLITS:
        items = fs.ls(f"{S3_PREFIX}/{split}", detail=True)
        items = [item for item in items if item.get("name", "").endswith(".psv")]
        all_items.extend(items)
        split_bytes = sum(int(item.get("Size", item.get("size", 0))) for item in items)
        print(f"listed {split}: {len(items)} files, {split_bytes:,} bytes", flush=True)

    manifest = {
        "source": "https://physionet.org/content/challenge-2019/1.0.0/",
        "s3_prefix": S3_PREFIX,
        "files_expected": len(all_items),
        "bytes_expected": sum(int(x.get("Size", x.get("size", 0))) for x in all_items),
        "max_workers": MAX_WORKERS,
    }
    manifest_path = OUTPUT_ROOT / "download_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    completed = 0
    skipped = 0
    failures: list[str] = []
    total_bytes = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = [pool.submit(download_one, item, OUTPUT_ROOT) for item in all_items]
        for future in as_completed(futures):
            try:
                _, size, was_skipped = future.result()
                completed += 1
                skipped += int(was_skipped)
                total_bytes += size
                if completed % 1000 == 0 or completed == len(futures):
                    print(
                        f"progress {completed}/{len(futures)}; "
                        f"downloaded={completed-skipped}; skipped={skipped}; "
                        f"verified_bytes={total_bytes:,}",
                        flush=True,
                    )
            except Exception as exc:  # collect failures and allow all other files to finish
                failures.append(f"{type(exc).__name__}: {exc}")

    manifest.update(
        {
            "files_completed": completed - len(failures),
            "files_skipped_existing": skipped,
            "verified_bytes": total_bytes,
            "failures": failures[:50],
            "failure_count": len(failures),
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
