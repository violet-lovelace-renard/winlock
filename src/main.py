from datetime import datetime, timedelta
from itertools import chain
from pathlib import Path
import requests
import shutil
from sys import argv
from urllib.parse import urlparse
import zstandard as zstd

from transform import *

API_BASE = "https://api.deadlock-api.com/v1"
HEADERS = {}
OUTPUT_DIR = Path("demos")

SNAPSHOT_RATE = 60  # How many seconds between snapshots we take
TICK_RATE     = 64  # Valve server ticks (game updates) per second

# Time range in the past to look for matches.
SINCE_DAYS = 8
TO_DAYS    = 1

MAX_MATCHES = 1

def get_demo_url(match_id: str | int, verbose: bool=False) -> str:
    url = f"{API_BASE}/matches/{match_id}/salts"
    response = requests.get(url, HEADERS, timeout=30)
    response.raise_for_status()

    data = response.json()
    demo_url = data.get("demo_url")
    if not demo_url:
        print(f"No demo URL available for match {match_id}!") if verbose else None

    return demo_url

def download_demo(match_id: str | int, verbose: bool=False) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    demo_path = OUTPUT_DIR / f"{match_id}.dem"
    compressed_path = OUTPUT_DIR / f"{match_id}.dem.bz2"

    if demo_path.exists() and demo_path.stat().st_size > 0:
        print(f"Already downloaded {match_id} at {demo_path}, skipping.") if verbose else None
        return demo_path

    demo_url = get_demo_url(match_id, verbose)
    print(f"Downloading match {match_id}... ", end="") if verbose else None

    response = requests.get(demo_url, stream=True, timeout=(30, 300))
    response.raise_for_status()
    temp_path = compressed_path.with_suffix(".tmp")

    try:
        with open(temp_path, "wb") as f:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
        temp_path.replace(compressed_path)

        if urlparse(demo_url).path.endswith(".bz2"):
            print("decompressing replay... ", end="") if verbose else None
            temp_demo = demo_path.with_suffix(".dem.tmp")

            with compressed_path.open("rb") as source, temp_demo.open("wb") as dest:
                zstd.ZstdDecompressor().copy_stream(source, dest)
            temp_demo.replace(demo_path)
        else:
            shutil.move(compressed_path, demo_path)

        print(f"done. ({(demo_path.stat().st_size / 1024 / 1024):.1f} MB)") if verbose else None

        return demo_path
    finally:
        if temp_path.exists():
            temp_path.unlink()

def main() -> None:
    since = datetime(2026, 12, 7) - timedelta(days=SINCE_DAYS)
    to = datetime(2026, 12, 7) - timedelta(days=TO_DAYS)

    params = {
        "match_mode": "ranked",
        "min_average_badge": 110,  # Average rank >= Eternus
        "min_unix_timestamp": int(since.timestamp()),
        "max_unix_timestamp": int(to.timestamp()),
        "order_by": "start_time",
        "order_direction": "desc",
        "limit": MAX_MATCHES,
    }

    response = requests.get(
        f"{API_BASE}/matches/metadata",
        params=params,
        timeout=30,
    )
    response.raise_for_status()
    matches = response.json()
    ids = [match["match_id"] for match in matches]

    paths = [download_demo(match_id, verbose=True) for match_id in ids
                    if get_demo_url(match_id, verbose=True)]
    snapshotsGrouped = [transform(path, snapshotRate=SNAPSHOT_RATE) for path in paths]
    snapshots = list(chain.from_iterable(snapshotsGrouped))
    if len(argv) >= 2:
        write_csv(snapshots, Path(argv[1]))
    else:
        write_csv(snapshots, Path(f"{datetime.now().isoformat().replace(":", "_")}.csv"))


if __name__ == "__main__":
    main()
