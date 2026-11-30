import shutil
from pathlib import Path
import requests
from urllib.parse import urlparse
import zstandard as zstd

from transform import *

API_BASE = "https://api.deadlock-api.com/v1"
HEADERS = {}
OUTPUT_DIR = Path("demos")

# Determine tick rate (i.e., How granular is the model? Every 1 s or every
# 30 s?) Note that doing this way means we should in theory randomize the phase
# of event slicing. In essence, pick the starting offset between 0 and X s, and
# look at the match status every X s from there.
TICK = 60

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
    # 1. Get match IDs for data analysis (none -> match id)
    # -> Must filter on high skill rating, last patch

    # 2. Bulk get demo data (id -> demo data)
    # -> Must determine schema/query

    # 3. Create dataset (demo data -> important values)
    # -> Must determine how to extract data from demo

    # 4. Create analysis pipeline (values -> results)
    # -> Must determine statistical models
    # -> Input: slice of match
    # -> Output: win %

    match_id = 143305202

    path = download_demo(match_id, verbose=True)
    transform(path, snapshotRate=TICK)

    return

if __name__ == "__main__":
    main()
