"""Split a snapshot CSV into early, mid and late game files by match time.

    python split_phases.py match_data_top2_node.csv
    python split_phases.py match_data_top2_node.csv --mid 600 --late 1200

Writes <name>_early.csv (time_s < mid), <name>_mid.csv (mid <= time_s < late) and
<name>_late.csv (time_s >= late), each with the full header. Rows keep their `game`
column, so every file can go straight into `python -m expectiastar evaluate`.
Defaults: early = before 10:00, mid = 10:00-20:00, late = 20:00 onward.
"""
import argparse
import csv
from pathlib import Path


def split(path: str, mid_s: float = 600.0, late_s: float = 1200.0, out_dir: str | None = None):
    if not mid_s < late_s:
        raise SystemExit("--mid must be smaller than --late")
    src = Path(path)
    out = Path(out_dir) if out_dir else src.parent
    out.mkdir(parents=True, exist_ok=True)
    names = {p: out / f"{src.stem}_{p}.csv" for p in ("early", "mid", "late")}
    counts = {p: 0 for p in names}
    games = {p: set() for p in names}
    skipped = 0

    with open(src, newline="") as f:
        rd = csv.DictReader(f)
        if "time_s" not in (rd.fieldnames or []):
            raise SystemExit(f"{src} has no time_s column")
        files = {p: open(n, "w", newline="") for p, n in names.items()}
        try:
            writers = {p: csv.DictWriter(files[p], fieldnames=rd.fieldnames) for p in names}
            for w in writers.values():
                w.writeheader()
            for row in rd:
                try:
                    t = float(row["time_s"])
                except (TypeError, ValueError):
                    skipped += 1
                    continue
                phase = "early" if t < mid_s else "mid" if t < late_s else "late"
                writers[phase].writerow(row)
                counts[phase] += 1
                games[phase].add(row.get("game"))
        finally:
            for fh in files.values():
                fh.close()

    for p, n in names.items():
        print(f"{p:5s}: {counts[p]:6d} rows from {len(games[p]):4d} games -> {n}")
    if skipped:
        print(f"skipped {skipped} rows with no usable time_s")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", help="snapshot CSV, e.g. match_data_top2_node.csv")
    ap.add_argument("--mid", type=float, default=600.0, help="seconds where mid game starts (default 600 = 10:00)")
    ap.add_argument("--late", type=float, default=1200.0, help="seconds where late game starts (default 1200 = 20:00)")
    ap.add_argument("--out-dir", help="folder for the three files (default: next to the input)")
    a = ap.parse_args()
    split(a.csv, a.mid, a.late, a.out_dir)


if __name__ == "__main__":
    main()
