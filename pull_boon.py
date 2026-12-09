"""Pull Ascendant+ Deadlock matches, parse them with Boon, and write ExpectiA* training data.

Two steps:

  1) python pull_boon.py pull --matches 50
        Finds ranked matches with an average badge of Ascendant I (101) or higher on
        api.deadlock-api.com, downloads each replay, parses it with Boon and writes one row
        per 30 seconds of match time to match_data_top.csv. The columns follow the model's
        schema (expectiastar/data.py); node columns are left empty and raw world
        coordinates (x, y, height ignored) are written next to them.
        Already have .dem files?  python pull_boon.py pull --demos demos/*.dem
        Speed: replays download on --downloads threads (default 4) while finished ones are
        parsed in --workers processes (default: CPU cores, max 4); Boon itself parses in Rust
        and only the 30-second sample ticks are pulled out of it.

  2) python pull_boon.py nodes nodemap_out/node_ranges.txt match_data_top.csv
        Translates every coordinate to its node using the brushfire regions from
        `python -m expectiastar.nodemap build` and writes match_data_top_node.csv,
        which `python -m expectiastar train` can read directly.
        (node_regions.json from the same build also works and is exact to the grid cell.)

Requirements: pip install boon-deadlock polars requests  (zstandard only if a replay is zstd)
"""
from __future__ import annotations

import argparse
import bz2
import csv
import math
import re
import shutil
import sys
import time
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

API_BASE = "https://api.deadlock-api.com/v1"
HEADERS: dict = {}
OUTPUT_DIR = Path("demos")

SNAPSHOT_RATE = 30          # seconds between rows: the model's tick length
MIN_BADGE = 101             # badge = rank*10 + subrank; Ascendant I = 101, Eternus I = 111
TEAM_SIZE = 6
BOON_AM, BOON_HK = 3, 2     # boon team_num: 3 = Archmother, 2 = Hidden King
TAG = {BOON_AM: "AM", BOON_HK: "HK"}
TEAM_NAME = {BOON_AM: "archmother", BOON_HK: "hidden_king"}
LANES = ("L", "M", "R")
FULL_HP = {"lane_guardian": 5500.0, "walker": 6000.0, "base_guardian": 4000.0,
           "shrine": 5000.0, "patron": 12000.0}           # = expectiastar Config.structure_hp
KIND_TAG = {"lane_guardian": "LG", "walker": "W", "base_guardian": "BG"}
STRUCT_NODES = ["AM_LG_L", "AM_LG_M", "AM_LG_R", "AM_W_L", "AM_W_M", "AM_W_R",
                "AM_BG_L", "AM_BG_M", "AM_BG_R", "AM_END", "HK_END", "HK_BG_L", "HK_BG_M",
                "HK_BG_R", "HK_W_L", "HK_W_M", "HK_W_R", "HK_LG_L", "HK_LG_M", "HK_LG_R"]
PLAYER_FIELDS = ["hero", "team", "node", "souls", "hp", "hp_max", "alive", "respawn_s"]
PLAYER_EXTRA = ["x", "y", "souls_unspent", "kills", "deaths", "assists"]
WAVE = 4                    # troopers averaged to find a lane's front


def _log(msg: str):
    print(msg, file=sys.stderr, flush=True)


# ======================================================================================
# Column layout
# ======================================================================================

def header(n_players: int = 2 * TEAM_SIZE) -> list[str]:
    cols = ["time_s"]
    for i in range(1, n_players + 1):
        cols += [f"p{i}_{f}" for f in PLAYER_FIELDS]
    for ln in LANES:
        for t in ("am", "hk"):
            cols += [f"lane_{ln}_{t}_count", f"lane_{ln}_{t}_avg_hp", f"lane_{ln}_{t}_node"]
    cols += [f"s_{n}_hp" for n in STRUCT_NODES]
    cols += ["am_win"]
    # ---- extras (ignored by the model, kept for analysis / future features) ----
    cols += ["hk_win", "winner", "game"]   # final result of the match, same on every row
    for i in range(1, n_players + 1):
        cols += [f"p{i}_{f}" for f in PLAYER_EXTRA]
    for ln in LANES:
        for t in ("am", "hk"):
            cols += [f"lane_{ln}_{t}_x", f"lane_{ln}_{t}_y"]
    for t in ("am", "hk"):
        cols += [f"{t}_net_worth", f"{t}_kills", f"{t}_structures", f"{t}_walkers",
                 f"{t}_barracks", f"{t}_shrines", f"{t}_patron_frac", f"{t}_gini",
                 f"{t}_midboss", f"{t}_rifts"]
    cols += ["soul_ratio"]
    return cols


# ======================================================================================
# deadlock-api: find and download replays
# ======================================================================================

def _get(url: str, **kw):
    import requests
    for attempt in range(5):
        r = requests.get(url, headers=HEADERS, timeout=kw.pop("timeout", 30), **kw)
        if r.status_code == 429:            # rate limited: back off and retry
            time.sleep(2 ** attempt)
            continue
        r.raise_for_status()
        return r
    r.raise_for_status()
    return r


def find_matches(limit: int, since_days: float, to_days: float, min_badge: int) -> list[int]:
    now = datetime.now(timezone.utc)
    params = {
        "match_mode": "ranked",
        "min_average_badge": min_badge,
        "min_unix_timestamp": int((now - timedelta(days=since_days)).timestamp()),
        "max_unix_timestamp": int((now - timedelta(days=to_days)).timestamp()),
        "order_by": "start_time",
        "order_direction": "desc",
        "limit": limit,
    }
    matches = _get(f"{API_BASE}/matches/metadata", params=params).json()
    return [m["match_id"] for m in matches]


def get_demo_url(match_id) -> str | None:
    data = _get(f"{API_BASE}/matches/{match_id}/salts").json()
    return data.get("demo_url")


def download_demo(match_id, demo_url: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    demo_path = OUTPUT_DIR / f"{match_id}.dem"
    if demo_path.exists() and demo_path.stat().st_size > 0:
        _log(f"  {match_id}: already downloaded")
        return demo_path
    raw_path = OUTPUT_DIR / f"{match_id}.download"
    r = _get(demo_url, stream=True, timeout=(30, 300))
    with open(raw_path, "wb") as f:
        for chunk in r.iter_content(chunk_size=1 << 20):
            if chunk:
                f.write(chunk)
    with open(raw_path, "rb") as f:
        magic = f.read(4)
    tmp = demo_path.with_suffix(".dem.tmp")
    try:
        if magic[:3] == b"BZh":                       # Valve replays are bzip2
            with bz2.open(raw_path, "rb") as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        elif magic == b"\x28\xb5\x2f\xfd":            # zstd
            import zstandard as zstd
            with open(raw_path, "rb") as src, open(tmp, "wb") as dst:
                zstd.ZstdDecompressor().copy_stream(src, dst)
        else:                                         # already a plain .dem
            shutil.copyfile(raw_path, tmp)
        tmp.replace(demo_path)
    finally:
        raw_path.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)
    _log(f"  {match_id}: downloaded ({demo_path.stat().st_size / 2**20:.1f} MB)")
    return demo_path


# ======================================================================================
# Boon demo -> rows
# ======================================================================================

def _df(x, name):
    return x[name] if isinstance(x, dict) else x


def _gini(values) -> float:
    vals = sorted(max(0, v) for v in values)
    total = sum(vals)
    if not vals or total == 0:
        return 0.0
    n = len(vals)
    return 2 * sum(r * v for r, v in enumerate(vals, start=1)) / (n * total) - (n + 1) / n


def _kind(objective_type: str) -> str | None:
    t = (objective_type or "").lower()
    if t == "walker":
        return "walker"
    if t == "barracks":
        return "base_guardian"
    if t in ("shrine", "patron", "mid_boss"):
        return t
    if "guardian" in t and "base" not in t:
        return "lane_guardian"
    return None


def _hero_names() -> dict:
    try:
        import boon
        return {int(k): str(v) for k, v in boon.hero_names().items()}
    except Exception:  # noqa: BLE001
        return {}


def lane_map(objectives_rows) -> dict:
    """Boon lane code -> L / M / R, using the same orientation as the hand-drawn map:
    looking from the Archmother base toward the Hidden King base, L is on the left."""
    first = {}
    for r in objectives_rows:
        key = (r["entity_id"], r["entity_serial"])
        if key not in first and r.get("x") is not None:
            first[key] = r
    ends, lanes = defaultdict(list), defaultdict(list)
    for r in first.values():
        k, team = _kind(r["objective_type"]), r["team_num"]
        if k in ("shrine", "patron") and team in TAG:
            ends[team].append((r["x"], r["y"]))
        elif k in KIND_TAG and r.get("lane"):
            lanes[r["lane"]].append((r["x"], r["y"]))
    if not ends.get(BOON_AM) or not ends.get(BOON_HK) or not lanes:
        raise ValueError("cannot orient lanes: base or lane structures missing")
    am, hk = _mean(ends[BOON_AM]), _mean(ends[BOON_HK])
    fx, fy = hk[0] - am[0], hk[1] - am[1]
    mx, my = (am[0] + hk[0]) / 2, (am[1] + hk[1]) / 2
    side = {c: fx * (p[1] - my) - fy * (p[0] - mx) for c, p in ((c, _mean(v)) for c, v in lanes.items())}
    order = sorted(side, key=lambda c: -side[c])          # most "left" first
    if len(order) == 3:
        out = dict(zip(order, LANES))
    else:                                                  # unusual: classify by side
        spread = max(abs(v) for v in side.values()) or 1.0
        out = {c: ("L" if v > 0.33 * spread else "R" if v < -0.33 * spread else "M")
               for c, v in side.items()}
    if 4 in out and out[4] != "M":
        _log(f"  warning: blue lane (code 4) came out as {out[4]}; check the lane orientation")
    return out, {BOON_AM: am, BOON_HK: hk}


def _mean(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def _respawn_left(p: dict, tick: int, tick_rate: float):
    """Seconds until respawn. Boon's respawn_time is read as a game-clock time; if that
    gives an implausible value it is treated as a duration; otherwise left blank."""
    rt = p.get("respawn_time")
    if rt is None or rt <= 0:
        return ""
    left = rt - tick / tick_rate
    if 0 <= left <= 120:
        return round(left, 1)
    if 0 < rt <= 120:
        return round(rt, 1)
    return ""


def extract_demo(path: Path, game_id, rate: int = SNAPSHOT_RATE) -> list[dict]:
    import polars as pl
    from boon import Demo

    demo = Demo(str(path), preload=False)     # skip kills/damage/abilities: not used here
    players = demo.players.select("steam_id", "hero_id", "team_num")
    if players.filter(pl.col("steam_id").is_null() | pl.col("team_num").is_null()).height:
        _log(f"  skip {path}: roster has missing ids or teams")
        return []
    roster = players.to_dicts()
    by_team = {t: [r for r in roster if r["team_num"] == t] for t in (BOON_AM, BOON_HK)}
    if any(len(v) != TEAM_SIZE for v in by_team.values()) or players["steam_id"].n_unique() != 12:
        _log(f"  skip {path}: not a 6v6 Archmother vs Hidden King roster")
        return []
    ordered = by_team[BOON_AM] + by_team[BOON_HK]          # p1..p6 Archmother, p7..p12 Hidden King
    slot = {r["steam_id"]: i for i, r in enumerate(ordered, start=1)}
    team_of = {r["steam_id"]: r["team_num"] for r in roster}
    names = _hero_names()

    winner = demo.winning_team_num
    start, over = demo.game_start_tick, demo.game_over_tick
    if winner not in (BOON_AM, BOON_HK) or over is None:
        _log(f"  skip {path}: no completed match winner")
        return []
    am_win = int(winner == BOON_AM)
    tick_rate = float(demo.tick_rate)

    samples = _df(demo.snapshots("world_ticks", seconds=rate), "world_ticks")
    ticks = [t for t in samples.get_column("tick").to_list()
             if (start is None or t >= start) and t <= over]
    if not ticks:
        return []

    obj_rows = demo.objectives.sort(["tick", "entity_id", "entity_serial"]).to_dicts()
    lmap, ends = lane_map(obj_rows)
    have_lg_objectives = any(_kind(r["objective_type"]) == "lane_guardian" for r in obj_rows)

    # ---- troopers at the sample ticks; stationary trooper_boss units = lane guardians
    tr = demo.snapshots("troopers", ticks=ticks)
    tr_rows = _df(tr, "troopers").to_dicts() if tr is not None else []
    tr_by_tick = defaultdict(list)
    boss_pts = defaultdict(list)
    for r in tr_rows:
        if r.get("x") is None:
            continue
        tr_by_tick[r["tick"]].append(r)
        if r.get("trooper_type") == "trooper_boss":
            boss_pts[r["entity_id"]].append(r)
    guardians = {}                                         # entity -> (team, lane, max_hp, first, last)
    if not have_lg_objectives:
        for eid, rs in boss_pts.items():
            xs = sorted(r["x"] for r in rs)
            ys = sorted(r["y"] for r in rs)
            mx, my = xs[len(xs) // 2], ys[len(ys) // 2]
            if max(math.hypot(r["x"] - mx, r["y"] - my) for r in rs) < 300 and rs[0]["lane"] in lmap:
                guardians[eid] = (rs[0]["team_num"], rs[0]["lane"],
                                  max(r["max_health"] or 0 for r in rs),
                                  min(r["tick"] for r in rs), max(r["tick"] for r in rs))

    # ---- event streams (same approach as transform.py)
    # Players are read only at the sample ticks (Boon selects those ticks in Rust before
    # building the table), instead of loading every tick of every player. A player missing
    # at one sample tick keeps the state from the previous sample.
    psnap = _df(demo.snapshots("player_ticks", ticks=ticks), "player_ticks")
    cols = [c for c in ("tick", "steam_id", "hero_id", "x", "y", "health", "max_health", "is_alive",
                        "lifestate", "souls", "gold_net_worth", "respawn_time", "kills", "deaths",
                        "assists") if c in psnap.columns]
    p_iter = iter(psnap.select(cols).filter(pl.col("steam_id").is_not_null())
                  .sort(["tick", "steam_id"]).iter_rows(named=True))
    next_p = next(p_iter, None)
    pstate: dict = {}
    o_iter = iter(obj_rows)
    next_o = next(o_iter, None)
    ostate: dict = {}
    mb_iter = iter(demo.mid_boss.filter(pl.col("event") == "killed").sort("tick").iter_rows(named=True))
    next_mb = next(mb_iter, None)
    midboss = {BOON_AM: 0, BOON_HK: 0}
    rf = demo.rift.filter(pl.col("capture_tick").is_not_null() & pl.col("winning_team").is_not_null())
    rf_iter = iter(rf.sort("capture_tick").iter_rows(named=True))
    next_rf = next(rf_iter, None)
    rifts = {BOON_AM: 0, BOON_HK: 0}

    rows = []
    for tick in ticks:
        while next_p is not None and next_p["tick"] <= tick:
            if next_p["steam_id"] in slot:
                pstate[next_p["steam_id"]] = next_p
            next_p = next(p_iter, None)
        while next_o is not None and next_o["tick"] <= tick:
            key = (next_o["entity_id"], next_o["entity_serial"])
            ostate[key] = next_o
            next_o = next(o_iter, None)
        while next_mb is not None and next_mb["tick"] <= tick:
            if next_mb["team_num"] in midboss:
                midboss[next_mb["team_num"]] += 1
            next_mb = next(mb_iter, None)
        while next_rf is not None and next_rf["capture_tick"] <= tick:
            if next_rf["winning_team"] in rifts:
                rifts[next_rf["winning_team"]] += 1
            next_rf = next(rf_iter, None)

        if len(pstate) < len(slot):
            continue
        t_s = demo.tick_to_match_seconds(tick)
        if t_s is None or t_s < 0:
            continue
        row = {"time_s": round(t_s, 1), "am_win": am_win, "hk_win": 1 - am_win,
               "winner": TEAM_NAME[winner], "game": game_id}

        # ---- players
        worth = {BOON_AM: [], BOON_HK: []}
        kills = {BOON_AM: 0, BOON_HK: 0}
        for sid, i in slot.items():
            p = pstate[sid]
            team = team_of[sid]
            alive = p.get("is_alive")
            if alive is None:
                alive = p.get("lifestate", 0) == 0
            nw = p.get("gold_net_worth") or 0
            worth[team].append(nw)
            kills[team] += p.get("kills") or 0
            hero_id = p.get("hero_id") or next(r["hero_id"] for r in roster if r["steam_id"] == sid)
            row.update({
                f"p{i}_hero": names.get(int(hero_id), str(hero_id)),
                f"p{i}_team": TEAM_NAME[team],
                f"p{i}_node": "",
                f"p{i}_souls": nw,
                f"p{i}_hp": (p.get("health") or 0) if alive else 0,
                f"p{i}_hp_max": p.get("max_health") or "",
                f"p{i}_alive": int(bool(alive)),
                f"p{i}_respawn_s": "" if alive else _respawn_left(p, tick, tick_rate),
                f"p{i}_x": round(p["x"], 1) if p.get("x") is not None else "",
                f"p{i}_y": round(p["y"], 1) if p.get("y") is not None else "",
                f"p{i}_souls_unspent": p.get("souls", ""),
                f"p{i}_kills": p.get("kills", ""),
                f"p{i}_deaths": p.get("deaths", ""),
                f"p{i}_assists": p.get("assists", ""),
            })

        # ---- structures
        grp = defaultdict(lambda: [0.0, 0.0])               # node -> [health, max_health]
        shrines = defaultdict(list)
        patrons = {}
        counts = {t: {"walker": 0, "base_guardian": 0, "shrine": 0} for t in TAG}
        for (eid, ser), o in ostate.items():
            team, k = o["team_num"], _kind(o["objective_type"])
            if team not in TAG or k is None or k == "mid_boss":
                continue
            hp, mx = max(o.get("health") or 0, 0), o.get("max_health") or 0
            if k in counts[team] and hp > 0:
                counts[team][k] += 1
            if k == "shrine":
                shrines[team].append(hp / mx if mx else 0.0)
            elif k == "patron":
                if team not in patrons or o["tick"] >= patrons[team][0]["tick"]:
                    patrons[team] = (o, (eid, ser))
            elif o.get("lane") in lmap and mx > 0:
                g = grp[f"{TAG[team]}_{KIND_TAG[k]}_{lmap[o['lane']]}"]
                g[0] += hp
                g[1] += mx
        for eid, (team, lane, mx, first, last) in guardians.items():
            if team not in TAG or not mx:
                continue
            live = next((r for r in tr_by_tick.get(tick, ()) if r["entity_id"] == eid), None)
            hp = live["health"] if live else (mx if tick <= last else 0.0)   # gone for good = dead
            g = grp[f"{TAG[team]}_LG_{lmap[lane]}"]
            g[0] += max(hp or 0, 0)
            g[1] += mx
        for node, (hp, mx) in grp.items():
            kind = {"LG": "lane_guardian", "W": "walker", "BG": "base_guardian"}[node.split("_")[1]]
            row[f"s_{node}_hp"] = round(hp / mx * FULL_HP[kind], 1)
        patron_frac = {}
        for team in TAG:
            fr = shrines.get(team, [])
            sh = sum(fr) * FULL_HP["shrine"] + max(0, 2 - len(fr)) * FULL_HP["shrine"]
            if team in patrons:
                o, key = patrons[team]
                frac = max(o.get("health") or 0, 0) / (o.get("max_health") or 1)
                # Boon patron phase: 0 = normal (first bar), 1 = final (second bar, killable),
                # 2 = transforming (first bar gone, second not yet in play)
                phase = o.get("phase") or 0
                if phase == 1:
                    pat = frac * FULL_HP["patron"]
                elif phase == 2:
                    pat = FULL_HP["patron"]
                else:
                    pat = frac * FULL_HP["patron"] + FULL_HP["patron"]
                patron_frac[team] = round(frac, 4)
            else:
                pat, patron_frac[team] = 2 * FULL_HP["patron"], 1.0
            row[f"s_{TAG[team]}_END_hp"] = round(sh + pat, 1)

        # ---- lanes: count, avg HP fraction, and the front of each team's troopers
        lane_tr = defaultdict(list)
        for r in tr_by_tick.get(tick, ()):
            if r.get("trooper_type") == "trooper" and r["team_num"] in TAG and r.get("lane") in lmap:
                lane_tr[(lmap[r["lane"]], r["team_num"])].append(r)
        for ln in LANES:
            for team in TAG:
                t = TAG[team].lower()
                trs = lane_tr.get((ln, team), [])
                row[f"lane_{ln}_{t}_count"] = len(trs)
                row[f"lane_{ln}_{t}_node"] = ""
                if trs:
                    fr = [(r["health"] or 0) / r["max_health"] for r in trs if r.get("max_health")]
                    row[f"lane_{ln}_{t}_avg_hp"] = round(sum(fr) / len(fr), 4) if fr else ""
                    own, enemy = ends[team], ends[BOON_HK if team == BOON_AM else BOON_AM]
                    dx, dy = enemy[0] - own[0], enemy[1] - own[1]
                    trs.sort(key=lambda r: -((r["x"] - own[0]) * dx + (r["y"] - own[1]) * dy))
                    fx, fy = _mean([(r["x"], r["y"]) for r in trs[:WAVE]])
                    row[f"lane_{ln}_{t}_x"], row[f"lane_{ln}_{t}_y"] = round(fx, 1), round(fy, 1)
                else:
                    row[f"lane_{ln}_{t}_avg_hp"] = ""

        # ---- team extras (from transform.py)
        for team in TAG:
            t = TAG[team].lower()
            row.update({
                f"{t}_net_worth": sum(worth[team]), f"{t}_kills": kills[team],
                f"{t}_structures": sum(counts[team].values()), f"{t}_walkers": counts[team]["walker"],
                f"{t}_barracks": counts[team]["base_guardian"], f"{t}_shrines": counts[team]["shrine"],
                f"{t}_patron_frac": patron_frac[team], f"{t}_gini": round(_gini(worth[team]), 4),
                f"{t}_midboss": midboss[team], f"{t}_rifts": rifts[team]})
        hk_nw = sum(worth[BOON_HK])
        row["soul_ratio"] = round(sum(worth[BOON_AM]) / hk_nw, 4) if hk_nw else ""
        rows.append(row)
    return rows


def _fetch_job(mid):
    """Download one replay (runs on a thread). Returns its path, or None if unavailable."""
    url = get_demo_url(mid)
    if not url:
        _log(f"  {mid}: no demo url, skipped")
        return None
    return download_demo(mid, url)


def _parse_job(mid, path: str):
    """Parse one replay (runs in its own process). Never raises."""
    try:
        return mid, path, extract_demo(Path(path), mid), None
    except Exception as e:  # noqa: BLE001  one bad replay should not stop the run
        return mid, path, [], f"{type(e).__name__}: {e}"


def pull(out_csv: Path, matches: int, since_days: float, to_days: float, min_badge: int,
         demo_paths: list[str] | None = None, keep_demos: bool = True,
         workers: int | None = None, downloads: int = 4):
    """Downloads run on `downloads` threads; each finished replay is parsed in a pool of
    `workers` processes (default: CPU cores, max 4 - every parse holds a replay in memory),
    so downloading, parsing and writing overlap. Each game's rows are written together."""
    import os
    from concurrent.futures import (ALL_COMPLETED, FIRST_COMPLETED, ProcessPoolExecutor,
                                    ThreadPoolExecutor, wait)

    workers = workers or max(1, min(4, os.cpu_count() or 1))
    cols = header()
    stats = {"rows": 0, "games": 0}

    with open(out_csv, "w", newline="") as f, \
            ProcessPoolExecutor(max_workers=workers) as parse_pool, \
            ThreadPoolExecutor(max_workers=max(1, downloads)) as dl_pool:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        parsing = set()

        def collect(block: bool):
            nonlocal parsing
            if not parsing:
                return
            done, parsing = wait(parsing, timeout=None if block else 0,
                                 return_when=ALL_COMPLETED if block else FIRST_COMPLETED)
            for fut in done:
                mid, path, rows, err = fut.result()
                if err:
                    _log(f"  {mid}: failed ({err})")
                    continue
                w.writerows(rows)
                f.flush()
                stats["rows"] += len(rows)
                stats["games"] += bool(rows)
                _log(f"  {mid}: {len(rows)} rows")
                if not keep_demos and not demo_paths:
                    Path(path).unlink(missing_ok=True)

        if demo_paths:
            parsing = {parse_pool.submit(_parse_job, Path(p).stem, str(p)) for p in demo_paths}
        else:
            ids = find_matches(matches, since_days, to_days, min_badge)
            _log(f"{len(ids)} matches with average badge >= {min_badge}; "
                 f"{downloads} download threads, {workers} parse processes")
            fetching = {dl_pool.submit(_fetch_job, mid): mid for mid in ids}
            while fetching:
                done, _ = wait(fetching, return_when=FIRST_COMPLETED)
                for fut in done:
                    mid = fetching.pop(fut)
                    try:
                        path = fut.result()
                    except Exception as e:  # noqa: BLE001
                        _log(f"  {mid}: download failed ({type(e).__name__}: {e})")
                        continue
                    if path is not None:
                        parsing.add(parse_pool.submit(_parse_job, mid, str(path)))
                collect(block=False)
        collect(block=True)
    _log(f"wrote {stats['rows']} rows from {stats['games']} games -> {out_csv}")


# ======================================================================================
# Coordinates -> nodes
# ======================================================================================

class RangeLocator:
    """Node lookup from node_ranges.txt (polygons) or node_regions.json (grid)."""

    _line = re.compile(r"^\[(?P<name>[^:\]]+): centre \((?P<x>-?[\d.]+), (?P<y>-?[\d.]+)\)")
    _pt = re.compile(r"\((-?[\d.]+),(-?[\d.]+)\)")

    def __init__(self, path: str):
        self.grid = None
        self.centers: dict[str, tuple] = {}
        self.polys: dict[str, list] = {}
        if str(path).endswith(".json"):
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from expectiastar.nodemap import NodeLocator
            self.grid = NodeLocator(path)
            self.centers = dict(self.grid.centers)
            return
        with open(path) as f:
            for line in f:
                m = self._line.match(line.strip())
                if not m:
                    continue
                name = m["name"].strip()
                self.centers[name] = (float(m["x"]), float(m["y"]))
                rings = []
                if "| polygon " in line:
                    for ring in line.split("| polygon ", 1)[1].rstrip().rstrip("]").split(" ; "):
                        pts = [(float(a), float(b)) for a, b in self._pt.findall(ring)]
                        if len(pts) >= 3:
                            xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                            rings.append((min(xs), min(ys), max(xs), max(ys), pts))
                self.polys[name] = rings
        if not self.centers:
            raise SystemExit(f"no node lines found in {path}")

    @staticmethod
    def _inside(x, y, pts) -> bool:
        inside = False
        j = len(pts) - 1
        for i in range(len(pts)):
            xi, yi = pts[i]
            xj, yj = pts[j]
            if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
                inside = not inside
            j = i
        return inside

    def nearest(self, x, y, among=None) -> str:
        names = among or self.centers
        return min(names, key=lambda n: (self.centers[n][0] - x) ** 2 + (self.centers[n][1] - y) ** 2)

    def locate(self, x: float, y: float) -> str:
        if self.grid is not None:
            return self.grid.locate(x, y)
        hits = [n for n, rings in self.polys.items()
                if any(x0 <= x <= x1 and y0 <= y <= y1 and self._inside(x, y, pts)
                       for x0, y0, x1, y1, pts in rings)]
        if len(hits) == 1:
            return hits[0]
        return self.nearest(x, y, hits or None)          # on a border or outside the map


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def to_nodes(ranges_path: str, src_csv: str, dst_csv: str):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from expectiastar.mapdata import DEFAULT_MAP
    lane_paths = DEFAULT_MAP["lanes"]
    loc = RangeLocator(ranges_path)
    missing = [n for n in DEFAULT_MAP["nodes"] if n not in loc.centers]
    if missing:
        _log(f"warning: no range for {missing}; nobody will be placed there")

    n = 0
    with open(src_csv, newline="") as fi, open(dst_csv, "w", newline="") as fo:
        rd = csv.DictReader(fi)
        w = csv.DictWriter(fo, fieldnames=rd.fieldnames)
        w.writeheader()
        for row in rd:
            i = 1
            while f"p{i}_team" in row:
                team = str(row[f"p{i}_team"]).lower()
                end = "AM_END" if team.startswith("arch") or team == "am" else "HK_END"
                x, y = _num(row.get(f"p{i}_x")), _num(row.get(f"p{i}_y"))
                if row.get(f"p{i}_alive") in ("0", 0):
                    row[f"p{i}_node"] = end                  # the model puts the dead at base
                elif x is not None and y is not None:
                    row[f"p{i}_node"] = loc.locate(x, y)
                else:
                    row[f"p{i}_node"] = end
                i += 1
            for ln, path in lane_paths.items():
                on_lane = [p for p in path if p in loc.centers]
                for t in ("am", "hk"):
                    x, y = _num(row.get(f"lane_{ln}_{t}_x")), _num(row.get(f"lane_{ln}_{t}_y"))
                    if x is None or y is None or not on_lane:
                        continue
                    node = loc.locate(x, y)
                    if node not in path:                   # wave must sit on its own lane
                        node = loc.nearest(x, y, on_lane)
                    row[f"lane_{ln}_{t}_node"] = node
            w.writerow(row)
            n += 1
    _log(f"{n} rows -> {dst_csv}")


# ======================================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pull", help="download + parse matches -> match_data_top.csv")
    p.add_argument("--out", default="match_data_top.csv")
    p.add_argument("--matches", type=int, default=20, help="how many matches to request")
    p.add_argument("--since-days", type=float, default=8, help="oldest match, days ago")
    p.add_argument("--to-days", type=float, default=1, help="newest match, days ago")
    p.add_argument("--min-badge", type=int, default=MIN_BADGE,
                   help="minimum average badge (101 = Ascendant I, 111 = Eternus I)")
    p.add_argument("--demos", nargs="+", help="parse these .dem files instead of downloading")
    p.add_argument("--delete-demos", action="store_true", help="remove replays after parsing")
    p.add_argument("--workers", type=int, help="replays parsed at once (default: cores, max 4)")
    p.add_argument("--downloads", type=int, default=4, help="replays downloaded at once")
    q = sub.add_parser("nodes", help="coordinates -> node ids -> match_data_top_node.csv")
    q.add_argument("ranges", help="node_ranges.txt (or node_regions.json) from expectiastar.nodemap")
    q.add_argument("csv", nargs="?", default="match_data_top.csv")
    q.add_argument("--out", default="match_data_top_node.csv")
    a = ap.parse_args(argv)
    if a.cmd == "pull":
        pull(Path(a.out), a.matches, a.since_days, a.to_days, a.min_badge, a.demos,
             not a.delete_demos, a.workers, a.downloads)
    else:
        to_nodes(a.ranges, a.csv, a.out)


if __name__ == "__main__":
    main()
