"""World-coordinate node map from Boon demos, and node regions ("brushfire" domains).

Pipeline (python -m expectiastar.nodemap build demo1.dem demo2.dem ...):

1. Read anchors from each demo (2D only, height ignored):
   - structures:  boon `objectives` (walker, barracks = base guardian, shrine + patron = END node)
                  lane guardians: objectives if Boon labels them, else stationary `trooper_boss`
                  units from `troopers`
   - curiosity (tunnel) shops: player positions while `in_item_shop` is set, clustered;
                  clusters inside a base (regen zone) are the team shops and are dropped,
                  and the shop closest to each middle-lane guardian (HK_LG_M, AM_LG_M) is
                  dropped too (it belongs to the guardian's node); the remaining clusters
                  nearest the drawn SHOP_N / SHOP_S become those nodes
   - mid boss:    `objectives` row with objective_type == "mid_boss"      -> MID_3
   - rifts:       boon `rift` table, by lane                             -> MID_1 / MID_5
   Also every alive player / trooper position is kept as a "walkable" sample.
2. Align the hand-drawn node map (mapdata.DEFAULT_MAP) to the world with a similarity
   transform, trying every lane-code -> L/M/R assignment and keeping the best fit; then an
   affine fit for the final prediction.
3. Nodes with no data (junctions, MID_2, MID_4, any anchor that was missing) are placed at
   their predicted position and relaxed so that edge lengths move toward the average edge
   length of the anchored map; the team mirror symmetry of the map is then enforced.
4. Brushfire: every node burns outward from its centre over a 2D grid. Its speed grows a
   little with its isolation (mean distance to its graph neighbours); fire spreads 3x
   slower through cells nobody ever stood in (walls, buildings). Each cell belongs to the
   fire that reached it first. These cells are the node's range of locations.

Outputs (in --out, default ./nodemap_out):
  node_regions.json  everything: centres, speeds, bbox, polygons and the label grid
  node_ranges.txt    one readable line per node: [NODE: centre | x range | y range | polygon]
  world_map.json     DEFAULT_MAP with world coordinates (GameMap.from_json can load it)
  node_regions.png   preview (only if matplotlib is installed)

Then:  python -m expectiastar.nodemap locate nodemap_out/node_regions.json players.csv
adds a `<prefix>node` column for every x/y column pair (x,y / p0_x,p0_y / center_x,center_y).
"""
from __future__ import annotations

import argparse
import copy
import csv
import heapq
import itertools
import json
import math
import os
import sys
from collections import defaultdict

from .mapdata import AM, HK, DEFAULT_MAP

BOON_TEAM = {2: HK, 3: AM}          # boon team_num -> our team (2 Hidden King, 3 Archmother)
TEAM_TAG = {AM: "AM", HK: "HK"}
WORLD_HALF = 16384.0                # Source 2 addressable half-extent (Hammer units)
STRUCT_TAG = {"walker": "W", "barracks": "BG", "guardian": "LG"}


def _warn(msg: str):
    print(f"[nodemap] {msg}", file=sys.stderr)


# --------------------------------------------------------------------------------------
# 1. Collect anchors from Boon demos
# --------------------------------------------------------------------------------------

def _rows(df):
    """Polars DataFrame (or anything similar) -> list of dicts."""
    if df is None:
        return []
    if hasattr(df, "rows"):
        try:
            return df.rows(named=True)
        except TypeError:
            pass
    if hasattr(df, "to_dicts"):
        return df.to_dicts()
    return list(df)


def _ok(*vals) -> bool:
    return all(v is not None and not (isinstance(v, float) and math.isnan(v)) for v in vals)


def collect_demo(path: str, player_every_s: float = 1.0, trooper_every_s: float = 10.0) -> dict:
    """Read one .dem with Boon and return the raw anchor samples it contains."""
    from boon import Demo  # imported here so `locate` works without boon installed

    demo = Demo(path, preload=False)
    out = {"demo": os.path.basename(path), "objectives": [], "guardians": [],
           "rifts": [], "shop": [], "walk": []}
    rate = float(demo.tick_rate)
    start = demo.game_start_tick if demo.game_start_tick is not None else 0
    end = demo.game_over_tick if demo.game_over_tick is not None else demo.total_ticks

    # -- structures + mid boss (one row per change: keep one position per entity lifetime)
    try:
        seen = {}
        for r in _rows(demo.objectives):
            key = (r.get("entity_id"), r.get("entity_serial"))
            if key in seen or not _ok(r.get("x"), r.get("y")):
                continue
            seen[key] = True
            out["objectives"].append({
                "type": str(r.get("objective_type", "")).lower(),
                "team": r.get("team_num"), "lane": r.get("lane") or 0,
                "x": float(r["x"]), "y": float(r["y"])})
    except Exception as e:  # noqa: BLE001
        _warn(f"{path}: objectives unavailable ({e})")

    # -- rifts
    try:
        for r in _rows(getattr(demo, "rift", None)):
            if _ok(r.get("x"), r.get("y")):
                out["rifts"].append({"lane": r.get("lane") or 0,
                                     "x": float(r["x"]), "y": float(r["y"])})
    except Exception as e:  # noqa: BLE001
        _warn(f"{path}: rift table unavailable ({e})")

    # -- players: shop flag samples + walkable samples
    step = max(1, int(round(rate * player_every_s)))
    try:
        snap = demo.snapshots("player_ticks", ticks=list(range(start, end, step)))
        for r in _rows(snap):
            if not _ok(r.get("x"), r.get("y")):
                continue
            alive = r.get("is_alive")
            if alive is None:
                alive = r.get("lifestate", 0) == 0
            if not alive:
                continue
            x, y = float(r["x"]), float(r["y"])
            out["walk"].append((x, y))
            if r.get("in_item_shop"):
                out["shop"].append((x, y, bool(r.get("in_regen_zone"))))
    except Exception as e:  # noqa: BLE001
        _warn(f"{path}: player_ticks unavailable ({e})")

    # -- troopers: walkable samples + stationary "trooper_boss" units (lane guardians)
    step = max(1, int(round(rate * trooper_every_s)))
    try:
        snap = demo.snapshots("troopers", ticks=list(range(start, end, step)))
        boss = defaultdict(list)
        for r in _rows(snap):
            if not _ok(r.get("x"), r.get("y")):
                continue
            x, y = float(r["x"]), float(r["y"])
            if str(r.get("trooper_type", "")) == "trooper_boss":
                boss[(r.get("entity_id"), r.get("team_num"), r.get("lane") or 0)].append((x, y))
            else:
                out["walk"].append((x, y))
        for (_eid, team, lane), pts in boss.items():
            mx = sorted(p[0] for p in pts)[len(pts) // 2]
            my = sorted(p[1] for p in pts)[len(pts) // 2]
            spread = max(math.hypot(p[0] - mx, p[1] - my) for p in pts)
            if spread < 300.0:  # guardians do not move; anything mobile is not a tower
                out["guardians"].append({"team": team, "lane": lane, "x": mx, "y": my})
    except Exception as e:  # noqa: BLE001
        _warn(f"{path}: troopers unavailable ({e})")

    _warn(f"{out['demo']}: {len(out['objectives'])} objectives, {len(out['guardians'])} guardians, "
          f"{len(out['rifts'])} rifts, {len(out['shop'])} shop samples, {len(out['walk'])} walk samples")
    return out


def pool_anchors(demos: list[dict]) -> dict:
    """Average the per-demo samples into anchor groups keyed by what they are."""
    groups = defaultdict(list)    # key -> list of (x, y)
    for d in demos:
        for o in d["objectives"]:
            team = BOON_TEAM.get(o["team"])
            t = o["type"]
            if t in ("shrine", "patron") and team is not None:
                groups[("end", team, 0)].append((o["x"], o["y"]))
            elif t == "mid_boss":
                groups[("mid_boss", None, 0)].append((o["x"], o["y"]))
            elif team is not None and o["lane"]:
                if t == "walker":
                    groups[("walker", team, o["lane"])].append((o["x"], o["y"]))
                elif t == "barracks":
                    groups[("barracks", team, o["lane"])].append((o["x"], o["y"]))
                elif "guardian" in t and "base" not in t:
                    groups[("guardian", team, o["lane"])].append((o["x"], o["y"]))
        for g in d["guardians"]:
            team = BOON_TEAM.get(g["team"])
            if team is not None and g["lane"]:
                groups[("guardian", team, g["lane"])].append((g["x"], g["y"]))
        for r in d["rifts"]:
            groups[("rift", None, r["lane"])].append((r["x"], r["y"]))
    return {k: (_mean(v), len(v)) for k, v in groups.items()}


def _mean(pts):
    return (sum(p[0] for p in pts) / len(pts), sum(p[1] for p in pts) / len(pts))


def cluster_shops(samples, cell: float = 300.0, min_samples: int = 5):
    """Grid connected components of `in_item_shop` positions -> list of clusters."""
    cells = defaultdict(list)
    for x, y, regen in samples:
        cells[(int(math.floor(x / cell)), int(math.floor(y / cell)))].append((x, y, regen))
    seen, clusters = set(), []
    for c0 in cells:
        if c0 in seen:
            continue
        stack, pts = [c0], []
        seen.add(c0)
        while stack:
            c = stack.pop()
            pts.extend(cells[c])
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    nb = (c[0] + dx, c[1] + dy)
                    if nb in cells and nb not in seen:
                        seen.add(nb)
                        stack.append(nb)
        if len(pts) >= min_samples:
            clusters.append({"center": _mean(pts), "n": len(pts),
                             "regen_frac": sum(p[2] for p in pts) / len(pts)})
    return clusters


# --------------------------------------------------------------------------------------
# 2. Align the drawing to the world
# --------------------------------------------------------------------------------------

def _drawing(spec) -> dict[str, complex]:
    # drawing pixels have y pointing down; world has +Y up -> flip y first
    return {n: complex(d["pos"][0], -d["pos"][1]) for n, d in spec["nodes"].items()}


def fit_similarity(pairs, reflect: bool = False):
    """w ~ a*d + b (rotation+uniform scale), or a*conj(d) + b if reflect. Returns (f, rms)."""
    ds = [p[0].conjugate() if reflect else p[0] for p in pairs]
    ws = [p[1] for p in pairs]
    md, mw = sum(ds) / len(ds), sum(ws) / len(ws)
    den = sum(abs(d - md) ** 2 for d in ds) or 1.0
    a = sum((d - md).conjugate() * (w - mw) for d, w in zip(ds, ws)) / den
    b = mw - a * md

    def f(z: complex) -> complex:
        return a * (z.conjugate() if reflect else z) + b

    rms = math.sqrt(sum(abs(f(p[0]) - p[1]) ** 2 for p in pairs) / len(pairs))
    return f, rms


def fit_affine(pairs):
    """Least-squares 2D affine map; None if degenerate or if it mirrors the drawing."""
    if len(pairs) < 4:
        return None
    # normal equations for [x y 1] * M = [X Y]
    s = [[0.0] * 3 for _ in range(3)]
    tx, ty = [0.0] * 3, [0.0] * 3
    for d, w in pairs:
        v = (d.real, d.imag, 1.0)
        for i in range(3):
            for j in range(3):
                s[i][j] += v[i] * v[j]
            tx[i] += v[i] * w.real
            ty[i] += v[i] * w.imag
    cx, cy = _solve3(s, tx), _solve3(s, ty)
    if cx is None or cy is None or cx[0] * cy[1] - cx[1] * cy[0] <= 0:
        return None
    return lambda z: complex(cx[0] * z.real + cx[1] * z.imag + cx[2],
                             cy[0] * z.real + cy[1] * z.imag + cy[2])


def _solve3(a, b):
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(3):
        p = max(range(c, 3), key=lambda r: abs(m[r][c]))
        if abs(m[p][c]) < 1e-12:
            return None
        m[c], m[p] = m[p], m[c]
        for r in range(3):
            if r != c:
                k = m[r][c] / m[c][c]
                for j in range(c, 4):
                    m[r][j] -= k * m[c][j]
    return [m[i][3] / m[i][i] for i in range(3)]


def anchor_targets(anchors: dict, lane_map: dict) -> dict[str, complex]:
    """Anchor groups -> {node name: world point} under a lane-code -> L/M/R assignment."""
    t = {}
    for (kind, team, lane), (pt, _n) in anchors.items():
        z = complex(*pt)
        if kind == "end":
            t[f"{TEAM_TAG[team]}_END"] = z
        elif kind == "mid_boss":
            t["MID_3"] = z
        elif kind in STRUCT_TAG and lane in lane_map:
            t[f"{TEAM_TAG[team]}_{STRUCT_TAG[kind]}_{lane_map[lane]}"] = z
    return t


def align(spec, anchors):
    """Pick the lane-code assignment that best fits the drawing. Returns (lane_map, f, rms)."""
    draw = _drawing(spec)
    counts = defaultdict(int)
    for (kind, _team, lane), (_pt, n) in anchors.items():
        if kind in STRUCT_TAG and lane:
            counts[lane] += n
    codes = sorted(counts, key=lambda c: -counts[c])[:3]
    best = None
    for names in itertools.permutations(["L", "M", "R"], len(codes)):
        lane_map = dict(zip(codes, names))
        tg = anchor_targets(anchors, lane_map)
        pairs = [(draw[n], z) for n, z in tg.items() if n in draw]
        if len(pairs) < 3:
            continue
        f, rms = fit_similarity(pairs)
        if best is None or rms < best[2]:
            best = (lane_map, f, rms)
    if best is None:
        raise SystemExit("not enough structure anchors to align the map (need 3+)")
    return best


# --------------------------------------------------------------------------------------
# 3. Fill the missing nodes
# --------------------------------------------------------------------------------------

def place_nodes(spec, anchors, shop_clusters, relax_iters: int = 300, use_symmetry: bool = True):
    draw = _drawing(spec)
    lane_map, sim, sim_rms = align(spec, anchors)
    fixed = anchor_targets(anchors, lane_map)
    source = {n: "structure" for n in fixed}
    source.update({"MID_3": "mid_boss"} if "MID_3" in fixed else {})

    def predictor():
        pairs = [(draw[n], z) for n, z in fixed.items() if n in draw]
        return fit_affine(pairs) or fit_similarity(pairs)[0]

    pred = predictor()
    # rifts -> MID_1 / MID_5 (by lane code when known, otherwise by the nearest prediction)
    rift_nodes = {"L": "MID_1", "R": "MID_5"}
    rift_pts = defaultdict(list)
    for (kind, _t, lane), (pt, n) in anchors.items():
        if kind != "rift":
            continue
        z = complex(*pt)
        node = rift_nodes.get(lane_map.get(lane))
        if node is None:
            node = min(rift_nodes.values(), key=lambda m: abs(pred(draw[m]) - z))
        rift_pts[node].extend([z] * n)
    for node, zs in rift_pts.items():
        if node in draw:
            fixed[node] = sum(zs) / len(zs)
            source[node] = "rift"
    # curiosity shops: drop base (regen) clusters, then drop the shop beside each middle-lane
    # guardian (those shops are part of the guardian's node), match the rest to SHOP_N / SHOP_S
    pred = predictor()
    tunnel = [c for c in shop_clusters if c["regen_frac"] < 0.25]
    guardian_shops = []
    for lg in ("HK_LG_M", "AM_LG_M"):
        if lg not in draw or not tunnel:
            continue
        g = fixed.get(lg, pred(draw[lg]))
        k = min(range(len(tunnel)), key=lambda i: abs(complex(*tunnel[i]["center"]) - g))
        guardian_shops.append(dict(tunnel.pop(k), next_to=lg))
    used = set()
    for node in ("SHOP_N", "SHOP_S"):
        if node not in draw or not tunnel:
            continue
        p = pred(draw[node])
        i = min((i for i in range(len(tunnel)) if i not in used),
                key=lambda i: abs(complex(*tunnel[i]["center"]) - p), default=None)
        if i is None:
            continue
        fixed[node] = complex(*tunnel[i]["center"])
        source[node] = "curiosity_shop"
        used.add(i)
    extra_shops = [tunnel[i] for i in range(len(tunnel)) if i not in used]

    # free nodes: start at the prediction, then relax edge lengths toward the map average
    pred = predictor()
    pos = {n: fixed.get(n, pred(draw[n])) for n in draw}
    edges = [tuple(e) for e in spec["edges"]]
    anchored_len = [abs(fixed[a] - fixed[b]) for a, b in edges if a in fixed and b in fixed]
    mean_len = (sum(anchored_len) / len(anchored_len)) if anchored_len else \
        sum(abs(pos[a] - pos[b]) for a, b in edges) / len(edges)
    target = {(a, b): 0.5 * abs(pred(draw[a]) - pred(draw[b])) + 0.5 * mean_len for a, b in edges}
    free = [n for n in draw if n not in fixed]
    prior = {n: pos[n] for n in free}
    for _ in range(relax_iters):
        for (a, b) in edges:
            if a in fixed and b in fixed:
                continue
            d = pos[b] - pos[a]
            L = abs(d) or 1e-6
            delta = 0.5 * (L - target[(a, b)]) * d / L     # half-step toward the target length
            wa = 0.0 if a in fixed else (1.0 if b in fixed else 0.5)
            wb = 0.0 if b in fixed else (1.0 if a in fixed else 0.5)
            pos[a] += delta * wa
            pos[b] -= delta * wb
        for n in free:                                     # stay near the drawn layout
            pos[n] += 0.1 * (prior[n] - pos[n])
    for n in free:
        source[n] = "estimated"

    sym = None
    if use_symmetry:
        sym = mirror_transform(fixed, mean_len)
        if sym is not None:
            m, _rms = sym
            new = {}
            for n in free:   # average each estimated node with its mirror twin's image
                partner = min(free, key=lambda k: abs(m(pos[k]) - pos[n]))
                if abs(m(pos[partner]) - pos[n]) < 0.5 * mean_len:
                    new[n] = 0.5 * (pos[n] + m(pos[partner]))
            pos.update(new)
            sym = sym[1]
    info = {"lane_codes": {str(k): v for k, v in lane_map.items()}, "similarity_rms": sim_rms,
            "mean_edge_length": mean_len, "mirror_rms": sym,
            "unmatched_shop_clusters": [{"center": list(c["center"]), "n": c["n"]} for c in extra_shops],
            "middle_guardian_shop_clusters": [{"center": list(c["center"]), "n": c["n"],
                                               "next_to": c["next_to"]} for c in guardian_shops],
            "base_shop_clusters": [{"center": list(c["center"]), "n": c["n"]}
                                   for c in shop_clusters if c["regen_frac"] >= 0.25]}
    return pos, source, info


def mirror_transform(fixed: dict, mean_len: float):
    """The map's team symmetry (AM side <-> HK side), fitted on paired structures.

    Two hypotheses: lanes keep their name (a reflection) or swap L<->R (a 180 degree turn).
    Returns (f, rms) for the better one, or None if neither fits well.
    """
    best = None
    for swap, reflect in ((False, True), (True, False), (False, False), (True, True)):
        pairs = []
        for n, z in fixed.items():
            if not n.startswith("AM_"):
                continue
            m = "HK_" + n[3:]
            if swap and n[-2:] in ("_L", "_R"):
                m = m[:-1] + ("R" if n.endswith("_L") else "L")
            if m in fixed:
                pairs.append((z, fixed[m]))
                pairs.append((fixed[m], z))       # the mirror is its own inverse
        if len(pairs) < 6:
            continue
        f, rms = fit_similarity(pairs, reflect=reflect)
        if best is None or rms < best[1]:
            best = (f, rms)
    if best is None or best[1] > 0.25 * mean_len:
        return None
    return best


# --------------------------------------------------------------------------------------
# 4. Brushfire regions
# --------------------------------------------------------------------------------------

def node_speeds(pos: dict, spec, exponent: float = 0.5, lo: float = 0.8, hi: float = 1.25):
    """Isolated nodes burn a bit faster, crowded nodes a bit slower."""
    nbrs = defaultdict(list)
    for a, b in spec["edges"]:
        nbrs[a].append(b)
        nbrs[b].append(a)
    iso = {}
    for n in pos:
        if nbrs[n]:
            iso[n] = sum(abs(pos[n] - pos[m]) for m in nbrs[n]) / len(nbrs[n])
        else:
            iso[n] = min(abs(pos[n] - pos[m]) for m in pos if m != n)
    med = sorted(iso.values())[len(iso) // 2]
    return {n: min(hi, max(lo, (iso[n] / med) ** exponent)) for n in pos}, iso


def brushfire(pos: dict, speed: dict, walk, cell: float = 64.0, margin: float = 1500.0,
              dilate: int = 2, offwalk_cost: float = 3.0):
    names = list(pos)
    xs = [z.real for z in pos.values()] + [p[0] for p in walk]
    ys = [z.imag for z in pos.values()] + [p[1] for p in walk]
    x0 = max(-WORLD_HALF, min(xs) - margin)
    y0 = max(-WORLD_HALF, min(ys) - margin)
    nx = int(math.ceil((min(WORLD_HALF, max(xs) + margin) - x0) / cell))
    ny = int(math.ceil((min(WORLD_HALF, max(ys) + margin) - y0) / cell))
    N = nx * ny

    walkable = None
    if walk:
        walkable = bytearray(N)
        for x, y in walk:
            i, j = int((x - x0) // cell), int((y - y0) // cell)
            for dj in range(-dilate, dilate + 1):
                for di in range(-dilate, dilate + 1):
                    a, b = i + di, j + dj
                    if 0 <= a < nx and 0 <= b < ny:
                        walkable[b * nx + a] = 1

    INF = float("inf")
    dist = [INF] * N
    label = [-1] * N
    heap = []
    for k, n in enumerate(names):
        i = min(nx - 1, max(0, int((pos[n].real - x0) // cell)))
        j = min(ny - 1, max(0, int((pos[n].imag - y0) // cell)))
        idx = j * nx + i
        if label[idx] != -1:
            _warn(f"{n} shares a grid cell with {names[label[idx]]}; use a smaller --cell")
            continue
        dist[idx], label[idx] = 0.0, k
        heap.append((0.0, idx))
    heapq.heapify(heap)
    inv = [1.0 / speed[n] for n in names]
    steps = [(dx, dy, cell * math.hypot(dx, dy)) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
             if dx or dy]
    while heap:
        t, idx = heapq.heappop(heap)
        if t > dist[idx]:
            continue
        lab = label[idx]
        i, j = idx % nx, idx // nx
        for dx, dy, length in steps:
            a, b = i + dx, j + dy
            if not (0 <= a < nx and 0 <= b < ny):
                continue
            nidx = b * nx + a
            c = length * inv[lab]
            if walkable is not None and not walkable[nidx]:
                c *= offwalk_cost
            nt = t + c
            if nt < dist[nidx]:
                dist[nidx] = nt
                label[nidx] = lab
                heapq.heappush(heap, (nt, nidx))
    return {"x0": x0, "y0": y0, "cell": cell, "nx": nx, "ny": ny, "names": names,
            "labels": label, "walkable": walkable}


def region_polygons(grid) -> dict[str, dict]:
    """Trace each node's cells into boundary rings (world coordinates)."""
    nx, ny, lab = grid["nx"], grid["ny"], grid["labels"]
    x0, y0, cs = grid["x0"], grid["y0"], grid["cell"]

    def L(i, j):
        return lab[j * nx + i] if 0 <= i < nx and 0 <= j < ny else -2

    edges = defaultdict(lambda: defaultdict(list))   # label -> start -> [ends]
    for j in range(ny):
        for i in range(nx):
            k = lab[j * nx + i]
            e = edges[k]
            if L(i, j - 1) != k:
                e[(i, j)].append((i + 1, j))
            if L(i + 1, j) != k:
                e[(i + 1, j)].append((i + 1, j + 1))
            if L(i, j + 1) != k:
                e[(i + 1, j + 1)].append((i, j + 1))
            if L(i - 1, j) != k:
                e[(i, j + 1)].append((i, j))
    out = {}
    for k, e in edges.items():
        outer, holes = [], []
        while e:
            start = next(iter(e))
            ring, cur = [start], start
            while True:
                nxt = e[cur].pop()
                if not e[cur]:
                    del e[cur]
                if nxt == start:
                    break
                ring.append(nxt)
                cur = nxt
            ring = _simplify(ring)
            pts = [[round(x0 + i * cs, 1), round(y0 + j * cs, 1)] for i, j in ring]
            area = _area(pts)
            (outer if area > 0 else holes).append(pts)
        out[grid["names"][k]] = {"outer": outer, "holes": holes}
    return out


def _simplify(ring):
    res = []
    n = len(ring)
    for t in range(n):
        p, c, q = ring[t - 1], ring[t], ring[(t + 1) % n]
        if (c[0] - p[0]) * (q[1] - c[1]) - (c[1] - p[1]) * (q[0] - c[0]) != 0:
            res.append(c)
    return res or ring


def _area(pts):
    return 0.5 * sum(pts[i - 1][0] * pts[i][1] - pts[i][0] * pts[i - 1][1] for i in range(len(pts)))


# --------------------------------------------------------------------------------------
# Lookup
# --------------------------------------------------------------------------------------

def _rle(row):
    out, cur, n = [], row[0], 0
    for v in row:
        if v == cur:
            n += 1
        else:
            out += [cur, n]
            cur, n = v, 1
    return out + [cur, n]


class NodeLocator:
    """Load node_regions.json and map world (x, y) -> node name."""

    def __init__(self, path_or_dict):
        d = path_or_dict
        if not isinstance(d, dict):
            with open(d) as f:
                d = json.load(f)
        g = d["grid"]
        self.x0, self.y0, self.cell = g["x0"], g["y0"], g["cell"]
        self.nx, self.ny, self.names = g["nx"], g["ny"], g["names"]
        self.labels = []
        for row in g["rows"]:
            for k in range(0, len(row), 2):
                self.labels.extend([row[k]] * row[k + 1])
        self.centers = {n: tuple(v["center"]) for n, v in d["nodes"].items()}

    def locate(self, x: float, y: float) -> str:
        i = min(self.nx - 1, max(0, int((x - self.x0) // self.cell)))
        j = min(self.ny - 1, max(0, int((y - self.y0) // self.cell)))
        return self.names[self.labels[j * self.nx + i]]


def _xy_pairs(header, spec: str | None):
    if spec:
        pairs = []
        for part in spec.split(";"):
            xc, yc = [s.strip() for s in part.split(",")]
            pairs.append((xc, yc, (xc[:-1] if xc.endswith("x") else xc + "_")))
        return pairs
    cols = set(header)
    return [(c, c[:-1] + "y", c[:-1]) for c in header if c.endswith("x") and c[:-1] + "y" in cols]


def locate_csv(regions: str, src: str, dst: str | None, xy: str | None = None):
    loc = NodeLocator(regions)
    with open(src, newline="") as f:
        rd = csv.DictReader(f)
        header = list(rd.fieldnames or [])
        pairs = _xy_pairs(header, xy)
        if not pairs:
            raise SystemExit("no x/y column pairs found; pass --xy 'x,y' or 'p0_x,p0_y;p1_x,p1_y'")
        new_cols = [p + "node" for _x, _y, p in pairs]
        rows = []
        for r in rd:
            for (xc, yc, p) in pairs:
                try:
                    r[p + "node"] = loc.locate(float(r[xc]), float(r[yc]))
                except (TypeError, ValueError, KeyError):
                    r[p + "node"] = ""
            rows.append(r)
    dst = dst or os.path.splitext(src)[0] + "_nodes.csv"
    with open(dst, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=header + [c for c in new_cols if c not in header])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} rows, {len(pairs)} position column pair(s) -> {dst}")


# --------------------------------------------------------------------------------------
# Build
# --------------------------------------------------------------------------------------

def build(demo_paths, out_dir: str, cell: float = 64.0, spec=None, player_every_s: float = 1.0,
          trooper_every_s: float = 10.0, speed_exp: float = 0.5, speed_lo: float = 0.8,
          speed_hi: float = 1.25, offwalk_cost: float = 3.0, use_symmetry: bool = True):
    spec = spec or DEFAULT_MAP
    demos = [collect_demo(p, player_every_s, trooper_every_s) for p in demo_paths]
    anchors = pool_anchors(demos)
    shop_samples = [s for d in demos for s in d["shop"]]
    walk = [w for d in demos for w in d["walk"]]
    clusters = cluster_shops(shop_samples)

    pos, source, info = place_nodes(spec, anchors, clusters, use_symmetry=use_symmetry)
    speed, iso = node_speeds(pos, spec, speed_exp, speed_lo, speed_hi)
    grid = brushfire(pos, speed, walk, cell=cell, offwalk_cost=offwalk_cost)
    polys = region_polygons(grid)

    nx, lab = grid["nx"], grid["labels"]
    cells_of = defaultdict(list)
    for idx, k in enumerate(lab):
        cells_of[k].append(idx)
    nodes = {}
    for k, n in enumerate(grid["names"]):
        idxs = cells_of.get(k, [])
        if idxs:
            ii = [i % nx for i in idxs]
            jj = [i // nx for i in idxs]
            bbox = [grid["x0"] + min(ii) * cell, grid["y0"] + min(jj) * cell,
                    grid["x0"] + (max(ii) + 1) * cell, grid["y0"] + (max(jj) + 1) * cell]
        else:
            bbox = None
        nodes[n] = {"center": [round(pos[n].real, 1), round(pos[n].imag, 1)],
                    "source": source[n], "isolation": round(iso[n], 1),
                    "speed": round(speed[n], 3), "area": len(idxs) * cell * cell,
                    "bbox": bbox, "polygon": polys.get(n, {"outer": [], "holes": []})}

    os.makedirs(out_dir, exist_ok=True)
    result = {
        "meta": {"units": "Hammer world units, 2D (z ignored), +Y up",
                 "demos": [d["demo"] for d in demos], "teams": {"2": "HK", "3": "AM"},
                 **info, "speed_rule": {"exponent": speed_exp, "clamp": [speed_lo, speed_hi]},
                 "offwalk_cost": offwalk_cost,
                 "anchor_counts": {f"{k[0]}|{k[1]}|{k[2]}": n for k, (_p, n) in anchors.items()}},
        "nodes": nodes,
        "grid": {"x0": grid["x0"], "y0": grid["y0"], "cell": cell, "nx": nx, "ny": grid["ny"],
                 "names": grid["names"],
                 "rows": [_rle(lab[j * nx:(j + 1) * nx]) for j in range(grid["ny"])]},
    }
    with open(os.path.join(out_dir, "node_regions.json"), "w") as f:
        json.dump(result, f)

    world = copy.deepcopy(spec)
    for n in world["nodes"]:
        world["nodes"][n]["pos"] = [round(pos[n].real, 1), round(pos[n].imag, 1)]
    with open(os.path.join(out_dir, "world_map.json"), "w") as f:
        json.dump(world, f, indent=1)

    with open(os.path.join(out_dir, "node_ranges.txt"), "w") as f:
        for n, v in nodes.items():
            f.write(_range_line(n, v) + "\n")
    _plot(result, spec, os.path.join(out_dir, "node_regions.png"))
    print(f"lane codes -> {info['lane_codes']}; drawing fit rms {info['similarity_rms']:.0f} u; "
          f"mean edge {info['mean_edge_length']:.0f} u")
    for n, v in nodes.items():
        print(_range_line(n, v, max_pts=0))
    print(f"wrote {out_dir}/node_regions.json, node_ranges.txt, world_map.json")
    return result


def _range_line(n, v, max_pts: int | None = None):
    cx, cy = v["center"]
    if v["bbox"]:
        b = v["bbox"]
        rng = f"x {b[0]:.0f}..{b[2]:.0f} | y {b[1]:.0f}..{b[3]:.0f}"
    else:
        rng = "no cells"
    s = (f"[{n}: centre ({cx:.0f}, {cy:.0f}) | {rng} | area {v['area'] / 1e6:.1f}M u^2 | "
         f"{v['source']}")
    if max_pts != 0:
        rings = v["polygon"]["outer"]
        poly = " ; ".join(" ".join(f"({x:.0f},{y:.0f})" for x, y in r) for r in rings)
        s += f" | polygon {poly}"
    return s + "]"


def _plot(result, spec, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return
    g = result["grid"]
    loc = NodeLocator(result)
    import random
    rnd = random.Random(7)
    colors = [(rnd.random() * 0.6 + 0.3, rnd.random() * 0.6 + 0.3, rnd.random() * 0.6 + 0.3)
              for _ in g["names"]]
    img = [[colors[loc.labels[j * g["nx"] + i]] for i in range(g["nx"])] for j in range(g["ny"])]
    ext = [g["x0"], g["x0"] + g["nx"] * g["cell"], g["y0"], g["y0"] + g["ny"] * g["cell"]]
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest")
    c = {n: v["center"] for n, v in result["nodes"].items()}
    for a, b in spec["edges"]:
        ax.plot([c[a][0], c[b][0]], [c[a][1], c[b][1]], color="k", lw=0.6, alpha=0.5)
    for n, (x, y) in c.items():
        mark = "o" if result["nodes"][n]["source"] != "estimated" else "x"
        ax.plot(x, y, mark, color="k", ms=4)
        ax.annotate(n, (x, y), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_title("Node regions (o = from data, x = estimated)")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m expectiastar.nodemap")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="estimate node centres from demos and burn node regions")
    b.add_argument("demos", nargs="+", help=".dem files (2-5 is plenty)")
    b.add_argument("--out", default="nodemap_out")
    b.add_argument("--map", help="GameMap JSON to use instead of DEFAULT_MAP (drawing coords)")
    b.add_argument("--cell", type=float, default=64.0, help="grid cell size in world units")
    b.add_argument("--player-every", type=float, default=1.0, help="seconds between player samples")
    b.add_argument("--trooper-every", type=float, default=10.0, help="seconds between trooper samples")
    b.add_argument("--speed-exp", type=float, default=0.5)
    b.add_argument("--speed-min", type=float, default=0.8)
    b.add_argument("--speed-max", type=float, default=1.25)
    b.add_argument("--offwalk-cost", type=float, default=3.0,
                   help="fire slows by this factor where nobody was ever seen (1 = ignore walls)")
    b.add_argument("--no-symmetry", action="store_true")
    lo = sub.add_parser("locate", help="add a node column for each x/y pair of a CSV")
    lo.add_argument("regions", help="node_regions.json from build")
    lo.add_argument("csv")
    lo.add_argument("-o", "--output")
    lo.add_argument("--xy", help="column pairs, e.g. 'x,y' or 'p0_x,p0_y;p1_x,p1_y' (default: auto)")
    a = ap.parse_args(argv)
    if a.cmd == "build":
        spec = None
        if a.map:
            with open(a.map) as f:
                spec = json.load(f)
        build(a.demos, a.out, cell=a.cell, spec=spec, player_every_s=a.player_every,
              trooper_every_s=a.trooper_every, speed_exp=a.speed_exp, speed_lo=a.speed_min,
              speed_hi=a.speed_max, offwalk_cost=a.offwalk_cost, use_symmetry=not a.no_symmetry)
    else:
        locate_csv(a.regions, a.csv, a.output, a.xy)


if __name__ == "__main__":
    main()
