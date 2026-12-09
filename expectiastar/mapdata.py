"""Map knowledge base: the node graph from the hand-drawn map.

Team 0 = Archmother (bottom of the drawing, MAX). Team 1 = Hidden King (top, MIN).
Each lane path runs from the Archmother end node (index 0) to the Hidden King end node (last index).
Tiers: 1 = Lane Guardian (outer), 2 = Walker, 3 = Base Guardian. "end" = shrines + patron, merged.
To use another map, pass GameMap(your_spec) or GameMap.from_json(path) with the same layout.
"""
from __future__ import annotations

import json
from collections import deque

AM, HK = 0, 1
TEAM_NAMES = {AM: "Archmother", HK: "Hidden King"}


def _n(x, y, team=None, structure=None, lane=None, tier=None):
    d = {"pos": [x, y], "team": team, "structure": structure}
    if lane:
        d["lane"] = lane
        d["tier"] = tier
    return d


DEFAULT_MAP = {
    "nodes": {
        # ---- Hidden King side (top) ----
        "HK_END":  _n(1090, 235, HK, "end"),
        "HK_BG_L": _n(930, 370, HK, "base_guardian", "L", 3),
        "HK_BG_M": _n(1078, 378, HK, "base_guardian", "M", 3),
        "HK_BG_R": _n(1265, 340, HK, "base_guardian", "R", 3),
        "HK_W_L":  _n(770, 455, HK, "walker", "L", 2),
        "J_HK_L":  _n(915, 490),
        "HK_W_M":  _n(1090, 505, HK, "walker", "M", 2),
        "J_HK_R":  _n(1280, 460),
        "HK_W_R":  _n(1485, 440, HK, "walker", "R", 2),
        "HK_LG_L": _n(790, 615, HK, "lane_guardian", "L", 1),
        "SHOP_N":  _n(945, 612),            # shared shop (ignored for now)
        "HK_LG_M": _n(1100, 615, HK, "lane_guardian", "M", 1),
        "J_N_R":   _n(1305, 600),
        "HK_LG_R": _n(1525, 605, HK, "lane_guardian", "R", 1),
        # ---- middle row ----
        "MID_1": _n(798, 775), "MID_2": _n(945, 760), "MID_3": _n(1090, 745),
        "MID_4": _n(1305, 750), "MID_5": _n(1507, 748),
        # ---- Archmother side (bottom) ----
        "AM_LG_L": _n(775, 950, AM, "lane_guardian", "L", 1),
        "J_S_L":   _n(950, 920),
        "AM_LG_M": _n(1090, 900, AM, "lane_guardian", "M", 1),
        "SHOP_S":  _n(1285, 895),           # shared shop (ignored for now)
        "AM_LG_R": _n(1480, 900, AM, "lane_guardian", "R", 1),
        "AM_W_L":  _n(815, 1115, AM, "walker", "L", 2),
        "J_AM_L":  _n(955, 1080),
        "AM_W_M":  _n(1110, 1055, AM, "walker", "M", 2),
        "J_AM_R":  _n(1280, 1045),
        "AM_W_R":  _n(1488, 1055, AM, "walker", "R", 2),
        "AM_BG_L": _n(935, 1230, AM, "base_guardian", "L", 3),
        "AM_BG_M": _n(1130, 1185, AM, "base_guardian", "M", 3),
        "AM_BG_R": _n(1360, 1200, AM, "base_guardian", "R", 3),
        "AM_END":  _n(1190, 1335, AM, "end"),
    },
    "edges": [
        # Hidden King base
        ["HK_END", "HK_BG_L"], ["HK_END", "HK_BG_M"], ["HK_END", "HK_BG_R"],
        ["HK_BG_L", "HK_BG_M"], ["HK_BG_M", "HK_BG_R"],
        ["HK_BG_L", "HK_W_L"], ["HK_BG_M", "J_HK_L"], ["HK_BG_M", "HK_W_M"],
        ["HK_BG_M", "J_HK_R"], ["HK_BG_R", "HK_W_R"],
        ["HK_W_L", "J_HK_L"], ["J_HK_L", "HK_W_M"], ["HK_W_M", "J_HK_R"], ["J_HK_R", "HK_W_R"],
        ["HK_W_L", "HK_LG_L"], ["J_HK_L", "SHOP_N"], ["HK_W_M", "HK_LG_M"],
        ["J_HK_R", "J_N_R"], ["HK_W_R", "HK_LG_R"],
        ["HK_LG_L", "SHOP_N"], ["SHOP_N", "HK_LG_M"], ["HK_LG_M", "J_N_R"], ["J_N_R", "HK_LG_R"],
        # middle
        ["HK_LG_L", "MID_1"], ["SHOP_N", "MID_2"], ["HK_LG_M", "MID_3"],
        ["J_N_R", "MID_4"], ["HK_LG_R", "MID_5"],
        ["MID_1", "MID_2"], ["MID_2", "MID_3"], ["MID_3", "MID_4"], ["MID_4", "MID_5"],
        ["MID_1", "AM_LG_L"], ["MID_2", "J_S_L"], ["MID_3", "AM_LG_M"],
        ["MID_4", "SHOP_S"], ["MID_5", "AM_LG_R"],
        # Archmother base
        ["AM_LG_L", "J_S_L"], ["J_S_L", "AM_LG_M"], ["AM_LG_M", "SHOP_S"], ["SHOP_S", "AM_LG_R"],
        ["AM_LG_L", "AM_W_L"], ["J_S_L", "J_AM_L"], ["AM_LG_M", "AM_W_M"],
        ["SHOP_S", "J_AM_R"], ["AM_LG_R", "AM_W_R"],
        ["AM_W_L", "J_AM_L"], ["J_AM_L", "AM_W_M"], ["AM_W_M", "J_AM_R"], ["J_AM_R", "AM_W_R"],
        ["AM_W_L", "AM_BG_L"], ["J_AM_L", "AM_BG_M"], ["AM_W_M", "AM_BG_M"],
        ["J_AM_R", "AM_BG_M"], ["AM_W_R", "AM_BG_R"],
        ["AM_BG_L", "AM_BG_M"], ["AM_BG_M", "AM_BG_R"],
        ["AM_BG_L", "AM_END"], ["AM_BG_M", "AM_END"], ["AM_BG_R", "AM_END"],
    ],
    "lanes": {
        "L": ["AM_END", "AM_BG_L", "AM_W_L", "AM_LG_L", "MID_1", "HK_LG_L", "HK_W_L", "HK_BG_L", "HK_END"],
        "M": ["AM_END", "AM_BG_M", "AM_W_M", "AM_LG_M", "MID_3", "HK_LG_M", "HK_W_M", "HK_BG_M", "HK_END"],
        "R": ["AM_END", "AM_BG_R", "AM_W_R", "AM_LG_R", "MID_5", "HK_LG_R", "HK_W_R", "HK_BG_R", "HK_END"],
    },
}


class GameMap:
    def __init__(self, spec: dict | None = None):
        self.spec = spec or DEFAULT_MAP
        self.info: dict = self.spec["nodes"]
        self.nodes: list[str] = list(self.info)
        self.adj: dict[str, list[str]] = {n: [] for n in self.nodes}
        for a, b in self.spec["edges"]:
            self.adj[a].append(b)
            self.adj[b].append(a)
        for n in self.adj:
            self.adj[n].sort()
        self.dist = {n: self._bfs(n) for n in self.nodes}
        self.lanes: dict[str, list[str]] = self.spec["lanes"]
        self.lane_names = sorted(self.lanes)
        self.lane_index = {ln: {node: i for i, node in enumerate(p)} for ln, p in self.lanes.items()}
        self.end_node = {}
        self.team_structs: dict[int, list[str]] = {AM: [], HK: []}
        for n, d in self.info.items():
            if d.get("structure"):
                self.team_structs[d["team"]].append(n)
                if d["structure"] == "end":
                    self.end_node[d["team"]] = n
        self._within_cache: dict = {}

    @classmethod
    def from_json(cls, path: str) -> "GameMap":
        with open(path) as f:
            return cls(json.load(f))

    def _bfs(self, src: str) -> dict[str, int]:
        d = {src: 0}
        q = deque([src])
        while q:
            u = q.popleft()
            for v in self.adj[u]:
                if v not in d:
                    d[v] = d[u] + 1
                    q.append(v)
        return d

    def within(self, node: str, hops: int) -> dict[str, int]:
        key = (node, hops)
        if key not in self._within_cache:
            self._within_cache[key] = {n: h for n, h in self.dist[node].items() if h <= hops}
        return self._within_cache[key]

    def step_toward(self, src: str, dst: str, hops: int) -> tuple[str, int]:
        """Walk up to `hops` edges along a shortest path. Returns (node, hops used)."""
        cur, used = src, 0
        while used < hops and cur != dst:
            cur = min(self.adj[cur], key=lambda v: (self.dist[v][dst], v))
            used += 1
        return cur, used

    def structure(self, node: str):
        return self.info[node].get("structure")

    def owner(self, node: str):
        return self.info[node].get("team") if self.info[node].get("structure") else None
