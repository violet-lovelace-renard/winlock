"""Snapshot data: sources (CSV / API), the column schema, and row <-> GameState conversion.

One row = one snapshot of a whole match at one moment, taken every 30 seconds.
Consecutive rows belong to the same game; a new game starts when the time goes back down.
(If a `game` column happens to exist it is used instead, but it is not required.)

Columns (i = 1..12 for 6v6 -- any count works, players are read until the columns run out;
lane X = L / M / R, NODE = a structure node id from mapdata.py):
  time_s                          match time in seconds
  p{i}_hero, p{i}_team            hero name; team = archmother | hidden_king
  p{i}_node                       node id where the player is
  p{i}_souls, p{i}_hp, p{i}_hp_max
  p{i}_alive (optional)           1/0; default: hp > 0
  p{i}_respawn_s (optional)       seconds of respawn left if dead
  lane_X_am_count, lane_X_am_avg_hp, lane_X_am_node     Archmother troopers in lane X
  lane_X_hk_count, lane_X_hk_avg_hp, lane_X_hk_node     Hidden King troopers in lane X
  s_NODE_hp                       structure HP; for AM_END / HK_END the total of shrines + patron
  am_win                          1 if Archmother won the game, else 0          (training only)
  am_win_prob (optional)          win probability for Archmother, used as a soft label if given
"""
from __future__ import annotations

import csv
from typing import Callable, Iterable

from .mapdata import AM, HK
from .state import GameState, Lane, Player

TEAM_ALIASES = {"archmother": AM, "am": AM, "0": AM, "blue": AM, "sapphire": AM,
                "hiddenking": HK, "hidden_king": HK, "hk": HK, "1": HK, "amber": HK, "orange": HK}


# ---------------------------------------------------------------------------- sources
class SnapshotSource:
    """Anything that yields snapshot rows as dicts in the schema above."""

    def rows(self) -> Iterable[dict]:
        raise NotImplementedError


class CsvSnapshotSource(SnapshotSource):
    def __init__(self, path: str):
        self.path = path

    def rows(self):
        with open(self.path, newline="") as f:
            yield from csv.DictReader(f)


class ApiSnapshotSource(SnapshotSource):
    """Thin adapter: plug in your own fetch function, which takes the API key and
    returns rows (dicts) in the same schema. No API-specific processing lives here."""

    def __init__(self, api_key: str, fetch: Callable[[str], Iterable[dict]]):
        self.api_key, self.fetch = api_key, fetch

    def rows(self):
        yield from self.fetch(self.api_key)


# ---------------------------------------------------------------------------- helpers
def _f(row, key, default=None):
    v = row.get(key)
    if v is None or v == "":
        return default
    return float(v)


def split_games(rows: Iterable[dict]) -> list[list[dict]]:
    games, cur, last_t, last_g = [], [], None, None
    for r in rows:
        t = _f(r, "time_s", 0.0)
        g = r.get("game")
        new = cur and ((g is not None and g != last_g) or (g is None and last_t is not None and t <= last_t))
        if new:
            games.append(cur)
            cur = []
        cur.append(r)
        last_t, last_g = t, g
    if cur:
        games.append(cur)
    return games


def label_of(row) -> float | None:
    p = _f(row, "am_win_prob")
    if p is not None:
        return p
    return _f(row, "am_win")


def _full_hp(bundle, node):
    s = bundle.gmap.structure(node)
    if s == "end":
        return [bundle.cfg.structure_hp[ph] for ph in bundle.cfg.end_phases]
    return [bundle.cfg.structure_hp[s]]


def _split_end_hp(phases_full, total):
    """Total remaining HP of the end node -> HP per phase, filled from the last phase back."""
    out = [0.0] * len(phases_full)
    left = total
    for i in range(len(phases_full) - 1, -1, -1):
        out[i] = min(phases_full[i], left)
        left -= out[i]
    return out


# ---------------------------------------------------------------------------- row -> state
def state_from_row(row: dict, bundle) -> GameState:
    cfg, gmap = bundle.cfg, bundle.gmap
    t = _f(row, "time_s", 0.0) / 60.0
    players = []
    i = 1
    while f"p{i}_hero" in row:
        team = TEAM_ALIASES[str(row[f"p{i}_team"]).lower().replace(" ", "")]
        hp = _f(row, f"p{i}_hp", 1.0)
        hp_max = _f(row, f"p{i}_hp_max")
        frac = hp / hp_max if hp_max else (hp if hp <= 1.0 else 1.0)
        alive = _f(row, f"p{i}_alive")
        dead = (alive == 0) if alive is not None else frac <= 0
        busy = 0.0
        if dead:
            busy = _f(row, f"p{i}_respawn_s", cfg.respawn(t) / 2)  # unknown -> expected half
        node = row.get(f"p{i}_node") or gmap.end_node[team]
        if dead:
            node = gmap.end_node[team]
        players.append(Player(i - 1, team, row[f"p{i}_hero"], node, _f(row, f"p{i}_souls", 0.0),
                              0.0 if dead else max(min(frac, 1.0), 0.0), dead, busy, hp_max or 0.0))
        i += 1

    lanes = []
    for name in gmap.lane_names:
        idx = gmap.lane_index[name]
        center = (len(gmap.lanes[name]) - 1) // 2
        strengths, positions = [0.0, 0.0], [None, None]
        for team, tag in ((AM, "am"), (HK, "hk")):
            count = _f(row, f"lane_{name}_{tag}_count", 0.0)
            avg = _f(row, f"lane_{name}_{tag}_avg_hp", cfg.trooper_max_hp)
            frac = avg if avg <= 1.0 else avg / cfg.trooper_max_hp
            strengths[team] = count * frac / cfg.troopers_per_wave
            node = row.get(f"lane_{name}_{tag}_node")
            if count > 0 and node in idx:
                positions[team] = idx[node]
        known = [p for p in positions if p is not None]
        front = round(sum(known) / len(known)) if known else center
        lanes.append(Lane(name, front, strengths[AM] - strengths[HK]))

    struct_hp = {}
    for team in (AM, HK):
        for node in gmap.team_structs[team]:
            full = _full_hp(bundle, node)
            v = _f(row, f"s_{node}_hp")
            if v is None:
                struct_hp[node] = list(full)
            elif len(full) > 1:
                struct_hp[node] = _split_end_hp(full, v)
            else:
                struct_hp[node] = [max(min(v, full[0]), 0.0)]
    return GameState(t, players, lanes, struct_hp, tick=int(round(t * 2)))


# ---------------------------------------------------------------------------- state -> row
def row_from_state(state: GameState, bundle) -> dict:
    """Inverse of state_from_row (used by the synthetic generator and for exporting)."""
    gmap, cfg = bundle.gmap, bundle.cfg
    row = {"time_s": round(state.t * 60, 1)}
    for p in state.players:
        i = p.pid + 1
        row.update({f"p{i}_hero": p.hero, f"p{i}_team": "archmother" if p.team == AM else "hidden_king",
                    f"p{i}_node": p.node, f"p{i}_souls": round(p.souls, 1),
                    f"p{i}_hp": round(p.hp * (p.hp_max or cfg.hero_max_hp(p.souls)), 1),
                    f"p{i}_hp_max": round(p.hp_max or cfg.hero_max_hp(p.souls), 1),
                    f"p{i}_alive": 0 if p.dead else 1, f"p{i}_respawn_s": round(p.busy, 1) if p.dead else ""})
    for ln in state.lanes:
        path = gmap.lanes[ln.name]
        k = cfg.waves_per_tick(state.t)
        for team, tag in ((AM, "am"), (HK, "hk")):
            s = k + max(ln.delta if team == AM else -ln.delta, 0.0)
            row[f"lane_{ln.name}_{tag}_count"] = round(s * cfg.troopers_per_wave, 2)
            row[f"lane_{ln.name}_{tag}_avg_hp"] = cfg.trooper_max_hp
            row[f"lane_{ln.name}_{tag}_node"] = path[ln.front]
    for node, hps in state.struct_hp.items():
        row[f"s_{node}_hp"] = round(sum(hps), 1)
    return row


def initial_state(bundle, heroes_am: list[str], heroes_hk: list[str]) -> GameState:
    """Minute 0: everyone at their end node, full HP, no souls, waves meet in the middle."""
    gmap = bundle.gmap
    players = []
    for i, h in enumerate(heroes_am):
        players.append(Player(i, AM, h, gmap.end_node[AM], 0.0))
    for j, h in enumerate(heroes_hk):
        players.append(Player(len(heroes_am) + j, HK, h, gmap.end_node[HK], 0.0))
    lanes = [Lane(n, (len(gmap.lanes[n]) - 1) // 2, 0.0) for n in gmap.lane_names]
    struct_hp = {node: _full_hp(bundle, node) for team in (AM, HK) for node in gmap.team_structs[team]}
    return GameState(0.0, players, lanes, struct_hp, tick=0)
