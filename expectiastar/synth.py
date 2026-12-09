"""Synthetic games for testing the pipeline before real data arrives.

Heroes and their base win curves come from the bundled top-1% Deadlock table
(data_files/hero_winrates_top1pct_30s.csv): each game drafts 6 different heroes, weighted by how
often each hero is played (the `matches` column), so base probabilities and hero mix match real games.
Matches are 6v6: 12 different heroes per game, the first 6 drafted go to Archmother.
Games are self-played with the same rules, using a hidden "true" fight model that differs from
the defaults, so you can check that training moves the parameters toward it.
"""
from __future__ import annotations

import csv
import math
import random
import shutil

from .bundle import ModelBundle
from .data import initial_state, row_from_state
from .mapdata import AM, HK
from .models import CharacterTable, FightModel
from .rules import Rules

TEAM_SIZE = 6                      # 6v6: 12 players per match
FALLBACK_HEROES = [f"hero_{c}" for c in "abcdefghijklmnopqr"]


def make_char_table(seed=0, path=None) -> CharacterTable:
    """The real hero table (bundled file, or `path`). Falls back to made-up heroes only if no file exists."""
    chars = CharacterTable.from_csv(path) if path else CharacterTable.default()
    if chars.table:
        return chars
    rng = random.Random(seed)
    table = {}
    for h in FALLBACK_HEROES:
        slope = rng.uniform(-0.004, 0.004)          # < 0 snowball, > 0 scaling
        table[h] = (round(0.5 - slope * 20 + rng.uniform(-0.03, 0.03), 4), round(slope, 5))
    return CharacterTable(table)


def draft(chars: CharacterTable, rng: random.Random, n=12, weighted=True) -> list:
    """n different heroes, weighted by pick count (without replacement)."""
    names = list(chars.names)
    weights = list(chars.pick_weights) if weighted else [1.0] * len(names)
    picked = []
    for _ in range(min(n, len(names))):
        i = rng.choices(range(len(names)), weights=weights)[0]
        picked.append(names.pop(i))
        weights.pop(i)
    return picked


def _pick(scored, rng, temp):
    if len(scored) == 1 or temp <= 0:
        return scored[0][1]
    top = scored[0][0]
    weights = [math.exp((s - top) / max(temp, 1e-6)) for s, _ in scored]
    return rng.choices([m for _, m in scored], weights=weights)[0]


def play_game(bundle, rng, max_minutes=50.0, temp=150.0, weighted_draft=True):
    rules = Rules(bundle)
    n = TEAM_SIZE
    heroes = draft(bundle.chars, rng, 2 * n, weighted_draft)
    s = initial_state(bundle, heroes[:n], heroes[n:])
    rows = []
    while True:
        rows.append(row_from_state(s, bundle))
        tv = rules.terminal_value(s)
        if tv is not None:
            win = 1 if (tv >= 1.0 or (0 < tv < 1 and rng.random() < tv)) else 0
            break
        if s.t >= max_minutes:
            win = 1 if s.team_souls(AM) > s.team_souls(HK) else 0
            break
        moves = {}
        moves.update(_pick(rules.joint_moves(s, AM), rng, temp))
        moves.update(_pick(rules.joint_moves(s, HK), rng, temp))
        pl = rules.plan(s, moves)
        s = rules.apply(s, pl, rules.sample_outcome(s, pl, rng))
    for r in rows:
        r["am_win"] = win
    return rows


def generate(n_games=40, seed=0, true_theta=(0.0, 0.8, 0.9, 1.4), true_kappa=(0.3, 1.2), engage_bias=0.0,
             hero_csv=None, weighted_draft=True):
    """hero_csv: another hero win-rate CSV to draft from (default: the bundled top-1% table)."""
    chars = make_char_table(seed, hero_csv)
    from .config import Config
    truth = ModelBundle(cfg=Config(engage_bias=engage_bias), chars=chars, fight=FightModel(true_theta, true_kappa))
    rng = random.Random(seed)
    rows = []
    for _ in range(n_games):
        rows += play_game(truth, rng, weighted_draft=weighted_draft)
    return rows, chars


def write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def write_char_csv(chars: CharacterTable, path):
    """Copies the hero table the games were drafted from (or writes the fallback table)."""
    if chars.source_path:
        shutil.copyfile(chars.source_path, path)
        return
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["character", "intercept", "slope"])
        for k, (a, b) in chars.table.items():
            w.writerow([k, a, b])
