"""Calibrate the trainable parts from snapshot rows + game outcomes only.

  Stage 0  rows -> games (split on time going back down) -> GameStates + labels
  Stage 1  infer fights from consecutive snapshots (co-located enemies + deaths / HP drops)
  Stage 2  fit FightModel (theta, kappa) and LossModel (Beta for loser HP loss)
  Stage 3  fit Heuristic H (gamma) and its error band delta(t) on held-out games
  Stage 4  (optional) refit the soul-lead cutoff line
  Stage 5  evaluate on held-out games: heuristic alone and full search
"""
from __future__ import annotations

import math
import random

import numpy as np

from .data import label_of, split_games, state_from_row
from .mapdata import AM, HK
from .models import fit_logistic, sigmoid

HP_DROP = 0.08     # minimum HP-fraction drop on both sides to count as a fight without deaths
HP_EPS = 0.01      # HP changes smaller than this (1% of max HP) are noise: rounding, regen, items


def games_from_rows(rows, bundle):
    """-> list of (states, label). Games without a label are skipped."""
    out = []
    for g in split_games(rows):
        lab = None
        for r in reversed(g):
            lab = label_of(r)
            if lab is not None:
                break
        if lab is None:
            continue
        out.append(([state_from_row(r, bundle) for r in g], float(lab)))
    return out


# ---------------------------------------------------------------------------- Stage 1
def extract_fights(states, bundle, reach_hops=None):
    """Infer fights between consecutive snapshots s0 -> s1.

    * Where: a tick's fights happen where players END the tick, so fights are found at s1
      positions (survivors of both teams on one node). Players who died during the tick show at
      their own base in s1, so each is assigned to the nearest node (from where they stood at s0,
      within `reach_hops`) where enemies ended the tick having lost HP: in a fight even the winners
      take damage, so a node where nobody lost HP did not host it. Players who respawned during the
      tick take part with full HP.
    * Whether: deaths, or HP lost on both sides (> HP_DROP), and some survivor lost HP.
    * Who won: the side that lost the smaller share of its HP per player (a death counts as all of
      the HP the player had). On synthetic games this labels ~98% of fights correctly
      ("fewer deaths wins" gets ~91%).
    Features use the values before the fight (s0, or full HP for respawned players).

    Returns (neutral, tower, loser_records, declined_count):
      neutral / tower  (features with side A = Archmother / attacker, 1.0 if A won)
      loser_records    (t, hp before, hp after or None if died), neutral fights only (no tower fire)
    """
    from copy import copy
    neutral, tower, losers, declined = [], [], [], 0
    gmap, chars, fm, cfg = bundle.gmap, bundle.chars, bundle.fight, bundle.cfg
    if reach_hops is None:
        reach_hops = cfg.max_hops
    for s0, s1 in zip(states, states[1:]):
        by1 = {p.pid: p for p in s1.players}
        pre = {}                                   # pid -> player record before the fight
        for p in s0.players:
            if p.pid not in by1:
                continue
            if p.dead:
                if not by1[p.pid].dead:            # respawned during the tick: fights at full HP
                    r = copy(p)
                    r.dead, r.hp, r.node = False, 1.0, gmap.end_node[p.team]
                    pre[p.pid] = r
            else:
                pre[p.pid] = p

        def died(p):
            return by1[p.pid].dead

        def hp_lost(p):
            q = by1[p.pid]
            return (not q.dead) and q.hp < p.hp - HP_EPS

        def loss(p):
            q = by1[p.pid]
            if q.dead:
                return p.hp
            return max(p.hp - q.hp, 0.0)          # HP going up (reset/heal) is not fight damage

        at = {}                                    # node -> {team: [pre-fight records]}
        for pid, p in pre.items():
            q = by1[pid]
            if not q.dead:
                at.setdefault(q.node, {AM: [], HK: []})[q.team].append(p)
        for pid, p in pre.items():
            if not by1[pid].dead:
                continue
            options = [n for n, sides in at.items()
                       if any(hp_lost(e) for e in sides[1 - p.team]) and gmap.dist[p.node].get(n, 99) <= reach_hops]
            if options:
                n = min(options, key=lambda n: (gmap.dist[p.node][n], n))
                at[n][p.team].append(p)
        for node, sides in at.items():
            a, b = sides[AM], sides[HK]
            if not a or not b:
                continue
            da, db = sum(map(died, a)), sum(map(died, b))
            survivors_hit = any(hp_lost(p) for p in a + b if not died(p))
            if (da + db == 0 and not (max(map(loss, a)) > HP_DROP and max(map(loss, b)) > HP_DROP)) or not survivors_hit:
                declined += 1
                continue
            fa = sum(map(loss, a)) / len(a)
            fb = sum(map(loss, b)) / len(b)
            if abs(fa - fb) < 1e-9:
                continue
            am_won = fa < fb
            owner = gmap.owner(node) if any(h > 0 for h in s0.struct_hp.get(node, ())) else None
            mean = s0.mean_souls()
            if owner is None:
                neutral.append((fm.features(a, b, s0.t, mean, chars), float(am_won)))
                for p in (b if am_won else a):
                    q = by1[p.pid]
                    if q.dead:
                        losers.append((s0.t, p.hp, None))
                    elif q.hp < p.hp - HP_EPS and q.node == node:
                        losers.append((s0.t, p.hp, q.hp))
            else:
                att, dfn = (b, a) if owner == AM else (a, b)
                att_won = am_won if owner == HK else not am_won
                tower.append((fm.features(att, dfn, s0.t, mean, chars), float(att_won)))
    return neutral, tower, losers, declined


# ---------------------------------------------------------------------------- Stage 4
def fit_lead_cutoffs(games, bundle, targets=((10, 0.90), (20, 0.95), (30, 0.99))):
    """Fit P(AM wins | lead, t), solve the lead giving each target probability, fit a line."""
    X, y = [], []
    for states, lab in games:
        for s in states:
            lead = (s.team_souls(AM) - s.team_souls(HK)) / 1000.0
            X.append([1.0, lead, lead * s.t / 10.0])
            y.append(lab)
    if len(y) < 50:
        return None
    b = fit_logistic(np.array(X), np.array(y))
    pts = []
    for t, p in targets:
        slope = b[1] + b[2] * t / 10.0
        if slope <= 1e-6:
            return None
        lead = (math.log(p / (1 - p)) - b[0]) / slope * 1000.0
        pts.append((t, lead))
    ts, ls = zip(*pts)
    m, c = np.polyfit(ts, ls, 1)
    base = m * 10 + c
    # sanity limits: keep the refit only if it is a plausible soul-lead line
    if not (1000 <= base <= 30000 and 0 < m <= 3000):
        return None
    return {"lead_base": float(base), "lead_slope": float(m), "points": pts}


# ---------------------------------------------------------------------------- Stage 5
def _metrics(ps, ys):
    ps, ys = np.clip(np.array(ps), 1e-4, 1 - 1e-4), np.array(ys)
    hard = (ys >= 0.5).astype(float)
    return {"n": int(len(ps)), "accuracy": float(np.mean((ps >= 0.5) == (hard == 1))),
            "brier": float(np.mean((ps - hard) ** 2)),
            "log_loss": float(-np.mean(hard * np.log(ps) + (1 - hard) * np.log(1 - ps)))}


def evaluate(bundle, games, search_points=40, horizon=4, budget=20_000, seed=0, backend="auto"):
    hp, hy, sp, sy, cover = [], [], [], [], []
    for states, lab in games:
        for s in states:
            hp.append(bundle.heur.value(s, bundle.gmap, bundle.chars, bundle.cfg)[0])
            hy.append(lab)
    pool = [(s, lab) for states, lab in games for s in states]
    random.Random(seed).shuffle(pool)
    picked = pool[:search_points]
    from . import make_engine, use_rust
    if picked and use_rust(backend):
        from .rust_backend import search_many      # all CPU cores; same results as one by one
        preds = search_many(bundle, [s for s, _ in picked], horizon=horizon, max_nodes=budget)
    else:
        preds = [make_engine(bundle, "alphabeta", horizon, budget, backend=backend).search(s) for s, _ in picked]
    for (s, lab), pred in zip(picked, preds):
        sp.append(pred.p_archmother)
        sy.append(lab)
        cover.append(pred.decided)
    rep = {"heuristic": _metrics(hp, hy)}
    if sp:
        rep["search"] = _metrics(sp, sy)
        rep["search"]["decided_share"] = float(np.mean(cover))
    return rep


# ---------------------------------------------------------------------------- pipeline
def train(rows, bundle, holdout_frac=0.2, refit_lead=False, seed=0, search_points=40, log=print, backend="auto"):
    games = games_from_rows(rows, bundle)
    if len(games) < 2:
        raise ValueError("need at least 2 labelled games")
    rng = random.Random(seed)
    idx = list(range(len(games)))
    rng.shuffle(idx)
    n_hold = max(1, int(len(games) * holdout_frac))
    hold = [games[i] for i in idx[:n_hold]]
    tr = [games[i] for i in idx[n_hold:]]
    log(f"games: {len(games)} ({len(tr)} train, {len(hold)} held out)")

    # Stage 1-2: fights
    neutral, tower, losers, declined = [], [], [], 0
    for states, _ in tr:
        n_, t_, l_, d_ = extract_fights(states, bundle)
        neutral += n_
        tower += t_
        losers += l_
        declined += d_
    log(f"fights found: {len(neutral)} neutral, {len(tower)} under a structure, "
        f"{len(losers)} loser records, {declined} co-locations without a fight")
    bundle.fight.fit(neutral, tower)
    bundle.loss.fit(losers)
    log(f"fight theta = {np.round(bundle.fight.theta, 3).tolist()}  kappa = {np.round(bundle.fight.kappa, 3).tolist()}")
    log(f"loss model m0={bundle.loss.m0:.3f} m1={bundle.loss.m1:.4f} phi={bundle.loss.phi:.2f} "
        f"(full-HP death prob at 0/20/40 min: "
        f"{bundle.loss.p_die(1, 0):.2f}/{bundle.loss.p_die(1, 20):.2f}/{bundle.loss.p_die(1, 40):.2f})")

    # Stage 3: heuristic
    def table(gs):
        X, y, w, t = [], [], [], []
        for states, lab in gs:
            for s in states:
                X.append(bundle.heur.features(s, bundle.gmap, bundle.chars, bundle.cfg))
                y.append(lab)
                w.append(1.0 / len(states))      # each game counts equally
                t.append(s.t)
        return np.array(X), np.array(y), np.array(w) * len(y) / max(sum(w), 1e-9), np.array(t)

    X, y, w, t = table(tr)
    Xc, yc, _, tc = table(hold)
    bundle.heur.fit(X, y, w, t, Xc, yc, tc, seed=seed)
    log(f"heuristic gamma = {np.round(bundle.heur.gamma, 3).tolist()}")
    log(f"error band delta by time bin {bundle.heur.delta_edges[:-1]} = {np.round(bundle.heur.delta_vals, 3).tolist()}")

    # Stage 4
    if refit_lead:
        lead = fit_lead_cutoffs(tr, bundle)
        if lead:
            bundle.cfg.lead_base, bundle.cfg.lead_slope = lead["lead_base"], lead["lead_slope"]
            log(f"lead cutoff refit: {lead['lead_base']:.0f} + {lead['lead_slope']:.0f} (t - 10)")
        else:
            log("lead cutoff refit skipped (not enough signal)")

    if bundle.chars.missing:
        log(f"warning: characters missing from the lookup table (neutral curve used): {sorted(bundle.chars.missing)}")

    # Stage 5
    report = evaluate(bundle, hold, search_points=search_points, seed=seed, backend=backend)
    log(f"held-out heuristic: {report['heuristic']}")
    if "search" in report:
        log(f"held-out search:    {report['search']}")
    return report
