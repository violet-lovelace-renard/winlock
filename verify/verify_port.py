"""Check the Rust core against the Python reference implementation.

Run from the folder that holds expectiastar/ and expectiastar_core/:
    python verify/verify_port.py          (TOL=0 for a bit-exact check; SEED / GAMES to vary)
"""
import math
import random
import sys
import time

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from expectiastar import rust_backend as rb
from expectiastar.alphabeta import AlphaBetaEngine
from expectiastar.bundle import ModelBundle
from expectiastar.config import Config
from expectiastar.data import initial_state
from expectiastar.mapdata import AM, HK
from expectiastar.models import FightModel
from expectiastar.rules import Action, Rules
from expectiastar.search import ExpectiAStar
from expectiastar.synth import _pick, draft, make_char_table

import os
TOL = float(os.environ.get("TOL", "1e-9"))
fails = []


def close(a, b, tol=TOL):
    if a is None or b is None:
        return a is b
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def check(name, ok, detail=""):
    if not ok:
        fails.append(f"{name}: {detail}")
        if len(fails) <= 20:
            print("MISMATCH", name, detail)


def same_state(a, b, tol=TOL):
    if not close(a.t, b.t, tol) or a.tick != b.tick or bool(a.meta.get("fight")) != bool(b.meta.get("fight")):
        return False, "t/tick/fight"
    for p, q in zip(a.players, b.players):
        if p.node != q.node or p.dead != q.dead or not all(close(x, y, tol) for x, y in
                                                           ((p.souls, q.souls), (p.hp, q.hp), (p.busy, q.busy))):
            return False, f"player {p.pid}: py=({p.node},{p.souls},{p.hp},{p.dead},{p.busy}) rs=({q.node},{q.souls},{q.hp},{q.dead},{q.busy})"
    for x, y in zip(a.lanes, b.lanes):
        if x.front != y.front or not close(x.delta, y.delta, tol):
            return False, f"lane {x.name}"
    for k in a.struct_hp:
        if not all(close(u, v, tol) for u, v in zip(a.struct_hp[k], b.struct_hp[k])):
            return False, f"struct {k}"
    return True, ""


# ---------------------------------------------------------------- reference games (Python)
def collect_states(bundle, seed, n_games, max_ticks=120):
    rules = Rules(bundle)
    rng = random.Random(seed)
    states = []
    for _ in range(n_games):
        heroes = draft(bundle.chars, rng, 12, True)
        s = initial_state(bundle, heroes[:6], heroes[6:])
        for _ in range(max_ticks):
            states.append(s)
            if rules.terminal_value(s) is not None:
                break
            moves = {}
            moves.update(_pick(rules.joint_moves(s, AM), rng, 150.0))
            moves.update(_pick(rules.joint_moves(s, HK), rng, 150.0))
            pl = rules.plan(s, moves)
            s = rules.apply(s, pl, rules.sample_outcome(s, pl, rng))
    return states


def main():
    print("Rust library:", rb.load(), rb.why_unavailable())
    chars = make_char_table(0)
    bundle = ModelBundle(cfg=Config(engage_bias=400.0), chars=chars, fight=FightModel((0.0, 0.8, 0.9, 1.4), (0.3, 1.2)))
    bundle.cfg.max_chance_outcomes = 10 ** 9      # Monte Carlo seeding differs by design; compare exact enumeration
    rules = Rules(bundle)

    t0 = time.time()
    states = collect_states(bundle, seed=int(os.environ.get("SEED", "1")), n_games=int(os.environ.get("GAMES", "2")))
    print(f"{len(states)} reference states from Python games ({time.time() - t0:.1f}s)")

    # 1. heuristic, terminal, actions, joint moves, ticks
    n_fight_ticks = 0
    for si, s in enumerate(states):
        p, lo, hi = bundle.heur.value(s, bundle.gmap, bundle.chars, bundle.cfg)
        r = rb.rust_heuristic(bundle, s)
        check(f"heuristic[{si}]", all(close(x, y) for x, y in zip((p, lo, hi), r["value"])), f"{(p, lo, hi)} vs {r['value']}")
        check(f"terminal[{si}]", close(rules.terminal_value(s), rb.rust_terminal(bundle, s)))
        for pl_ in s.players:
            py_a = rules.player_actions(s, pl_)
            rs_a = rb.rust_player_actions(bundle, s, pl_.pid)
            ok = len(py_a) == len(rs_a) and all(close(x[0], y[0]) and tuple(x[1]) == y[1] for x, y in zip(py_a, rs_a))
            check(f"player_actions[{si},{pl_.pid}]", ok, f"{py_a} vs {rs_a}")
        if si % 3 == 0:
            for team in (AM, HK):
                py_j = rules.joint_moves(s, team)
                rs_j = rb.rust_joint_moves(bundle, s, team)
                ok = len(py_j) == len(rs_j) and all(
                    close(x[0], y[0]) and {k: tuple(v) for k, v in x[1].items()} == y[1] for x, y in zip(py_j, rs_j))
                check(f"joint_moves[{si},{team}]", ok, f"{py_j[:2]} vs {rs_j[:2]}")
        # ticks: best joint moves, and every player engaging/sieging where possible
        jm = {}
        jm.update(rules.joint_moves(s, AM)[0][1])
        jm.update(rules.joint_moves(s, HK)[0][1])
        aggressive = dict(jm)
        for q in s.players:
            for sc, a in rules.player_actions(s, q):
                if a.kind in ("engage", "siege"):
                    aggressive[q.pid] = a
                    break
        for moves in (jm, aggressive):
            pl = rules.plan(s, moves)
            outs = rules.outcomes(s, pl)
            py_next = [(pr, rules.apply(s, pl, o)) for pr, o in outs]
            fights, rs_next = rb.rust_step(bundle, s, moves)
            if pl.fights:
                n_fight_ticks += 1
            check(f"fights[{si}]", len(fights) == len(pl.fights) and all(
                f.node == g["node"] and close(f.p_a, g["p_a"]) for f, g in zip(pl.fights, fights)),
                f"{[(f.node, f.p_a) for f in pl.fights]} vs {fights}")
            check(f"branches[{si}]", len(py_next) == len(rs_next), f"{len(py_next)} vs {len(rs_next)}")
            for (pa, sa), (pb, sb) in zip(py_next, rs_next):
                ok, why = same_state(sa, sb)
                check(f"step[{si}]", close(pa, pb) and ok, f"prob {pa} vs {pb}; {why}")
    print(f"checked {len(states)} states, {n_fight_ticks} ticks with fights")

    # 2. searches
    for si in list(range(3, len(states), max(1, len(states) // 6)))[:6]:
        s = states[si]
        for kw in (dict(horizon=2, max_nodes=4000), dict(horizon=3, max_nodes=8000, star_bounds="global", lmr=False)):
            a = AlphaBetaEngine(bundle, **kw).search(s)
            b = rb.RustAlphaBeta(bundle, exact=True, **kw).search(s)
            ok = all(close(x, y) for x, y in ((a.p_archmother, b.p_archmother), (a.low, b.low), (a.high, b.high))) \
                and a.expansions == b.expansions and a.depth == b.depth and a.best_moves == b.best_moves
            check(f"alphabeta[{si},{kw}]", ok,
                  f"py=({a.p_archmother:.6f},{a.low:.6f},{a.high:.6f},n={a.expansions},d={a.depth}) "
                  f"rs=({b.p_archmother:.6f},{b.low:.6f},{b.high:.6f},n={b.expansions},d={b.depth})")
        a = ExpectiAStar(bundle, horizon=2, budget=60).search(s)
        b = rb.RustBestFirst(bundle, horizon=2, budget=60, exact=True).search(s)
        ok = all(close(x, y) for x, y in ((a.p_archmother, b.p_archmother), (a.low, b.low), (a.high, b.high))) \
            and a.expansions == b.expansions and a.best_moves == b.best_moves
        check(f"bestfirst[{si}]", ok, f"py=({a.p_archmother},{a.low},{a.high},{a.expansions}) rs=({b.p_archmother},{b.low},{b.high},{b.expansions})")
    print("searches compared")

    # 3. synthetic rows, same seed
    from expectiastar.synth import generate
    t0 = time.time()
    py_rows, _ = generate(n_games=int(os.environ.get("GAMES", "2")) * 3, seed=7, engage_bias=400.0)
    t_py = time.time() - t0
    t0 = time.time()
    rs_rows, _ = rb.rust_generate(n_games=int(os.environ.get("GAMES", "2")) * 3, seed=7, engage_bias=400.0)
    t_rs = time.time() - t0
    same = len(py_rows) == len(rs_rows)
    first_diff = None
    for i, (x, y) in enumerate(zip(py_rows, rs_rows)):
        if list(x.keys()) != list(y.keys()) or any(
                (x[k] != y[k]) if not isinstance(x[k], float) else not close(x[k], y[k], 1e-12) for k in x):
            same = False
            first_diff = (i, [(k, x[k], y.get(k)) for k in x if x[k] != y.get(k)][:5])
            break
    check("synth rows", same, f"{len(py_rows)} vs {len(rs_rows)} rows; first diff {first_diff}")
    exact = py_rows == rs_rows
    print(f"synth: {len(py_rows)} rows, identical={exact}; Python {t_py:.1f}s, Rust {t_rs:.2f}s")

    print("\nRESULT:", "ALL MATCH" if not fails else f"{len(fails)} mismatches")


if __name__ == "__main__":
    main()


def check_parallel():
    """search_many on several threads must equal one-by-one searches."""
    chars = make_char_table(0)
    bundle = ModelBundle(cfg=Config(engage_bias=400.0), chars=chars, fight=FightModel((0.0, 0.8, 0.9, 1.4), (0.3, 1.2)))
    states = collect_states(bundle, seed=3, n_games=2)[5::7][:8]
    one = [rb.RustAlphaBeta(bundle, horizon=3, max_nodes=6000).search(s) for s in states]
    many = rb.search_many(bundle, states, workers=4, horizon=3, max_nodes=6000)
    same = all(a.p_archmother == b.p_archmother and a.low == b.low and a.high == b.high and a.expansions == b.expansions
               and a.best_moves == b.best_moves for a, b in zip(one, many))
    print(f"parallel search_many over {len(states)} positions identical to sequential: {same}")
    return same


if __name__ == "__main__" and os.environ.get("PARALLEL", "1") == "1":
    if not check_parallel():
        print("RESULT: parallel mismatch")
