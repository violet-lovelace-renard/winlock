"""Python bridge to the Rust core (expectiastar_core), through ctypes.

The Rust library is found in this order:
  1. the path in the EXPECTIASTAR_CORE environment variable
  2. expectiastar/_native/  (copy the built library here)
  3. ../expectiastar_core/target/release/  (straight after `cargo build --release`)

Library file name by platform: expectiastar_core.dll (Windows), libexpectiastar_core.so (Linux),
libexpectiastar_core.dylib (macOS).

    from expectiastar.rust_backend import available, RustAlphaBeta, rust_generate
    pred = RustAlphaBeta(bundle, horizon=6, time_limit=10).search(state)

Formula overrides made by subclassing Config in Python, or a custom heuristic feature function,
are NOT seen by the Rust core (it reads the numbers, not Python code). Use backend="python" for those.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path

from .mapdata import AM

_LIB = None
_LIB_ERR = None
_HANDLES: dict = {}     # bundle JSON -> handle (small cache)


def _lib_names():
    if sys.platform.startswith("win"):
        return ["expectiastar_core.dll"]
    if sys.platform == "darwin":
        return ["libexpectiastar_core.dylib"]
    return ["libexpectiastar_core.so"]


def _candidates():
    env = os.environ.get("EXPECTIASTAR_CORE")
    if env:
        yield Path(env)
    here = Path(__file__).resolve().parent
    for d in (here / "_native", here.parent / "expectiastar_core" / "target" / "release"):
        for n in _lib_names():
            yield d / n


def load():
    """Load the Rust library once. Returns the ctypes handle or None."""
    global _LIB, _LIB_ERR
    if _LIB is not None or _LIB_ERR is not None:
        return _LIB
    for path in _candidates():
        if path.is_file():
            try:
                lib = ctypes.CDLL(str(path))
            except OSError as e:
                _LIB_ERR = f"{path}: {e}"
                continue
            lib.eac_bundle_new.argtypes = [ctypes.c_char_p]
            lib.eac_bundle_new.restype = ctypes.c_void_p
            lib.eac_bundle_free.argtypes = [ctypes.c_void_p]
            lib.eac_call.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            lib.eac_call.restype = ctypes.c_void_p
            lib.eac_string_free.argtypes = [ctypes.c_void_p]
            lib.eac_last_error.restype = ctypes.c_char_p
            lib.eac_version.restype = ctypes.c_char_p
            _LIB, _LIB_ERR = lib, None
            return lib
    if _LIB_ERR is None:
        _LIB_ERR = "Rust library not found (build expectiastar_core with `cargo build --release`)"
    return None


def available() -> bool:
    return load() is not None


def why_unavailable() -> str | None:
    load()
    return _LIB_ERR if _LIB is None else None


# ---------------------------------------------------------------------- serialisation
def bundle_to_json(bundle) -> str:
    ch = bundle.chars.to_dict()
    ch["names"] = list(getattr(bundle.chars, "names", list(ch["table"].keys())))
    ch["pick_weights"] = list(getattr(bundle.chars, "pick_weights", [1.0] * len(ch["names"])))
    d = {"config": bundle.cfg.to_dict(), "map": bundle.gmap.spec, "chars": ch,
         "fight": bundle.fight.to_dict(), "loss": bundle.loss.to_dict(), "heur": bundle.heur.to_dict()}
    return json.dumps(d)


def state_to_dict(state, bundle) -> dict:
    chars = bundle.chars
    return {
        "t": state.t, "tick": state.tick, "fight": bool(state.meta.get("fight", False)),
        "players": [{"pid": p.pid, "team": p.team, "hero": p.hero, "hero_key": chars._key(p.hero),
                     "node": p.node, "souls": p.souls, "hp": p.hp, "dead": p.dead, "busy": p.busy,
                     "hp_max": p.hp_max} for p in state.players],
        "lanes": [{"name": ln.name, "front": ln.front, "delta": ln.delta} for ln in state.lanes],
        "struct_hp": [[k, list(v)] for k, v in state.struct_hp.items()],
    }


def state_from_dict(d: dict):
    from .state import GameState, Lane, Player
    players = [Player(p["pid"], p["team"], p["hero"], p["node"], p["souls"], p["hp"], p["dead"], p["busy"], p["hp_max"])
               for p in d["players"]]
    lanes = [Lane(ln["name"], ln["front"], ln["delta"]) for ln in d["lanes"]]
    s = GameState(d["t"], players, lanes, {k: list(v) for k, v in d["struct_hp"]}, d["tick"])
    if d.get("fight"):
        s.meta["fight"] = True
    return s


def _handle(bundle):
    lib = load()
    if lib is None:
        raise RuntimeError(why_unavailable())
    bj = bundle_to_json(bundle)
    h = _HANDLES.get(bj)
    if h is None:
        h = lib.eac_bundle_new(bj.encode())
        if not h:
            raise RuntimeError("Rust core rejected the bundle: " + lib.eac_last_error().decode())
        if len(_HANDLES) >= 8:
            old_key = next(iter(_HANDLES))
            lib.eac_bundle_free(_HANDLES.pop(old_key))
        _HANDLES[bj] = h
    return h


def call(bundle, op: str, **kw):
    """Run one Rust op. Raises RuntimeError with Rust's message on failure."""
    lib = load()
    h = _handle(bundle)
    req = dict(kw, op=op)
    ptr = lib.eac_call(h, json.dumps(req).encode())
    try:
        out = json.loads(ctypes.string_at(ptr).decode())
    finally:
        lib.eac_string_free(ptr)
    if "error" in out:
        raise RuntimeError("Rust core: " + out["error"])
    return out["ok"]


# ---------------------------------------------------------------------- engines
def _prediction(d):
    from .search import Prediction
    pv = []
    for e in d["pv"]:
        e = dict(e)
        e["moves"] = {int(k): v for k, v in e["moves"].items()}
        pv.append(e)
    return Prediction(d["p_archmother"], d["low"], d["high"], d["confidence"], d["decided"], d["favoured"],
                      d["expansions"], d["depth"], d["seconds"], {int(k): v for k, v in d["best_moves"].items()}, pv)


class RustAlphaBeta:
    """Same parameters and result as alphabeta.AlphaBetaEngine, running in Rust.

    exact=False (default): fastest. Positions are identified by a 128-bit hash and the
        transposition table is a fixed-size table (tt_mb) that overwrites shallow entries, so
        results are very close to the Python engine but not always bit-identical.
    exact=True: identical to the Python engine (full keys, table cleared when full).
    cache_mb: memory for the tick-result cache (exact in both modes). Off by default (0): the
        transposition table already answers most repeat visits, so the cache rarely pays off;
        try it (e.g. 256) for deep searches with many fights."""

    def __init__(self, bundle, horizon=6, time_limit=None, max_nodes=200_000, tol=0.01, interval=True,
                 interval_tol=0.03, quiescence=2, lmr=True, lmr_full_moves=1, star_bounds="heuristic",
                 history_weight=50.0, tt_max=2_000_000, exact=False, tt_mb=64, cache_mb=0):
        self.b = bundle
        self.params = dict(horizon=horizon, time_limit=time_limit, max_nodes=max_nodes, tol=tol, interval=interval,
                           interval_tol=interval_tol, quiescence=quiescence, lmr=lmr, lmr_full_moves=lmr_full_moves,
                           star_bounds=star_bounds, history_weight=history_weight, tt_max=tt_max,
                           exact=exact, tt_mb=tt_mb, cache_mb=cache_mb)

    def search(self, state):
        return _prediction(call(self.b, "alphabeta", state=state_to_dict(state, self.b), params=self.params))


class RustBestFirst:
    """Same parameters and result as search.ExpectiAStar, running in Rust."""

    def __init__(self, bundle, horizon=6, budget=1500, eps=0.02, stop_when_decided=False, time_limit=None,
                 quiescence=2, deepen_step=2, exact=False):
        self.b = bundle
        self.params = dict(horizon=horizon, budget=budget, eps=eps, stop_when_decided=stop_when_decided,
                           time_limit=time_limit, quiescence=quiescence, deepen_step=deepen_step, exact=exact)

    def search(self, state):
        return _prediction(call(self.b, "bestfirst", state=state_to_dict(state, self.b), params=self.params))


def search_many(bundle, states, engine="alphabeta", workers=None, **params):
    """Search many positions at once on all CPU cores (the Rust core runs outside Python's GIL).
    Each search is independent, so results are identical to running them one by one.
    params: the RustAlphaBeta / RustBestFirst keyword arguments (horizon, max_nodes, time_limit, ...)."""
    from concurrent.futures import ThreadPoolExecutor
    cls = RustBestFirst if engine == "bestfirst" else RustAlphaBeta
    eng = cls(bundle, **params)
    _handle(bundle)                          # build the shared Rust bundle once, before threading
    workers = workers or os.cpu_count() or 1
    if workers <= 1 or len(states) <= 1:
        return [eng.search(s) for s in states]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(eng.search, states))


# ---------------------------------------------------------------------- synthetic games
def rust_generate(n_games=40, seed=0, true_theta=(0.0, 0.8, 0.9, 1.4), true_kappa=(0.3, 1.2), engage_bias=0.0,
                  hero_csv=None, weighted_draft=True, team_size=None, max_minutes=50.0, temp=150.0):
    """Same arguments and rows as synth.generate (identical rows for the same seed), in Rust."""
    from .bundle import ModelBundle
    from .config import Config
    from .models import FightModel
    from .synth import TEAM_SIZE, make_char_table
    chars = make_char_table(seed, hero_csv)
    truth = ModelBundle(cfg=Config(engage_bias=engage_bias), chars=chars, fight=FightModel(true_theta, true_kappa))
    rows = call(truth, "synth", n_games=n_games, seed=seed, team_size=team_size or TEAM_SIZE,
                max_minutes=max_minutes, temp=temp, weighted_draft=weighted_draft)
    return rows, chars


# ---------------------------------------------------------------------- helpers for checking the port
def rust_heuristic(bundle, state):
    return call(bundle, "heuristic", state=state_to_dict(state, bundle))


def rust_player_actions(bundle, state, pid):
    return [(s, tuple(a)) for s, a in call(bundle, "player_actions", state=state_to_dict(state, bundle), pid=pid)]


def rust_joint_moves(bundle, state, team):
    return [(s, {int(k): tuple(v) for k, v in mv.items()})
            for s, mv in call(bundle, "joint_moves", state=state_to_dict(state, bundle), team=team)]


def rust_step(bundle, state, moves):
    """moves: {pid: Action}. Returns (fights, [(prob, next GameState)])."""
    r = call(bundle, "step", state=state_to_dict(state, bundle),
             moves={str(pid): [a.kind, a.dest, a.hops] for pid, a in moves.items()})
    return r["fights"], [(b["prob"], state_from_dict(b["state"])) for b in r["branches"]]


def rust_terminal(bundle, state):
    return call(bundle, "terminal", state=state_to_dict(state, bundle))
