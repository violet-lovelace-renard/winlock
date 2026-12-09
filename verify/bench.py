"""Speed of the Python reference vs the Rust core (exact mode) on identical work (same results asserted)."""
import os
import sys
import time

from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from verify_port import collect_states
from expectiastar import rust_backend as rb
from expectiastar.alphabeta import AlphaBetaEngine
from expectiastar.bundle import ModelBundle
from expectiastar.config import Config
from expectiastar.models import FightModel
from expectiastar.search import ExpectiAStar
from expectiastar.synth import generate, make_char_table

PY = os.environ.get("PY", "1") == "1"
bundle = ModelBundle(cfg=Config(engage_bias=400.0), chars=make_char_table(0), fight=FightModel((0.0, 0.8, 0.9, 1.4), (0.3, 1.2)))
states = collect_states(bundle, seed=5, n_games=3)
picks = [states[i] for i in (10, 25, 40, 60) if i < len(states)]


def timed(f):
    t0 = time.perf_counter()
    r = f()
    return r, time.perf_counter() - t0


rows = []
for name, kw, cls_py, cls_rs in [
    ("alpha-beta  horizon 3, 20k nodes", dict(horizon=3, max_nodes=20_000), AlphaBetaEngine, rb.RustAlphaBeta),
    ("best-first  horizon 2, 150 exp.", dict(horizon=2, budget=150), ExpectiAStar, rb.RustBestFirst),
]:
    t_py = t_rs = 0.0
    for s in picks:
        b, dt = timed(lambda: cls_rs(bundle, exact=True, **kw).search(s))
        t_rs += dt
        if PY:
            a, dt = timed(lambda: cls_py(bundle, **kw).search(s))
            t_py += dt
            assert a.p_archmother == b.p_archmother and a.expansions == b.expansions, (a.summary(), b.summary())
    rows.append((name, t_py, t_rs))

if PY:
    _, t_py = timed(lambda: generate(n_games=10, seed=3))
else:
    t_py = 0.0
_, t_rs = timed(lambda: rb.rust_generate(n_games=10, seed=3))
rows.append(("synth  10 games", t_py, t_rs))

print(f"{'workload':38s} {'Python s':>10s} {'Rust s':>10s} {'speed-up':>9s}")
for name, a, b in rows:
    print(f"{name:38s} {a:10.2f} {b:10.3f} {a / b if a else float('nan'):9.1f}x")
