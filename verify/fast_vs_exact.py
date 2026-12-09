"""How close is fast mode (128-bit hash + fixed-size table) to the exact engine (= Python)?"""
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from verify_port import collect_states
from expectiastar import rust_backend as rb
from expectiastar.bundle import ModelBundle
from expectiastar.config import Config
from expectiastar.models import FightModel
from expectiastar.synth import make_char_table

bundle = ModelBundle(cfg=Config(engage_bias=400.0), chars=make_char_table(0), fight=FightModel((0.0, 0.8, 0.9, 1.4), (0.3, 1.2)))
states = collect_states(bundle, seed=21, n_games=8)[3::5][:40]
for kw in (dict(horizon=3, max_nodes=20_000), dict(horizon=5, max_nodes=100_000)):
    t0 = time.perf_counter(); ex = [rb.RustAlphaBeta(bundle, exact=True, **kw).search(s) for s in states]; t1 = time.perf_counter()
    fa = [rb.RustAlphaBeta(bundle, exact=False, **kw).search(s) for s in states]; t2 = time.perf_counter()
    dp = [abs(a.p_archmother - b.p_archmother) for a, b in zip(ex, fa)]
    dlo = [abs(a.low - b.low) for a, b in zip(ex, fa)]
    dhi = [abs(a.high - b.high) for a, b in zip(ex, fa)]
    same_side = sum((a.p_archmother >= 0.5) == (b.p_archmother >= 0.5) for a, b in zip(ex, fa))
    same_dec = sum(a.decided == b.decided for a, b in zip(ex, fa))
    same_mv = sum(a.best_moves == b.best_moves for a, b in zip(ex, fa))
    identical = sum(a.p_archmother == b.p_archmother and a.low == b.low and a.high == b.high for a, b in zip(ex, fa))
    print(f"{kw}: {len(states)} positions")
    print(f"  exact {t1 - t0:.2f}s   fast {t2 - t1:.2f}s   ({(t1 - t0) / (t2 - t1):.2f}x)")
    print(f"  identical results {identical}/{len(states)}; same favourite {same_side}/{len(states)}; same 'decided' {same_dec}/{len(states)}; same best move {same_mv}/{len(states)}")
    print(f"  |dP| mean {statistics.mean(dp):.4f} max {max(dp):.4f};  |dlow| max {max(dlo):.4f};  |dhigh| max {max(dhi):.4f}")
