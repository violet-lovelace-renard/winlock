"""ExpectiA*: win-probability search for a simplified Deadlock map (Archmother = MAX, Hidden King = MIN)."""
from .bundle import ModelBundle
from .config import Config
from .data import ApiSnapshotSource, CsvSnapshotSource, initial_state, state_from_row
from .mapdata import AM, HK, GameMap
from .models import CharacterTable, FightModel, Heuristic, LossModel
from .alphabeta import AlphaBetaEngine
from .search import ExpectiAStar, Prediction
from . import rust_backend


def use_rust(backend="auto") -> bool:
    """backend: "auto" (Rust if the library is built, else Python), "rust" or "python"."""
    if backend == "python":
        return False
    if backend == "rust":
        if not rust_backend.available():
            raise RuntimeError(rust_backend.why_unavailable())
        return True
    return rust_backend.available()


def make_engine(bundle, engine="alphabeta", horizon=6, budget=None, time_limit=None, backend="auto"):
    """engine: "alphabeta" (default, depth-first, Stockfish-style) or "bestfirst" (interval best-first).
    budget = max nodes for alphabeta or max expansions for bestfirst. If you give a time_limit and no
    budget, the time limit alone decides when to stop; with neither, the defaults are 200k nodes
    (alphabeta) and 1500 expansions (bestfirst).
    backend: "auto" (Rust when built), "rust" or "python". Both give the same results."""
    rust = use_rust(backend)
    unlimited = 10 ** 12
    if engine == "bestfirst":
        cls = rust_backend.RustBestFirst if rust else ExpectiAStar
        b = budget or (unlimited if time_limit else 1500)
        return cls(bundle, horizon=horizon, budget=b, time_limit=time_limit)
    cls = rust_backend.RustAlphaBeta if rust else AlphaBetaEngine
    b = budget or (unlimited if time_limit else 200_000)
    return cls(bundle, horizon=horizon, max_nodes=b, time_limit=time_limit)


def predict(row_or_state, bundle=None, engine="alphabeta", horizon=6, budget=None, time_limit=None, backend="auto"):
    """One call: snapshot row (dict) or GameState -> Prediction."""
    bundle = bundle or ModelBundle()
    state = row_or_state if hasattr(row_or_state, "players") else state_from_row(row_or_state, bundle)
    return make_engine(bundle, engine, horizon, budget, time_limit, backend).search(state)
