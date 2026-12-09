"""Command line.

  python -m expectiastar synth    --games 40 --out synth.csv [--engage-bias 400] [--uniform-draft]
  python -m expectiastar train    data.csv --chars chars.csv --out params.json [--refit-lead]
  python -m expectiastar predict  data.csv --params params.json [--row -1] [--engine alphabeta|bestfirst]
                                  [--budget N] [--horizon 6] [--time 10]
  python -m expectiastar evaluate data.csv --params params.json
Every command takes --backend auto|rust|python (auto = the Rust core when it is built).
"""
from __future__ import annotations

import argparse
import json

from .bundle import ModelBundle
from .data import CsvSnapshotSource, state_from_row
from .models import CharacterTable


def main():
    ap = argparse.ArgumentParser(prog="expectiastar")
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth", help="generate synthetic games")
    s.add_argument("--games", type=int, default=40)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default="synth.csv")
    s.add_argument("--chars-out", default="chars.csv", help="copy of the hero table the games used")
    s.add_argument("--hero-csv", default=None, help="hero win-rate CSV to draft from (default: bundled top-1%% table)")
    s.add_argument("--uniform-draft", action="store_true", help="draft heroes uniformly instead of by pick rate")
    s.add_argument("--engage-bias", type=float, default=0.0, help="extra aggression (souls) for more fights")

    t = sub.add_parser("train", help="calibrate models from snapshot rows + outcomes")
    t.add_argument("csv")
    t.add_argument("--chars", help="hero win-rate CSV (defaults to the bundled top-1%% table)")
    t.add_argument("--params", help="start from an existing params.json")
    t.add_argument("--out", default="params.json")
    t.add_argument("--refit-lead", action="store_true")
    t.add_argument("--search-points", type=int, default=40)

    p = sub.add_parser("predict", help="win probability from one snapshot row")
    p.add_argument("csv")
    p.add_argument("--params")
    p.add_argument("--chars")
    p.add_argument("--row", type=int, default=-1)
    p.add_argument("--engine", choices=["alphabeta", "bestfirst"], default="alphabeta")
    p.add_argument("--budget", type=int, default=None, help="max nodes (alphabeta) or expansions (bestfirst)")
    p.add_argument("--horizon", type=int, default=6)
    p.add_argument("--time", type=float, default=None, help="time limit in seconds (iterative deepening)")

    e = sub.add_parser("evaluate", help="score a params file on labelled games")
    e.add_argument("csv")
    e.add_argument("--params", required=True)
    e.add_argument("--search-points", type=int, default=40)

    for sp in (s, t, p, e):
        sp.add_argument("--backend", choices=["auto", "rust", "python"], default="auto",
                        help="auto = Rust core if built, else Python (same results)")

    a = ap.parse_args()
    from . import use_rust
    rust = use_rust(a.backend)

    if a.cmd == "synth":
        from .synth import generate, write_char_csv, write_csv
        if rust:
            from .rust_backend import rust_generate as generate
        rows, chars = generate(a.games, a.seed, engage_bias=a.engage_bias, hero_csv=a.hero_csv,
                               weighted_draft=not a.uniform_draft)
        write_csv(rows, a.out)
        write_char_csv(chars, a.chars_out)
        print(f"wrote {len(rows)} snapshots from {a.games} games to {a.out}; character table to {a.chars_out}"
              f" ({'Rust' if rust else 'Python'})")
        return

    bundle = ModelBundle.load(a.params) if getattr(a, "params", None) else ModelBundle()
    if getattr(a, "chars", None):
        bundle.chars = CharacterTable.from_csv(a.chars)
    rows = list(CsvSnapshotSource(a.csv).rows())

    if a.cmd == "train":
        from .train import train
        train(rows, bundle, refit_lead=a.refit_lead, search_points=a.search_points, backend=a.backend)
        bundle.save(a.out)
        print(f"saved {a.out}")
    elif a.cmd == "predict":
        state = state_from_row(rows[a.row], bundle)
        from . import make_engine
        pred = make_engine(bundle, a.engine, a.horizon, a.budget, a.time, a.backend).search(state)
        print(pred.summary())
        print("Best joint move this tick (both teams):", json.dumps(pred.best_moves))
        print("Principal variation (expected line of play):")
        for step in pred.pv:
            print("  ", json.dumps(step))
    elif a.cmd == "evaluate":
        from .train import evaluate, games_from_rows
        print(json.dumps(evaluate(bundle, games_from_rows(rows, bundle), search_points=a.search_points,
                                  backend=a.backend), indent=2))


if __name__ == "__main__":
    main()
