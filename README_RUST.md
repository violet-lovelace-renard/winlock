# ExpectiAStar with the Rust core

```
expectiastar/          Python package (data, training, command line) + rust_backend.py bridge
expectiastar_core/     Rust core: game rules, alpha-beta and best-first search, synthetic games
verify/                verify_port.py (Rust vs Python check), bench.py (speed comparison)
```

Matches are 6v6 (12 players). The Rust core gives the same results as the Python code.
With the same seed and settings, searches return identical numbers and synthetic games
produce identical CSV rows.

## Fast and exact modes

The Rust engines have two modes:

* **`exact=False` (default):** the fastest.
  * Each position is identified by a 128-bit hash, computed once per position.
  * The transposition table is fixed-size (`tt_mb`, default 64 MB, sized to the node budget) and
    overwrites shallow entries, as Stockfish's does.
  * Results are very close to the Python engine. On the 40-position test they were identical.
    A different result is possible when a useful table entry gets overwritten.
* **`exact=True`:** identical to the Python engine, bit for bit. Positions are identified by their
  full key, and the table is a hash map cleared when full. Use it to check results against Python.

```python
RustAlphaBeta(bundle, horizon=6, time_limit=10)               # fast (default)
RustAlphaBeta(bundle, horizon=6, time_limit=10, exact=True)   # bit-identical to Python
```

Both modes also have:

* **Stored per-position values:** soul totals, and bitmasks for living and damageable structures.
* **Memoized hero win curves.**
* **An optional tick-result cache** (`cache_mb`). It is exact but off by default, because the
  transposition table already answers most repeat visits.

**Time limits:** with `--time` (or `time_limit=`) and no `--budget`, the time limit alone decides
when to stop. At 6v6, one full tick of alpha-beta look-ahead can take a million or more positions.
That takes about 2–4 s, so give searches a few seconds.

## Speed

Measured on the same positions with identical results:

| Workload | Python | Rust | Speed-up |
|---|---|---|---|
| Alpha-beta search (horizon 3, 20k nodes, 4 positions) | 9.6 s | 0.15 s (exact mode; fast mode about 1.45× faster again) | 64× |
| Best-first search (horizon 2, 150 expansions, 4 positions) | 2.9 s | 0.06 s | 46× |
| Synthetic games (10 games) | 1.7 s | 0.08 s | 20× |

Searching many positions at once uses every CPU core (`search_many`, below), and the
results are identical to searching them one at a time.

## 1. Install Rust (once)

* **Windows:** install the *Desktop development with C++* workload from Visual Studio Build
  Tools, then install Rust from https://rustup.rs (default options).
* **macOS / Linux:** `curl https://sh.rustup.rs -sSf | sh`

## 2. Build the core

```
cd expectiastar_core
cargo build --release
cd ..
```

This creates the library that Python loads:

| OS | File |
|---|---|
| Windows | `expectiastar_core\target\release\expectiastar_core.dll` |
| Linux | `expectiastar_core/target/release/libexpectiastar_core.so` |
| macOS | `expectiastar_core/target/release/libexpectiastar_core.dylib` |

Python finds the library in one of three places, checked in this order:

1. the path in the `EXPECTIASTAR_CORE` environment variable
2. the `expectiastar/_native/` folder
3. the `expectiastar_core/target/release/` folder, next to the package

The crate has no dependencies, so it builds offline.

Check that Python can see the library:

```
python -c "from expectiastar import rust_backend as r; print(r.available(), r.why_unavailable())"
```

## 3. Use it

Nothing else changes. Every command takes `--backend auto|rust|python`. The default, `auto`,
uses Rust when the library is built.

```
python -m expectiastar synth    --games 80 --seed 0 --out synth.csv
python -m expectiastar train    synth.csv --out params.json --search-points 5
python -m expectiastar predict  synth.csv --params params.json --row 40 --time 10
python -m expectiastar predict  synth.csv --params params.json --row 40 --backend python   # reference
```

From Python:

```python
from expectiastar import predict, make_engine
pred = predict(state, bundle, time_limit=10)                       # Rust if built
eng  = make_engine(bundle, "alphabeta", horizon=6, backend="rust")  # force Rust

from expectiastar.rust_backend import search_many                   # all CPU cores
preds = search_many(bundle, states, horizon=4, max_nodes=50_000)
```

Training's evaluation step uses `search_many` automatically when the Rust core is available.

Optional, for your machine only: `set RUSTFLAGS=-C target-cpu=native` (PowerShell:
`$env:RUSTFLAGS="-C target-cpu=native"`) before `cargo build --release` can add a few percent.
Results stay identical, because Rust never fuses multiply-adds on its own.

## 4. Check the port on your machine

```
python verify/verify_port.py            # tolerance 1e-9
TOL=0 python verify/verify_port.py      # bit-exact     (PowerShell: $env:TOL="0"; python verify/verify_port.py)
python verify/bench.py                  # Python vs Rust timings
```

## Training

`train` runs in Python and only produces parameter values, which the Rust core then reads.
How it learns from snapshots:

* **Where fights happen.** A tick's fights happen where players *end* the tick, so they are found
  in the later snapshot. A player who died during the tick shows at their base, so they are
  assigned to the nearest node within reach where enemies lost HP that tick.
* **Who won.** The side that lost the smaller share of its HP per player. A death counts as all of
  the HP that player had. On synthetic games this labels about 98% of fights correctly.
* **Noise.** HP changes under 1% of max HP are ignored (`train.HP_EPS`). This absorbs rounding,
  regeneration and item changes in real data.
* **Fitting.** All regressions are penalised and use damped steps, so small or one-sided data
  cannot make the coefficients run away. The lead-cutoff refit is kept only if it is plausible.
* **The position score** has two time-interaction terms (structure difference × time, lane push
  × time), so a feature can matter differently early and late. Older `params.json` files still
  load.

**Test run** on 200 synthetic 6v6 games (`synth --games 200 --engage-bias 400`, then `train`),
which takes a few seconds in total:

| Result | Fitted | Hidden truth |
|---|---|---|
| Fight model θ | (−0.01, 0.46, 0.54, 1.23) | (0, 0.8, 0.9, 1.4) |
| Full-HP loser death rate at 0 / 20 / 40 min | 0.32 / 0.68 / 0.88 | 0.35 / 0.59 / 0.83 |
| Loser-HP spread φ | 3.6 | 4.0 |

Held-out accuracy was 76% overall for the position score (Brier 0.175), and 68% after minute 20.

For synthetic test data, use `--engage-bias 400`. The default, Eternus-like low aggression
produces few fights for the fight model to learn from.

## Limits of the Rust core

These are fixed capacities that keep game states free of heap allocation. Inputs over a
limit are rejected with a clear error.

| Limit | Value |
|---|---|
| Players | 16 |
| Lanes | 6 |
| Structures | 48 |
| Structure HP phases in total | 48 |
| Map nodes | 256 |
| `max_actions_per_player` | 32 |

To raise a limit, change the constants at the top of `expectiastar_core/src/state.rs` and rebuild.

## Bit-exactness

Python and Rust share the same numeric kernels:

* `math.exp`
* left-to-right dot products
* the same incomplete-beta routine
* Python 3.12+'s compensated `sum()`, reproduced in Rust

On the same machine, results match to the last bit. Two cases differ only in the last
digit of some floats:

* comparing against Python older than 3.12, whose `sum()` adds left to right
* comparing across operating systems, whose C math libraries differ by an ulp

## What Rust does not pick up

The Rust core reads the model's *numbers*: the config values, map, hero table and fitted
parameters. It does not read Python *code*. Two kinds of change therefore only apply to the
Python backend (`--backend python`) until they are added to `expectiastar_core/src`:

* a formula changed by subclassing `Config`
* a different heuristic feature function

Training still runs in Python (NumPy/SciPy). It only produces parameter values, and the Rust
core reads those from `params.json`.
