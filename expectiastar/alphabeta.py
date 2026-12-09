"""Depth-first alpha-beta engine (Stockfish-style) for P(Archmother wins).

What it does, mapped to the six ideas:
  1. Null-window tests.  Every search asks a yes/no question, "is the value >= x?", with the window
     (x - tiny, x). The win/loss verdict is the test at x = 0.5; a calibrated probability comes from
     bisecting x (MTD-style), starting from the previous estimate (aspiration).
  2. Star1 at fight (chance) nodes.  Outcomes are searched most likely first. Unsearched outcomes are
     bounded by their heuristic band H +/- delta (or [0, 1]); as soon as the weighted sum is guaranteed
     to land outside the window, the rest are skipped.
  3. Lazy expansion.  Depth-first: one move is searched at a time and a cutoff stops the siblings
     from ever being built or simulated.
  4. Persistent transposition table.  Bounds are stored per position with the depth searched below
     it, kept across deepening passes and across null-window tests, and the best move found for each
     player in each position is tried first next time.
  5. One decision per player.  Each tick is 12 plies in 6v6 (first team's 6 players one by one, then
     the second team's 6), then the fight chance node. Branching is k + ... + k per team instead of
     k^6, and a bad
     first choice is cut before its combinations are built.
  6. Move ordering and reductions.  Killer moves (cutoff moves at the same ply), a history table
     (moves that caused cutoffs anywhere), and late move reductions (moves ordered late are first
     searched one tick shallower and re-searched only if they look good).

Leaf values: H (mode "mid"), H - delta (mode "low") or H + delta (mode "high"). The point estimate
comes from "mid"; the low-high range from bisecting the "low" and "high" games, which reproduces
the interval idea of the best-first engine (search.py, still available).
Caveat: the heuristic band is statistical, so Star1 cuts that use it are approximate, not proofs.
Use star_bounds="global" for cuts that only rely on 0 <= P <= 1.
"""
from __future__ import annotations

import time

from .mapdata import AM, HK, TEAM_NAMES
from .rules import Rules
from .search import Prediction

INF = float("inf")
NULL = 1e-7


class _Stop(Exception):
    """Raised when the time limit or node budget runs out."""


class AlphaBetaEngine:
    """horizon            deepest look-ahead in ticks (iterative deepening goes 1, 2, ... up to it)
    time_limit         seconds; None = no limit. ~70% goes to deepening, the rest to the low-high range
    max_nodes          node budget across the whole search
    tol                width the point estimate is bisected down to
    interval           compute the low-high range by bisecting the pessimistic/optimistic games
    interval_tol       width those bisections stop at
    quiescence         extra ticks allowed past the horizon while the position is unstable
    lmr                late move reductions on/off; lmr_full_moves = moves searched at full depth first
    star_bounds        "heuristic" (H +/- delta, tighter, approximate) or "global" ([0, 1], exact)"""

    def __init__(self, bundle, horizon=6, time_limit=None, max_nodes=200_000, tol=0.01,
                 interval=True, interval_tol=0.03, quiescence=2, lmr=True, lmr_full_moves=1,
                 star_bounds="heuristic", history_weight=50.0, tt_max=2_000_000):
        self.b = bundle
        self.rules = Rules(bundle)
        self.horizon, self.time_limit, self.max_nodes = horizon, time_limit, max_nodes
        self.tol, self.interval, self.interval_tol = tol, interval, interval_tol
        self.quiescence, self.lmr, self.lmr_full_moves = quiescence, lmr, lmr_full_moves
        self.star_bounds, self.history_weight, self.tt_max = star_bounds, history_weight, tt_max
        self.reset()

    def reset(self):
        """Clear all tables (call between unrelated positions; kept within one search)."""
        self.tt = {}          # (state key, mode) -> [depth, lower bound, upper bound]
        self.best = {}        # (state key, pid) -> best Action found (move ordering, PV)
        self.killers = {}     # (ply, pid) -> up to 2 Actions that caused cutoffs
        self.history = {}     # (pid, kind, dest) -> cutoff score
        self.leaf_cache = {}  # state key -> (H, H - delta, H + delta)
        self.act_cache = {}   # (state key, pid) -> [(quick score, Action)]
        self.nodes = 0
        self._deadline = None
        self._node_cap = self.max_nodes

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _key(state):
        k = state.meta.get("_key")
        if k is None:
            k = state.key()
            state.meta["_key"] = k
        return k

    def _tick(self):
        self.nodes += 1
        if self.nodes >= self._node_cap:
            raise _Stop
        if self._deadline and (self.nodes & 127) == 0 and time.monotonic() > self._deadline:
            raise _Stop

    def _leaf_triple(self, state, key):
        v = self.leaf_cache.get(key)
        if v is None:
            v = self.b.heur.value(state, self.b.gmap, self.b.chars, self.b.cfg)
            self.leaf_cache[key] = v
        return v

    def leaf(self, state, key, mode):
        p, lo, hi = self._leaf_triple(state, key)
        return p if mode == "mid" else lo if mode == "low" else hi

    def child_bounds(self, state):
        tv = self.rules.terminal_value(state)
        if tv is not None:
            return tv, tv
        if self.star_bounds == "global":
            return 0.0, 1.0
        _, lo, hi = self._leaf_triple(state, self._key(state))
        return lo, hi

    @staticmethod
    def _order(state):
        first = AM if state.tick % 2 == 0 else HK
        return sorted(state.players, key=lambda p: (p.team != first, p.pid))

    def _actions(self, state, key, p):
        ck = (key, p.pid)
        acts = self.act_cache.get(ck)
        if acts is None:
            acts = self.rules.player_actions(state, p)
            self.act_cache[ck] = acts
        return acts

    def ordered_actions(self, state, key, p, moves, ply):
        """TT best move first, then killers, then quick score + history. A farm target a teammate
        already took this tick is halved, since the wave is shared."""
        opts = self._actions(state, key, p)
        if len(opts) == 1:
            return [opts[0][1]]
        mates_farm = {a.dest for pid, a in moves.items() if a.kind == "farm" and self._team_of(state, pid) == p.team}
        tt_best = self.best.get((key, p.pid))
        killers = self.killers.get((ply, p.pid), ())
        scored = []
        for s, a in opts:
            if a.kind == "farm" and a.dest in mates_farm:
                s *= 0.5
            pri = s + self.history_weight * self.history.get((p.pid, a.kind, a.dest), 0.0)
            if a in killers:
                pri += 1e6
            if a == tt_best:
                pri += 1e9
            scored.append((pri, a))
        scored.sort(key=lambda x: -x[0])
        return [a for _, a in scored]

    @staticmethod
    def _team_of(state, pid):
        for q in state.players:
            if q.pid == pid:
                return q.team
        return None

    def _record_cutoff(self, ply, pid, a, depth):
        ks = self.killers.setdefault((ply, pid), [])
        if a not in ks:
            ks.insert(0, a)
            del ks[2:]
        hk = (pid, a.kind, a.dest)
        self.history[hk] = self.history.get(hk, 0.0) + depth * depth

    # ------------------------------------------------------------------ search
    def search_tick(self, state, d, alpha, beta, mode, ext, ply):
        """Value of a position at the start of a tick, fail-soft, inside window (alpha, beta)."""
        self._tick()
        tv = self.rules.terminal_value(state)
        if tv is not None:
            return tv
        key = self._key(state)
        if d <= 0:
            if ext < self.quiescence and state.unstable():
                d, ext = 1, ext + 1                   # quiescence: don't stop mid-fight
            else:
                return self.leaf(state, key, mode)
        tk = (key, mode)
        e = self.tt.get(tk)
        if e and e[0] >= d:
            if e[1] >= beta:
                return e[1]
            if e[2] <= alpha:
                return e[2]
            alpha, beta = max(alpha, e[1]), min(beta, e[2])
        a0, b0 = alpha, beta
        v = self.search_player(state, key, d, alpha, beta, mode, ext, ply, self._order(state), 0, {}, 0)
        lo, hi = (e[1], e[2]) if (e and e[0] == d) else (0.0, 1.0)
        if v <= a0:
            hi = min(hi, v)
        elif v >= b0:
            lo = max(lo, v)
        else:
            lo = hi = v
        if lo > hi:
            lo = hi = v
        if len(self.tt) >= self.tt_max:
            self.tt.clear()
        self.tt[tk] = [d, lo, hi]
        return v

    def search_player(self, state, key, d, alpha, beta, mode, ext, ply, order, i, moves, red):
        """One player's decision (idea 5). Archmother players maximise, Hidden King players minimise."""
        if i == len(order):
            return self.search_chance(state, d, alpha, beta, mode, ext, ply, moves, red)
        p = order[i]
        acts = self.ordered_actions(state, key, p, moves, ply)
        if len(acts) == 1:
            moves[p.pid] = acts[0]
            v = self.search_player(state, key, d, alpha, beta, mode, ext, ply, order, i + 1, moves, red)
            del moves[p.pid]
            return v
        maxing = p.team == AM
        best, best_a = (-INF if maxing else INF), None
        killers = self.killers.get((ply, p.pid), ())
        for idx, a in enumerate(acts):
            moves[p.pid] = a
            r = 0
            if self.lmr and idx >= self.lmr_full_moves and d >= 2 and red == 0 and a not in killers:
                r = 1                                   # late move reduction (idea 6)
            v = self.search_player(state, key, d, alpha, beta, mode, ext, ply, order, i + 1, moves, max(red, r))
            if r and ((maxing and v > alpha) or (not maxing and v < beta)):
                v = self.search_player(state, key, d, alpha, beta, mode, ext, ply, order, i + 1, moves, red)
            del moves[p.pid]
            if maxing:
                if v > best:
                    best, best_a = v, a
                alpha = max(alpha, v)
            else:
                if v < best:
                    best, best_a = v, a
                beta = min(beta, v)
            if alpha >= beta:
                self._record_cutoff(ply, p.pid, a, d)    # killer + history (idea 6)
                break
        if best_a is not None:
            self.best[(key, p.pid)] = best_a            # move ordering for later passes (idea 4)
        return best

    def search_chance(self, state, d, alpha, beta, mode, ext, ply, moves, red):
        """Fight outcomes with Star1 pruning (idea 2), most likely outcome first."""
        pl = self.rules.plan(state, moves)
        outs = self.rules.outcomes(state, pl)
        nd = d - 1 - red
        if len(outs) == 1:
            return self.search_tick(self.rules.apply(state, pl, outs[0][1]), nd, alpha, beta, mode, ext, ply + 1)
        outs = sorted(outs, key=lambda x: -x[0])
        kids = [(p, self.rules.apply(state, pl, out)) for p, out in outs]
        bounds = [self.child_bounds(ns) for _, ns in kids]
        sum_lo = sum(p * lo for (p, _), (lo, _) in zip(kids, bounds))
        sum_hi = sum(p * hi for (p, _), (_, hi) in zip(kids, bounds))
        acc = 0.0
        for (p, ns), (lo, hi) in zip(kids, bounds):
            # Star1: can we already decide using bounds for everything not yet searched?
            if acc + sum_lo >= beta:
                return acc + sum_lo
            if acc + sum_hi <= alpha:
                return acc + sum_hi
            sum_lo -= p * lo
            sum_hi -= p * hi
            ca = max((alpha - acc - sum_hi) / p, 0.0)
            cb = min((beta - acc - sum_lo) / p, 1.0)
            if ca >= cb:
                ca = cb - NULL
            v = self.search_tick(ns, nd, ca, cb, mode, ext, ply + 1)
            acc += p * v
        return acc

    # ------------------------------------------------------------------ null-window driver (idea 1)
    def test(self, state, d, x, mode):
        """Null-window test: is the value >= x?  Returns (answer, fail-soft bound)."""
        v = self.search_tick(state, d, x - NULL, x, mode, 0, 0)
        return v >= x, v

    def bisect(self, state, d, mode, first_x, tol, lo=0.0, hi=1.0, max_tests=14):
        """Shrink [lo, hi] around the value with null-window tests, starting at first_x."""
        x = min(max(first_x, lo + tol / 4), hi - tol / 4)
        tests = 0
        while hi - lo > tol and tests < max_tests:
            ge, v = self.test(state, d, x, mode)
            tests += 1
            if ge:
                lo = max(lo, min(v, hi))
            else:
                hi = min(hi, max(v, lo))
            x = (lo + hi) / 2
        return lo, hi

    # ------------------------------------------------------------------ principal variation
    def principal_variation(self, state, depth) -> list:
        line, s = [], state
        for _ in range(max(depth, 1)):
            if self.rules.terminal_value(s) is not None:
                break
            key = self._key(s)
            moves = {}
            for p in self._order(s):
                a = self.best.get((key, p.pid)) or self.ordered_actions(s, key, p, moves, 0)[0]
                moves[p.pid] = a
            pl = self.rules.plan(s, moves)
            prob, out = max(self.rules.outcomes(s, pl), key=lambda x: x[0])
            line.append({"minute": round(s.t, 1),
                         "moves": {pid: f"{a.kind}->{a.dest}" for pid, a in sorted(moves.items())},
                         "fights": [f.node for f in pl.fights]})
            s = self.rules.apply(s, pl, out)
        return line

    # ------------------------------------------------------------------ run
    def search(self, state) -> Prediction:
        start = time.monotonic()
        self.reset()
        main_deadline = start + 0.7 * self.time_limit if self.time_limit else None
        final_deadline = start + self.time_limit if self.time_limit else None
        root_key = self._key(state)
        guess = self.leaf(state, root_key, "mid")
        done_depth, point = 0, guess

        # iterative deepening of the point estimate, aspiration from the previous pass
        self._deadline = main_deadline
        self._node_cap = int(0.7 * self.max_nodes) if self.interval else self.max_nodes
        try:
            for d in range(1, self.horizon + 1):
                lo, hi = self.bisect(state, d, "mid", guess, self.tol)
                point, done_depth, guess = (lo + hi) / 2, d, (lo + hi) / 2
                for k in self.history:                  # age the history table between passes
                    self.history[k] *= 0.5
        except _Stop:
            pass

        # low-high range at the deepest finished depth: verdict tests at 0.5 come first
        delta = self.b.heur.delta(state.t)
        low, high = max(point - delta, 0.0), min(point + delta, 1.0)
        if self.interval and done_depth > 0:
            self._deadline = final_deadline
            self._node_cap = self.max_nodes
            try:
                low = self.bisect(state, done_depth, "low", 0.5, self.interval_tol)[0]
                high = self.bisect(state, done_depth, "high", 0.5, self.interval_tol)[1]
            except _Stop:
                pass
        low, high = min(low, point), max(high, point)
        pv = self.principal_variation(state, done_depth)
        return Prediction(point, low, high, 1 - (high - low), low > 0.5 or high < 0.5,
                          TEAM_NAMES[AM] if point >= 0.5 else TEAM_NAMES[HK],
                          self.nodes, done_depth, time.monotonic() - start,
                          pv[0]["moves"] if pv else {}, pv)
