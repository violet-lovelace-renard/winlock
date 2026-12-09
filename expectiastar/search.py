"""ExpectiA*: a Stockfish-style engine for P(Archmother wins), adapted to chance and bounds.

How it maps onto Stockfish:
  Stockfish                         here
  ---------------------------------------------------------------------------------------------
  static eval (NNUE)                Heuristic H (trained on your snapshots) with an error band
  alpha-beta window                 [L, U] interval on every node; dominated moves are skipped
  move ordering                     Rules.joint_moves ranks joint moves by a quick souls score
  transposition table               self.tt, keyed by (state, depth)
  iterative deepening + time        search(): horizon 2, 4, 6, ... until the time/expansion budget ends
  quiescence search                 leaves in an unstable position (fight just happened, low-HP
                                    hero next to enemies) are extended up to `quiescence` more ticks
  principal variation               Prediction.pv: the expected line of play
Differences: Stockfish is depth-first alpha-beta on a deterministic game. Here each tick has a chance
node (fight outcomes), so the search is best-first on bounds (SSS*/B*-style), which handles
probability-weighted children naturally.

Each tick is three levels:  first team's joint move -> second team's joint move -> fight chance node.
The first mover alternates every tick so neither team keeps the information advantage.
  leaves: terminal value, or heuristic H +/- delta(t)
  MAX (Archmother):   L = max L_i, U = max U_i
  MIN (Hidden King):  L = min L_i, U = min U_i
  CHANCE:             L = sum p_i L_i, U = sum p_i U_i
Selection walks down: MAX -> highest U, MIN -> lowest L, CHANCE -> largest p_i (U_i - L_i).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .mapdata import AM, TEAM_NAMES
from .rules import Rules

EPS = 1e-12


class SNode:
    __slots__ = ("kind", "team", "state", "moves", "children", "probs", "L", "U", "V", "prior",
                 "expanded", "frozen", "parents", "depth")

    def __init__(self, kind, team, state, depth, moves=None, prior=0.0):
        self.kind, self.team, self.state, self.depth = kind, team, state, depth
        self.moves = moves or {}
        self.children, self.probs, self.parents = [], [], []
        self.L, self.U, self.V = 0.0, 1.0, 0.5
        self.prior = prior
        self.expanded = False
        self.frozen = False


@dataclass
class Prediction:
    p_archmother: float          # point estimate of P(Archmother wins)
    low: float                   # lower bound
    high: float                  # upper bound
    confidence: float            # 1 - (high - low)
    decided: bool                # interval lies entirely on one side of 0.5
    favoured: str
    expansions: int
    depth: int = 0               # deepest horizon completed (ticks of 30 s)
    seconds: float = 0.0
    best_moves: dict = field(default_factory=dict)
    pv: list = field(default_factory=list)    # principal variation: expected line of play

    @property
    def p_hidden_king(self):
        return 1 - self.p_archmother

    def confidence_label(self):
        if self.decided and self.confidence >= 0.8:
            return "high"
        if self.decided or self.confidence >= 0.6:
            return "medium"
        return "low"

    def summary(self):
        return (f"P(Archmother wins) = {self.p_archmother:.3f}  [{self.low:.3f}, {self.high:.3f}]  "
                f"favoured: {self.favoured}  confidence: {self.confidence:.2f} ({self.confidence_label()})"
                f"{'  decided' if self.decided else ''}  depth: {self.depth} ticks  "
                f"expansions: {self.expansions}  time: {self.seconds:.1f}s")


class ExpectiAStar:
    """horizon     deepest look-ahead in ticks (iterative deepening goes 2, 4, ... up to it)
    budget      max node expansions in total
    time_limit  seconds; None = no limit (like Stockfish's movetime)
    quiescence  extra ticks allowed past the horizon while the position is unstable"""

    def __init__(self, bundle, horizon=6, budget=1500, eps=0.02, stop_when_decided=False,
                 time_limit=None, quiescence=2, deepen_step=2):
        self.b = bundle
        self.rules = Rules(bundle)
        self.horizon, self.budget, self.eps = horizon, budget, eps
        self.stop_when_decided = stop_when_decided
        self.time_limit, self.quiescence, self.deepen_step = time_limit, quiescence, deepen_step
        self.tt: dict = {}
        self._cur_horizon = horizon

    # ---------------------------------------------------------------- nodes
    def _leaf_bounds(self, n: SNode):
        p, lo, hi = self.b.heur.value(n.state, self.b.gmap, self.b.chars, self.b.cfg)
        n.L, n.U, n.V = lo, hi, p

    def make_tick_node(self, state, depth) -> SNode:
        key = (state.key(), depth)
        if key in self.tt:
            return self.tt[key]
        first = AM if state.tick % 2 == 0 else 1 - AM
        n = SNode("DEC1", first, state, depth)
        tv = self.rules.terminal_value(state)
        if tv is not None:
            n.L = n.U = n.V = tv
            n.frozen = True
        else:
            self._leaf_bounds(n)
            h = self._cur_horizon
            if depth >= h + self.quiescence or (depth >= h and not state.unstable()):
                n.frozen = True
        self.tt[key] = n
        return n

    def _link(self, parent, child, prob=1.0):
        parent.children.append(child)
        parent.probs.append(prob)
        child.parents.append(parent)

    def expand(self, n: SNode):
        if n.kind == "DEC1":
            for score, mv in self.rules.joint_moves(n.state, n.team):
                c = SNode("DEC2", 1 - n.team, n.state, n.depth, moves=mv, prior=score)
                c.L, c.U, c.V = n.L, n.U, n.V
                self._link(n, c)
        elif n.kind == "DEC2":
            for score, mv in self.rules.joint_moves(n.state, n.team):
                moves = dict(n.moves)
                moves.update(mv)
                c = SNode("CHANCE", None, n.state, n.depth, moves=moves, prior=score)
                self._link(n, c)
                self._expand_chance(c)
        elif n.kind == "CHANCE":
            self._expand_chance(n)
        n.expanded = True
        self.recompute(n)

    def _expand_chance(self, c: SNode):
        if c.expanded:
            return
        pl = self.rules.plan(c.state, c.moves)
        for prob, out in self.rules.outcomes(c.state, pl):
            ns = self.rules.apply(c.state, pl, out)
            self._link(c, self.make_tick_node(ns, c.depth + 1), prob)
        c.expanded = True
        self.recompute(c)

    # ---------------------------------------------------------------- backup
    def recompute(self, n: SNode) -> bool:
        if not n.children:
            return False
        old = (n.L, n.U, n.V, n.frozen)
        if n.kind == "CHANCE":
            n.L = sum(p * c.L for p, c in zip(n.probs, n.children))
            n.U = sum(p * c.U for p, c in zip(n.probs, n.children))
            n.V = sum(p * c.V for p, c in zip(n.probs, n.children))
        else:
            agg = max if n.team == AM else min
            n.L = agg(c.L for c in n.children)
            n.U = agg(c.U for c in n.children)
            n.V = agg(c.V for c in n.children)
        n.frozen = n.frozen or all(c.frozen for c in n.children)
        return old != (n.L, n.U, n.V, n.frozen)

    def backup(self, n: SNode):
        stack = list(n.parents)
        while stack:
            m = stack.pop()
            if self.recompute(m):
                stack.extend(m.parents)

    # ---------------------------------------------------------------- select
    def select(self, root: SNode):
        n = root
        while n.expanded:
            live = [c for c in n.children if not c.frozen]
            if n.kind != "CHANCE":
                if n.team == AM:
                    best_l = max(c.L for c in n.children)
                    live = [c for c in live if c.U >= best_l - EPS and c.U - c.L > EPS]
                    pick = max(live, key=lambda c: (c.U, c.prior), default=None)
                else:
                    best_u = min(c.U for c in n.children)
                    live = [c for c in live if c.L <= best_u + EPS and c.U - c.L > EPS]
                    pick = min(live, key=lambda c: (c.L, -c.prior), default=None)
            else:
                live = [(p, c) for p, c in zip(n.probs, n.children) if not c.frozen and c.U - c.L > EPS]
                pick = max(live, key=lambda pc: (pc[0] * (pc[1].U - pc[1].L), pc[0]), default=(0, None))[1]
            if pick is None:
                n.frozen = True        # nothing left here can change the root's answer
                self.backup(n)
                return None
            n = pick
        return n

    # ---------------------------------------------------------------- principal variation
    def principal_variation(self, root: SNode, max_ticks=12) -> list:
        """Best move for whoever moves at each level, most likely fight outcome at chance nodes."""
        line, n = [], root
        while n is not None and n.children and len(line) < max_ticks:
            if n.kind == "CHANCE":
                i = max(range(len(n.children)), key=lambda k: n.probs[k])
                n = n.children[i]
                continue
            pick = (max if n.team == AM else min)(n.children, key=lambda c: c.V)
            if n.kind == "DEC2":
                line.append({"minute": round(n.state.t, 1), "P(Archmother)": round(pick.V, 3),
                             "moves": {pid: f"{a.kind}->{a.dest}" for pid, a in sorted(pick.moves.items())}})
            n = pick
        return line

    # ---------------------------------------------------------------- one pass
    def _search_once(self, state, horizon, budget, deadline):
        self.tt = {}
        self._cur_horizon = horizon
        root = self.make_tick_node(state, 0)
        expansions = guard = 0
        completed = True
        while guard < budget * 20:
            guard += 1
            if root.frozen or root.U - root.L < self.eps:
                break
            if self.stop_when_decided and (root.L > 0.5 or root.U < 0.5):
                break
            if expansions >= budget or (deadline and time.monotonic() > deadline):
                completed = False
                break
            leaf = self.select(root)
            if leaf is None:
                continue
            self.expand(leaf)
            self.backup(leaf)
            expansions += 1
        return root, expansions, completed

    # ---------------------------------------------------------------- run
    def search(self, state) -> Prediction:
        """Iterative deepening: horizon 2, 4, ... up to self.horizon, sharing the expansion budget
        and time limit. The deepest pass that finished is reported (or the last one if none did)."""
        start = time.monotonic()
        deadline = start + self.time_limit if self.time_limit else None
        left = self.budget
        best = None
        h = min(self.deepen_step, self.horizon)
        while True:
            root, used, completed = self._search_once(state, h, left, deadline)
            left -= used
            if completed or best is None:
                best = (root, h, completed)
            if h >= self.horizon or left <= 0 or (deadline and time.monotonic() > deadline):
                break
            h = min(h + self.deepen_step, self.horizon)
        root, depth, _ = best
        lo, hi = root.L, root.U
        p = min(max(root.V, lo), hi)
        moves = {}
        if root.children:
            pick = (max if root.team == AM else min)(root.children, key=lambda c: c.V)
            moves = {pid: f"{a.kind}->{a.dest}" for pid, a in pick.moves.items()}
        return Prediction(p, lo, hi, 1 - (hi - lo), lo > 0.5 or hi < 0.5,
                          TEAM_NAMES[AM] if p >= 0.5 else TEAM_NAMES[1 - AM],
                          self.budget - left, depth, time.monotonic() - start, moves,
                          self.principal_variation(root))
