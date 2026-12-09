"""Trainable / replaceable models.

  CharacterTable  character -> linear base win curve w_c(t) = a + b t
  FightModel      who wins a fight (logistic power model + under-tower offset)
  LossModel       how much HP a fight loser loses (Beta), which decides death (<5% HP)
  Heuristic       P(Archmother wins | state) at the search depth limit, with an error band

Each has to_dict / from_dict, and a fit method used by train.py. To plug in your own,
subclass and keep the same method names (p_win, p_die, survive_hp, value).
"""
from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import betainc, betaln

from .config import Config, clip


def sigmoid(z):
    """Scalars use math.exp (the same C function the Rust core calls), arrays use numpy."""
    if np.ndim(z) == 0:
        try:
            return 1.0 / (1.0 + math.exp(-float(z)))
        except OverflowError:
            return 0.0
    return 1.0 / (1.0 + np.exp(-z))


# ---------------------------------------------------------------------------
# Incomplete beta used by the fight model during search. Same algorithm and the same arithmetic
# order as the Rust core (expectiastar_core/src/models.rs), so both backends agree bit for bit.
# (SciPy's betainc is still used for training, which only produces parameter values.)
_LANCZOS = (0.99999999999980993, 676.5203681218851, -1259.1392167224028, 771.32342877765313,
            -176.61502916214059, 12.507343278686905, -0.13857109526572012, 9.9843695780195716e-6,
            1.5056327351493116e-7)


def ln_gamma(x: float) -> float:
    """ln Gamma(x), Lanczos approximation (g = 7, 9 terms)."""
    if x < 0.5:
        return math.log(math.pi / abs(math.sin(math.pi * x))) - ln_gamma(1.0 - x)
    x = x - 1.0
    a = _LANCZOS[0]
    t = x + 7.5
    for i in range(1, 9):
        a += _LANCZOS[i] / (x + float(i))
    return 0.5 * math.log(2.0 * math.pi) + (x + 0.5) * math.log(t) - t + math.log(a)


def _betacf(a, b, x):
    fpmin, eps = 1e-300, 1e-16
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, 10_000):
        m = float(m)
        m2 = 2.0 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < eps:
            break
    return h


def betainc_search(a: float, b: float, x: float) -> float:
    """Regularised incomplete beta I_x(a, b), continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def logit(p: float) -> float:
    p = clip(p, 1e-6, 1 - 1e-6)
    return math.log(p / (1 - p))


def fit_logistic(X, y, w=None, l2=1e-2, offset=None, init=None, iters=100):
    """Weighted, L2-penalised logistic regression. Accepts soft labels y in [0, 1].
    Damped Newton steps: a step is halved until the penalised loss goes down, so separable or tiny
    data cannot make the coefficients run away (the penalty keeps them finite)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, d = X.shape
    w = np.ones(n) if w is None else np.asarray(w, float)
    off = np.zeros(n) if offset is None else np.asarray(offset, float)
    beta = np.zeros(d) if init is None else np.array(init, float)
    if not np.all(np.isfinite(beta)):
        beta = np.zeros(d)

    def loss(b):
        z = X @ b + off
        # log(1 + e^z) - y z, computed stably
        return float(np.sum(w * (np.logaddexp(0.0, z) - y * z)) + 0.5 * l2 * b @ b)

    cur = loss(beta)
    for _ in range(iters):
        p = sigmoid(X @ beta + off)
        g = X.T @ (w * (p - y)) + l2 * beta
        H = (X * (w * p * (1 - p))[:, None]).T @ X + l2 * np.eye(d)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, g, rcond=None)[0]
        t = 1.0
        while t > 1e-6:
            nb = beta - t * step
            nl = loss(nb)
            if nl <= cur:
                break
            t *= 0.5
        else:
            break
        beta, delta, cur = nb, t * np.linalg.norm(step), nl
        if delta < 1e-9:
            break
    return beta


# ---------------------------------------------------------------------------
DEFAULT_HERO_CSV = Path(__file__).parent / "data_files" / "hero_winrates_top1pct_30s.csv"


class CharacterTable:
    """Lookup: character -> base win probability over time, w_c(t).

    Two curve forms:
      mode "logit"   w = sigmoid(a + b t)   (your top-1% table: beta_0_intercept, beta_1_slope_per_min)
      mode "linear"  w = a + b t            (simple character,intercept,slope CSVs)
    If 30-second columns (00:00, 00:30, ... 50:00) are present, w_c(t) is read from them with linear
    interpolation, and the fitted line is used outside that range. Heroes can be looked up by name or id.
    Unknown heroes get 0.5 and are listed in `missing`."""

    def __init__(self, table: dict | None = None, mode: str = "linear", curves: dict | None = None,
                 curve_times: list | None = None, aliases: dict | None = None):
        self.table = {self.norm(k): tuple(v) for k, v in (table or {}).items()}
        self.mode = mode
        self.curves = {self.norm(k): list(v) for k, v in (curves or {}).items()}
        self.curve_times = list(curve_times or [])          # minutes, ascending
        self.aliases = {self.norm(k): self.norm(v) for k, v in (aliases or {}).items()}
        self.missing: set[str] = set()
        self.names: list[str] = list((table or {}).keys())   # display names, in file order when read from CSV
        self.pick_weights: list[float] = [1.0] * len(self.names)
        self.source_path: str | None = None

    @staticmethod
    def norm(name: str) -> str:
        return re.sub(r"[^a-z0-9]", "", str(name).lower())

    def _key(self, hero):
        k = self.norm(hero)
        k = self.aliases.get(k, k)
        if k not in self.table and k.startswith("the"):
            k = self.aliases.get(k[3:], k[3:])
        return k

    def _line(self, a, b, t):
        return float(sigmoid(a + b * t)) if self.mode == "logit" else a + b * t

    def win_prob(self, hero: str, t: float) -> float:
        key = self._key(hero)
        if key not in self.table:
            self.missing.add(str(hero))
            return 0.5
        ts = self.curve_times
        curve = self.curves.get(key)
        if curve and ts and ts[0] <= t <= ts[-1]:
            i = min(int(np.searchsorted(ts, t, side="right")) - 1, len(ts) - 2)
            frac = (t - ts[i]) / (ts[i + 1] - ts[i])
            p = curve[i] + frac * (curve[i + 1] - curve[i])
        else:
            a, b = self.table[key]
            p = self._line(a, b, t)
        return clip(p, 0.02, 0.98)

    @classmethod
    def from_csv(cls, path) -> "CharacterTable":
        """Reads either your top-1% format (hero_id, hero_name, matches, beta_0_intercept,
        beta_1_slope_per_min, 00:00 ... 50:00) or a simple character,intercept,slope CSV."""
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if any((v or "").strip() for v in r.values())]
        if not rows:
            return cls()
        cols = list(rows[0].keys())
        if "beta_0_intercept" in cols:
            time_cols = [c for c in cols if re.fullmatch(r"\d{1,3}:\d{2}", c or "")]
            times = [int(c.split(":")[0]) + int(c.split(":")[1]) / 60.0 for c in time_cols]
            order = sorted(range(len(times)), key=lambda i: times[i])
            table, curves, aliases = {}, {}, {}
            for r in rows:
                name = r["hero_name"]
                table[name] = (float(r["beta_0_intercept"]), float(r["beta_1_slope_per_min"]))
                if time_cols:
                    curves[name] = [float(r[time_cols[i]]) for i in order]
                if r.get("hero_id"):
                    aliases[str(r["hero_id"]).strip()] = name
            obj = cls(table, "logit", curves, [times[i] for i in order], aliases)
            obj.names = [r["hero_name"] for r in rows]
            obj.pick_weights = [float(r.get("matches") or 1.0) for r in rows]
        else:
            obj = cls({r["character"]: (float(r["intercept"]), float(r["slope"])) for r in rows}, "linear")
            obj.names = [r["character"] for r in rows]
            obj.pick_weights = [1.0] * len(rows)
        obj.source_path = str(path)
        return obj

    @classmethod
    def default(cls) -> "CharacterTable":
        """The bundled top-1% hero win-rate table (empty table if the file is missing)."""
        return cls.from_csv(DEFAULT_HERO_CSV) if DEFAULT_HERO_CSV.exists() else cls()

    def to_dict(self):
        return {"mode": self.mode, "table": {k: list(v) for k, v in self.table.items()},
                "curves": self.curves, "curve_times": self.curve_times, "aliases": self.aliases}

    @classmethod
    def from_dict(cls, d):
        return cls(d["table"], d.get("mode", "linear"), d.get("curves"), d.get("curve_times"), d.get("aliases"))


def strength(player, t: float, mean_souls: float, chars: CharacterTable) -> float:
    """logit(base win curve) + log(souls relative to the match average). Soul weight fixed at 1."""
    return logit(chars.win_prob(player.hero, t)) + math.log((player.souls + 200.0) / (mean_souls + 200.0))


# ---------------------------------------------------------------------------
class FightModel:
    """P(side A wins) = sigmoid(theta . [1, dStrength, dNumbers, dHP]).
    Under an enemy structure: logit P_att = k0 + logit(dive_base) + k2 * logit(P_power_att)."""

    def __init__(self, theta=(0.0, 0.5, 0.6, 1.0), kappa=(0.0, 1.0), dive_base=0.30):
        self.theta = np.array(theta, float)
        self.kappa = np.array(kappa, float)
        self.dive_base = dive_base

    def features(self, side_a, side_b, t, mean_souls, chars, hp_of=None):
        hp_of = hp_of or (lambda p: p.hp)
        sa = sum(strength(p, t, mean_souls, chars) for p in side_a)
        sb = sum(strength(p, t, mean_souls, chars) for p in side_b)
        ha = sum(hp_of(p) for p in side_a)
        hb = sum(hp_of(p) for p in side_b)
        return np.array([1.0, sa - sb, len(side_a) - len(side_b), ha - hb])

    def p_power_f(self, f) -> float:
        z = 0.0
        for i in range(4):                     # left-to-right, same as the Rust core
            z += float(self.theta[i]) * float(f[i])
        return float(sigmoid(z))

    def p_tower(self, pp_att: float) -> float:
        z = self.kappa[0] + logit(self.dive_base) + self.kappa[1] * logit(pp_att)
        return float(sigmoid(z))

    def p_win(self, side_a, side_b, t, mean_souls, chars, tower_owner=None, hp_of=None) -> float:
        f = self.features(side_a, side_b, t, mean_souls, chars, hp_of)
        pp = self.p_power_f(f)
        if tower_owner is None:
            return pp
        a_attacks = side_a[0].team != tower_owner
        pp_att = pp if a_attacks else 1 - pp
        p_att = self.p_tower(pp_att)
        return p_att if a_attacks else 1 - p_att

    def fit(self, neutral, tower, l2=1.0):
        """neutral: list of (features with A=Archmother, A won). tower: (features with A=attacker, attacker won)."""
        allf = neutral + tower
        if len(allf) >= 10:
            X = np.array([f for f, _ in allf])
            y = np.array([y for _, y in allf])
            # theta from all fights; tower fights included through their power features as a first pass
            self.theta = fit_logistic(X, y, l2=l2, init=self.theta)
            if neutral and len(neutral) >= 10:
                Xn = np.array([f for f, _ in neutral])
                yn = np.array([y for _, y in neutral])
                self.theta = fit_logistic(Xn, yn, l2=l2, init=self.theta)
        if len(tower) >= 10:
            Xt = np.array([[1.0, logit(self.p_power_f(f))] for f, _ in tower])
            yt = np.array([y for _, y in tower])
            self.kappa = fit_logistic(Xt, yt, l2=l2, offset=np.full(len(yt), logit(self.dive_base)),
                                      init=self.kappa)
        return self

    def to_dict(self):
        return {"theta": self.theta.tolist(), "kappa": self.kappa.tolist(), "dive_base": self.dive_base}

    @classmethod
    def from_dict(cls, d):
        return cls(d["theta"], d["kappa"], d.get("dive_base", 0.30))


# ---------------------------------------------------------------------------
class LossModel:
    """Fight loser's HP loss X ~ Beta(mean mu(t), concentration phi), mu(t) = sigmoid(m0 + m1 t).
    The loser dies if HP - X < death_frac. Default mu(t) is calibrated so a full-HP loser dies
    with probability clip(0.35 + 0.012t, 0.35, 0.85)."""

    def __init__(self, m0=0.0, m1=0.0, phi=4.0, death_frac=0.05):
        self.m0, self.m1, self.phi, self.death_frac = m0, m1, phi, death_frac

    @classmethod
    def calibrated(cls, cfg: Config, phi=4.0):
        ts, zs = [], []
        for t in range(0, 61, 5):
            target = cfg.p_death_full_hp(t)
            c = 1.0 - cfg.death_hp_frac
            f = lambda mu: (1 - betainc(mu * phi, (1 - mu) * phi, c)) - target
            mu = brentq(f, 1e-3, 1 - 1e-4)
            ts.append(t)
            zs.append(logit(mu))
        m1, m0 = np.polyfit(ts, zs, 1)
        return cls(float(m0), float(m1), phi, cfg.death_hp_frac)

    def ab(self, t):
        mu = float(sigmoid(self.m0 + self.m1 * t))
        return mu * self.phi, (1 - mu) * self.phi

    def p_die(self, h: float, t: float) -> float:
        c = h - self.death_frac
        if c <= 0:
            return 1.0
        a, b = self.ab(t)
        return float(1 - betainc_search(a, b, min(c, 1.0)))

    def survive_hp(self, h: float, t: float) -> float:
        """Expected HP left for a loser who survives."""
        c = min(h - self.death_frac, 1.0)
        if c <= 0:
            return self.death_frac
        a, b = self.ab(t)
        ic = betainc_search(a, b, c)
        if ic < 1e-12:
            return self.death_frac
        mean_x = a / (a + b) * betainc_search(a + 1, b, c) / ic
        return max(h - mean_x, self.death_frac)

    def fit(self, records):
        """records: (t, hp_before, hp_after or None if died)."""
        if len(records) < 10:
            return self
        recs = [(t, h0, h1) for t, h0, h1 in records if h0 > self.death_frac]

        def nll(params):
            m0, m1, lphi = params
            if not (math.log(0.5) <= lphi <= math.log(200.0)) or abs(m1) > 1.0:
                return 1e12                       # keep the Beta concentration and slope plausible
            phi = math.exp(lphi)
            total = 0.0
            for t, h0, h1 in recs:
                mu = clip(float(sigmoid(m0 + m1 * t)), 1e-4, 1 - 1e-4)
                a, b = mu * phi, (1 - mu) * phi
                c = min(h0 - self.death_frac, 1.0)
                if h1 is None:                      # died: X > c (censored)
                    total -= math.log(max(1 - betainc(a, b, c), 1e-12))
                else:                               # survived: X observed
                    x = clip(h0 - h1, 1e-4, 1 - 1e-4)
                    total -= (a - 1) * math.log(x) + (b - 1) * math.log(1 - x) - betaln(a, b)
            return total

        res = minimize(nll, [self.m0, self.m1, math.log(self.phi)], method="Nelder-Mead",
                       options={"maxiter": 2000, "xatol": 1e-4, "fatol": 1e-4})
        self.m0, self.m1, self.phi = float(res.x[0]), float(res.x[1]), float(math.exp(res.x[2]))
        return self

    def to_dict(self):
        return {"m0": self.m0, "m1": self.m1, "phi": self.phi, "death_frac": self.death_frac}

    @classmethod
    def from_dict(cls, d):
        return cls(d["m0"], d["m1"], d["phi"], d.get("death_frac", 0.05))


# ---------------------------------------------------------------------------
FEATURE_NAMES = ["bias", "soul_share", "strength_diff", "alive_diff", "struct_diff", "lane_push",
                 "soul_share_x_t", "struct_diff_x_t", "lane_push_x_t"]


def heuristic_features(state, gmap, chars, cfg) -> np.ndarray:
    """Features from Archmother's point of view. Swap this function to change what H sees."""
    t = state.t
    s_am, s_hk = state.team_souls(0), state.team_souls(1)
    share = (s_am - s_hk) / max(s_am + s_hk, 1.0)
    mean = state.mean_souls()
    stren = [0.0, 0.0]
    alive = [0, 0]
    for p in state.players:
        if not p.dead:
            stren[p.team] += strength(p, t, mean, chars) + 0.5 * p.hp
            alive[p.team] += 1
    struct = [0.0, 0.0]
    total = [0.0, 0.0]
    for node, hps in state.struct_hp.items():
        team = gmap.info[node]["team"]
        struct[team] += sum(hps)
        total[team] += _full_hp(gmap, cfg, node)
    struct_diff = struct[0] / max(total[0], 1) - struct[1] / max(total[1], 1)
    push = 0.0
    for ln in state.lanes:
        center = (len(gmap.lanes[ln.name]) - 1) / 2
        push += (ln.front - center) / center + 0.1 * ln.delta
    # the *_x_t terms let the weight of a feature change with game time (early vs late game)
    return np.array([1.0, share, stren[0] - stren[1], alive[0] - alive[1], struct_diff, push,
                     share * t / 10.0, struct_diff * t / 10.0, push * t / 10.0])


def _full_hp(gmap, cfg, node):
    s = gmap.structure(node)
    if s == "end":
        return sum(cfg.structure_hp[ph] for ph in cfg.end_phases)
    return cfg.structure_hp[s]


class Heuristic:
    """H(state) = sigmoid(gamma . features), the static evaluation (Stockfish's "eval").

    Symmetric by construction: every feature is an Archmother-minus-Hidden-King difference and the
    bias is fixed at 0, so mirrored positions get mirrored values and an even position is 50%.
    Early-game ramp: H is pulled toward 50% before `early_ramp_min` minutes, because games are close
    to a coin flip early on: H_used = 0.5 + (H - 0.5) * min(1, t / early_ramp_min). Set 0 to disable.
    Bounds [H - delta(t), H + delta(t)]."""

    def __init__(self, gamma=None, delta_edges=(0, 10, 20, 30, 1e9), delta_vals=(0.2, 0.2, 0.2, 0.2),
                 early_ramp_min=5.0):
        # defaults for 6v6 (strength and alive counts are summed over 6 players per team); training refits
        g = list(gamma) if gamma is not None else [0.0, 6.0, 0.125, 0.125, 4.0, 0.4, 0.1, 0.0, 0.0]
        g = g + [0.0] * (len(FEATURE_NAMES) - len(g))       # older params files have fewer features
        self.gamma = np.array(g, float)
        self.gamma[0] = 0.0
        self.delta_edges = list(delta_edges)
        self.delta_vals = list(delta_vals)
        self.early_ramp_min = early_ramp_min
        self.features = heuristic_features

    def ramp(self, p: float, t: float) -> float:
        if self.early_ramp_min <= 0:
            return p
        return 0.5 + (p - 0.5) * min(1.0, t / self.early_ramp_min)

    def delta(self, t: float) -> float:
        for i in range(len(self.delta_vals)):
            if self.delta_edges[i] <= t < self.delta_edges[i + 1]:
                return self.delta_vals[i]
        return self.delta_vals[-1]

    def predict_f(self, f) -> float:
        z = 0.0
        for g, x in zip(self.gamma, f):        # left-to-right, same as the Rust core
            z += float(g) * float(x)
        return float(sigmoid(z))

    def value(self, state, gmap, chars, cfg):
        p = self.ramp(self.predict_f(self.features(state, gmap, chars, cfg)), state.t)
        d = self.delta(state.t)
        return p, max(p - d, 0.0), min(p + d, 1.0)

    def fit(self, X, y, w, t, X_cal=None, y_cal=None, t_cal=None, n_boot=20, seed=0, l2=1e-2):
        """X, y, w, t: training rows. *_cal: held-out rows used to measure the error band."""
        X, y, w, t = map(np.asarray, (X, y, w, t))
        # bias column dropped from the fit: gamma[0] stays 0 so the eval stays symmetric
        g = fit_logistic(X[:, 1:], y, w, l2=l2, init=self.gamma[1:])
        self.gamma = np.concatenate([[0.0], g])
        if X_cal is None:
            X_cal, y_cal, t_cal = X, y, t
        X_cal, y_cal, t_cal = map(np.asarray, (X_cal, y_cal, t_cal))
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(y), len(y))
            g = fit_logistic(X[idx][:, 1:], y[idx], w[idx], l2=l2, init=self.gamma[1:], iters=30)
            boots.append([self.ramp(v, tt) for v, tt in zip(sigmoid(X_cal[:, 1:] @ g), t_cal)])
        boots = np.array(boots)
        p_cal = np.array([self.ramp(v, tt) for v, tt in zip(sigmoid(X_cal @ self.gamma), t_cal)])
        vals = []
        for i in range(len(self.delta_edges) - 1):
            m = (t_cal >= self.delta_edges[i]) & (t_cal < self.delta_edges[i + 1])
            if m.sum() < 5:
                vals.append(0.25)
                continue
            gap = abs(float(y_cal[m].mean() - p_cal[m].mean()))
            spread = float(boots[:, m].std(axis=0).mean())
            rmse = float(np.sqrt(np.mean((y_cal[m] - p_cal[m]) ** 2)))
            # band = calibration gap + parameter uncertainty + a share of per-game noise
            vals.append(clip(gap + 1.96 * spread + 0.25 * rmse, 0.02, 0.5))
        self.delta_vals = vals
        return self

    def to_dict(self):
        return {"gamma": self.gamma.tolist(), "delta_edges": self.delta_edges, "delta_vals": self.delta_vals,
                "early_ramp_min": self.early_ramp_min, "feature_names": FEATURE_NAMES}

    @classmethod
    def from_dict(cls, d):
        return cls(d["gamma"], d["delta_edges"], d["delta_vals"], d.get("early_ramp_min", 5.0))
