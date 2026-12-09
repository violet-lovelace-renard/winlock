//! Port of models.py: character win curves, strength, fight model, loss (Beta) model, heuristic H.

use crate::config::{clip, Config};
use crate::json::py_sum;
use crate::json::Json;
use crate::map::GameMap;
use crate::state::{GameState, Player};
use crate::util::{fxmap, FxMap};
use std::cell::RefCell;
use std::collections::HashMap;

static TABLE_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

thread_local! {
    static LOGIT_MEMO: RefCell<FxMap<(u64, u64, u64), f64>> = RefCell::new(fxmap());
    static LOSS_MEMO: RefCell<FxMap<(u8, u64, u64, u64, u64, u64, u64), f64>> = RefCell::new(fxmap());
}

/// Cache for LossModel results, keyed by the exact bits of the inputs and the model parameters.
fn memo(kind: u8, m: &LossModel, h: f64, t: f64, f: impl FnOnce() -> f64) -> f64 {
    let k = (kind, h.to_bits(), t.to_bits(), m.m0.to_bits(), m.m1.to_bits(), m.phi.to_bits(), m.death_frac.to_bits());
    if let Some(v) = LOSS_MEMO.with(|c| c.borrow().get(&k).copied()) {
        return v;
    }
    let v = f();
    LOSS_MEMO.with(|c| {
        let mut c = c.borrow_mut();
        if c.len() > 1_000_000 {
            c.clear();
        }
        c.insert(k, v);
    });
    v
}


pub fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

pub fn logit(p: f64) -> f64 {
    let p = clip(p, 1e-6, 1.0 - 1e-6);
    (p / (1.0 - p)).ln()
}

/// Python's CharacterTable.norm: lowercase, keep [a-z0-9].
pub fn norm(name: &str) -> String {
    name.to_lowercase().chars().filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit()).collect()
}

// ------------------------------------------------------------------ incomplete beta
/// ln Gamma(x), Lanczos approximation (g = 7, 9 terms). Pure Rust, so every OS gives the same digits,
/// and identical to models.ln_gamma in the Python package.
fn ln_gamma(x: f64) -> f64 {
    const P: [f64; 9] = [
        0.999_999_999_999_809_93,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_13,
        -176.615_029_162_140_59,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_571_6e-6,
        1.505_632_735_149_311_6e-7,
    ];
    if x < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * x).sin().abs()).ln() - ln_gamma(1.0 - x);
    }
    let x = x - 1.0;
    let mut a = P[0];
    let t = x + 7.5;
    for (i, c) in P.iter().enumerate().skip(1) {
        a += c / (x + i as f64);
    }
    0.5 * (2.0 * std::f64::consts::PI).ln() + (x + 0.5) * t.ln() - t + a.ln()
}

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const FPMIN: f64 = 1e-300;
    const EPS: f64 = 1e-16;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..10_000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

/// Regularised incomplete beta I_x(a, b) (scipy.special.betainc).
pub fn betainc(a: f64, b: f64, x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let lbt = ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln();
    let bt = lbt.exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    }
}

// ------------------------------------------------------------------ characters
#[derive(Clone, Debug)]
pub struct CharacterTable {
    pub uid: u64, // unique per loaded table, keys the logit memo
    pub logit_mode: bool,
    pub lines: Vec<(f64, f64)>,
    pub curves: Vec<Option<Vec<f64>>>,
    pub curve_times: Vec<f64>,
    pub keys: HashMap<String, usize>,
    pub names: Vec<String>,
    pub pick_weights: Vec<f64>,
}

impl CharacterTable {
    /// `d` = Python CharacterTable.to_dict() plus "names" and "pick_weights".
    pub fn from_json(d: &Json) -> Result<CharacterTable, String> {
        let logit_mode = d.get("mode").and_then(|m| m.str().ok()).unwrap_or("linear") == "logit";
        let mut lines = Vec::new();
        let mut keys = HashMap::new();
        let mut key_order = Vec::new();
        for (k, v) in d.req("table")?.obj()? {
            let ab = v.f64_vec()?;
            keys.insert(k.clone(), lines.len());
            key_order.push(k.clone());
            lines.push((ab[0], ab[1]));
        }
        let mut curves = vec![None; lines.len()];
        if let Some(Json::Obj(cs)) = d.get("curves") {
            for (k, v) in cs {
                if let Some(&i) = keys.get(k) {
                    curves[i] = Some(v.f64_vec()?);
                }
            }
        }
        let curve_times = match d.get("curve_times") {
            Some(Json::Arr(_)) => d.req("curve_times")?.f64_vec()?,
            _ => Vec::new(),
        };
        let names = match d.get("names") {
            Some(Json::Arr(a)) => a.iter().map(|x| x.str().map(|s| s.to_string())).collect::<Result<Vec<_>, _>>()?,
            _ => key_order.clone(),
        };
        let pick_weights = match d.get("pick_weights") {
            Some(Json::Arr(_)) => d.req("pick_weights")?.f64_vec()?,
            _ => vec![1.0; names.len()],
        };
        let uid = TABLE_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(CharacterTable { uid, logit_mode, lines, curves, curve_times, keys, names, pick_weights })
    }

    /// Row for a hero name, following Python's _key (aliases are resolved on the Python side
    /// for data; drafted names are table names, so the normalised name is enough here).
    pub fn lookup(&self, name: &str) -> Option<usize> {
        let k = norm(name);
        if let Some(&i) = self.keys.get(&k) {
            return Some(i);
        }
        if let Some(rest) = k.strip_prefix("the") {
            return self.keys.get(rest).copied();
        }
        None
    }

    /// logit(win_prob(idx, t)), memoised per thread (pure function of the table, hero and time).
    pub fn logit_wp(&self, idx: Option<usize>, t: f64) -> f64 {
        let k = (self.uid, idx.map_or(u64::MAX, |i| i as u64), t.to_bits());
        if let Some(v) = LOGIT_MEMO.with(|c| c.borrow().get(&k).copied()) {
            return v;
        }
        let v = logit(self.win_prob(idx, t));
        LOGIT_MEMO.with(|c| {
            let mut c = c.borrow_mut();
            if c.len() > 200_000 {
                c.clear();
            }
            c.insert(k, v);
        });
        v
    }

    pub fn win_prob(&self, idx: Option<usize>, t: f64) -> f64 {
        let i = match idx {
            None => return 0.5,
            Some(i) => i,
        };
        let ts = &self.curve_times;
        let p = match &self.curves[i] {
            Some(curve) if !curve.is_empty() && !ts.is_empty() && ts[0] <= t && t <= ts[ts.len() - 1] => {
                let right = ts.partition_point(|&x| x <= t); // searchsorted(side="right")
                let j = (right as i64 - 1).min(ts.len() as i64 - 2) as usize;
                let frac = (t - ts[j]) / (ts[j + 1] - ts[j]);
                curve[j] + frac * (curve[j + 1] - curve[j])
            }
            _ => {
                let (a, b) = self.lines[i];
                if self.logit_mode {
                    sigmoid(a + b * t)
                } else {
                    a + b * t
                }
            }
        };
        clip(p, 0.02, 0.98)
    }
}

pub fn strength(p: &Player, t: f64, mean_souls: f64, chars: &CharacterTable) -> f64 {
    chars.logit_wp(p.hero_idx.map(|x| x as usize), t) + ((p.souls + 200.0) / (mean_souls + 200.0)).ln()
}

#[inline]
pub fn hp_of(p: &Player) -> f64 {
    if p.dead {
        1.0
    } else {
        p.hp
    }
}

// ------------------------------------------------------------------ fight model
#[derive(Clone, Debug)]
pub struct FightModel {
    pub theta: [f64; 4],
    pub kappa: [f64; 2],
    pub dive_base: f64,
}

impl FightModel {
    pub fn from_json(d: &Json) -> Result<FightModel, String> {
        let th = d.req("theta")?.f64_vec()?;
        let ka = d.req("kappa")?.f64_vec()?;
        Ok(FightModel { theta: [th[0], th[1], th[2], th[3]], kappa: [ka[0], ka[1]], dive_base: d.f64_or("dive_base", 0.30) })
    }

    /// Sides are player indices into `s.players`.
    pub fn features(&self, s: &GameState, a: &[usize], b: &[usize], t: f64, mean: f64, chars: &CharacterTable) -> [f64; 4] {
        let ps = &s.players;
        let sa = py_sum(a.iter().map(|&i| strength(&ps[i], t, mean, chars)));
        let sb = py_sum(b.iter().map(|&i| strength(&ps[i], t, mean, chars)));
        let ha = py_sum(a.iter().map(|&i| hp_of(&ps[i])));
        let hb = py_sum(b.iter().map(|&i| hp_of(&ps[i])));
        [1.0, sa - sb, a.len() as f64 - b.len() as f64, ha - hb]
    }

    pub fn p_power_f(&self, f: &[f64; 4]) -> f64 {
        let mut z = 0.0;
        for i in 0..4 {
            z += self.theta[i] * f[i];
        }
        sigmoid(z)
    }

    pub fn p_tower(&self, pp_att: f64) -> f64 {
        sigmoid(self.kappa[0] + logit(self.dive_base) + self.kappa[1] * logit(pp_att))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn p_win(&self, s: &GameState, a: &[usize], b: &[usize], t: f64, mean: f64, chars: &CharacterTable, tower_owner: Option<usize>) -> f64 {
        let f = self.features(s, a, b, t, mean, chars);
        let pp = self.p_power_f(&f);
        match tower_owner {
            None => pp,
            Some(owner) => {
                let a_attacks = s.players[a[0]].team() != owner;
                let pp_att = if a_attacks { pp } else { 1.0 - pp };
                let p_att = self.p_tower(pp_att);
                if a_attacks {
                    p_att
                } else {
                    1.0 - p_att
                }
            }
        }
    }
}

// ------------------------------------------------------------------ loss model
#[derive(Clone, Debug)]
pub struct LossModel {
    pub m0: f64,
    pub m1: f64,
    pub phi: f64,
    pub death_frac: f64,
}

impl LossModel {
    pub fn from_json(d: &Json) -> Result<LossModel, String> {
        Ok(LossModel {
            m0: d.req("m0")?.f64()?,
            m1: d.req("m1")?.f64()?,
            phi: d.req("phi")?.f64()?,
            death_frac: d.f64_or("death_frac", 0.05),
        })
    }
    pub fn ab(&self, t: f64) -> (f64, f64) {
        let mu = sigmoid(self.m0 + self.m1 * t);
        (mu * self.phi, (1.0 - mu) * self.phi)
    }
    /// Memoised (pure function of h, t and the fixed parameters).
    pub fn p_die(&self, h: f64, t: f64) -> f64 {
        memo(0, self, h, t, || self.p_die_raw(h, t))
    }

    pub fn survive_hp(&self, h: f64, t: f64) -> f64 {
        memo(1, self, h, t, || self.survive_hp_raw(h, t))
    }

    fn p_die_raw(&self, h: f64, t: f64) -> f64 {
        let c = h - self.death_frac;
        if c <= 0.0 {
            return 1.0;
        }
        let (a, b) = self.ab(t);
        1.0 - betainc(a, b, c.min(1.0))
    }
    fn survive_hp_raw(&self, h: f64, t: f64) -> f64 {
        let c = (h - self.death_frac).min(1.0);
        if c <= 0.0 {
            return self.death_frac;
        }
        let (a, b) = self.ab(t);
        let ic = betainc(a, b, c);
        if ic < 1e-12 {
            return self.death_frac;
        }
        let mean_x = a / (a + b) * betainc(a + 1.0, b, c) / ic;
        (h - mean_x).max(self.death_frac)
    }
}

// ------------------------------------------------------------------ heuristic
#[derive(Clone, Debug)]
pub struct Heuristic {
    pub gamma: Vec<f64>,
    pub delta_edges: Vec<f64>,
    pub delta_vals: Vec<f64>,
    pub early_ramp_min: f64,
}

pub fn full_hp(gmap: &GameMap, cfg: &Config, node: usize) -> f64 {
    match gmap.structure(node) {
        Some(crate::map::StructKind::End) => py_sum(cfg.end_phases.iter().map(|&ph| cfg.structure_hp[ph])),
        Some(crate::map::StructKind::Phase(st)) => cfg.structure_hp[*st],
        None => 0.0,
    }
}

impl Heuristic {
    pub fn from_json(d: &Json) -> Result<Heuristic, String> {
        Ok(Heuristic {
            gamma: d.req("gamma")?.f64_vec()?,
            delta_edges: d.req("delta_edges")?.f64_vec()?,
            delta_vals: d.req("delta_vals")?.f64_vec()?,
            early_ramp_min: d.f64_or("early_ramp_min", 5.0),
        })
    }

    pub fn features(&self, s: &GameState, gmap: &GameMap, chars: &CharacterTable, cfg: &Config) -> [f64; 9] {
        let t = s.t;
        let s_am = s.team_souls(0);
        let s_hk = s.team_souls(1);
        let share = (s_am - s_hk) / (s_am + s_hk).max(1.0);
        let mean = s.mean_souls();
        let mut stren = [0.0f64; 2];
        let mut alive = [0i64; 2];
        for p in s.players.iter() {
            if !p.dead {
                stren[p.team()] += strength(p, t, mean, chars) + 0.5 * p.hp;
                alive[p.team()] += 1;
            }
        }
        let mut st = [0.0f64; 2];
        let mut total = [0.0f64; 2];
        for &node in &s.layout.order {
            let team = gmap.info[node].team.unwrap();
            st[team] += py_sum(s.hp_node(node).iter().copied());
            total[team] += full_hp(gmap, cfg, node);
        }
        let struct_diff = st[0] / total[0].max(1.0) - st[1] / total[1].max(1.0);
        let mut push = 0.0;
        for ln in s.lanes.iter() {
            let center = (gmap.lanes[ln.lane].path.len() as f64 - 1.0) / 2.0;
            push += (ln.front as f64 - center) / center + 0.1 * ln.delta;
        }
        // same order as Python's FEATURE_NAMES; the *_x_t terms let weights change with game time
        [1.0, share, stren[0] - stren[1], (alive[0] - alive[1]) as f64, struct_diff, push, share * t / 10.0,
         struct_diff * t / 10.0, push * t / 10.0]
    }

    pub fn ramp(&self, p: f64, t: f64) -> f64 {
        if self.early_ramp_min <= 0.0 {
            return p;
        }
        0.5 + (p - 0.5) * (t / self.early_ramp_min).min(1.0)
    }

    pub fn delta(&self, t: f64) -> f64 {
        for i in 0..self.delta_vals.len() {
            if self.delta_edges[i] <= t && t < self.delta_edges[i + 1] {
                return self.delta_vals[i];
            }
        }
        *self.delta_vals.last().unwrap()
    }

    pub fn value(&self, s: &GameState, gmap: &GameMap, chars: &CharacterTable, cfg: &Config) -> (f64, f64, f64) {
        let f = self.features(s, gmap, chars, cfg);
        let mut z = 0.0;
        for i in 0..f.len().min(self.gamma.len()) {
            z += self.gamma[i] * f[i];
        }
        let p = self.ramp(sigmoid(z), s.t);
        let d = self.delta(s.t);
        (p, (p - d).max(0.0), (p + d).min(1.0))
    }
}
