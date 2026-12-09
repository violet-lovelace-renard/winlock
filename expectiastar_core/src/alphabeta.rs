//! Port of alphabeta.py: depth-first alpha-beta with null-window tests, Star1 at chance nodes,
//! persistent transposition table, one decision per player, killers/history/late move reductions.
//!
//! Two modes:
//!   exact = true   positions are identified by their full key (interned) and the transposition
//!                  table is a hash map cleared when full, exactly like Python. Bit-identical results.
//!   exact = false  (default, faster) positions are identified by a 128-bit hash computed once per
//!                  position, and the transposition table is a fixed-size, 2-way bucketed table
//!                  with depth-preferred replacement (as in Stockfish). Results are very close to
//!                  Python's; they can differ slightly because some table entries are overwritten.
//! In both modes tick results are cached (transition table): searching the same position with the
//! same joint move again reuses the outcomes instead of simulating the tick again. That cache is
//! exact (it returns what the simulation would) and is bounded by `cache_mb`.

use crate::json::{obj, py_round, py_sum, Json};
use crate::map::{AM, HK};
use crate::rules::{Action, Bundle, Kind, Moves};
use crate::state::{GameState, Key, MAXP};
use crate::util::{fxmap, FxMap, InlineVec, Interner};
use std::rc::Rc;
use std::time::Instant;

const NULL: f64 = 1e-7;
pub struct Stop;

#[derive(Clone, Debug)]
pub struct AbParams {
    pub horizon: i64,
    pub time_limit: Option<f64>,
    pub max_nodes: u64,
    pub tol: f64,
    pub interval: bool,
    pub interval_tol: f64,
    pub quiescence: i64,
    pub lmr: bool,
    pub lmr_full_moves: usize,
    pub star_global: bool,
    pub history_weight: f64,
    pub tt_max: usize,
    pub exact: bool,
    pub tt_mb: f64,
    pub cache_mb: f64,
}

impl AbParams {
    pub fn from_json(j: &Json) -> AbParams {
        AbParams {
            horizon: j.i64_or("horizon", 6),
            time_limit: match j.get("time_limit") {
                None | Some(Json::Null) => None,
                Some(v) => v.f64().ok(),
            },
            max_nodes: j.i64_or("max_nodes", 200_000) as u64,
            tol: j.f64_or("tol", 0.01),
            interval: j.bool_or("interval", true),
            interval_tol: j.f64_or("interval_tol", 0.03),
            quiescence: j.i64_or("quiescence", 2),
            lmr: j.bool_or("lmr", true),
            lmr_full_moves: j.i64_or("lmr_full_moves", 1) as usize,
            star_global: j.get("star_bounds").and_then(|s| s.str().ok()) == Some("global"),
            history_weight: j.f64_or("history_weight", 50.0),
            tt_max: j.i64_or("tt_max", 2_000_000) as usize,
            exact: j.bool_or("exact", false),
            tt_mb: j.f64_or("tt_mb", 64.0),
            cache_mb: j.f64_or("cache_mb", 0.0),
        }
    }
}

type Acts = InlineVec<Action, 32>; // max_actions_per_player is at most 32
const KINDS: usize = 7;

// ---------------------------------------------------------------------- transposition tables
#[derive(Clone, Copy, Default)]
struct Slot {
    key: u128,
    mode: u8,
    used: bool,
    depth: i32,
    lo: f64,
    hi: f64,
}

/// Fixed-size, 2-way bucketed table (fast mode). A new entry takes the slot holding the same
/// position, else an empty slot, else the shallower of the two.
struct FastTT {
    slots: Vec<Slot>,
    mask: usize, // number of buckets - 1
}

impl FastTT {
    /// Sized for the search: about 4 slots per node of budget, capped at `mb` megabytes.
    fn new(mb: f64, max_nodes: u64) -> FastTT {
        let bytes = (mb.max(1.0) * 1024.0 * 1024.0) as usize;
        let cap_buckets = (bytes / (2 * std::mem::size_of::<Slot>())).next_power_of_two() / 2;
        let want_buckets = ((max_nodes as usize).saturating_mul(2)).next_power_of_two();
        let n_buckets = cap_buckets.min(want_buckets).max(1024);
        FastTT { slots: vec![Slot::default(); n_buckets * 2], mask: n_buckets - 1 }
    }
    #[inline]
    fn bucket(&self, key: u128, mode: u8) -> usize {
        (((key as u64) ^ ((key >> 64) as u64).rotate_left(7) ^ (mode as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) as usize & self.mask) * 2
    }
    #[inline]
    fn get(&self, key: u128, mode: u8) -> Option<(i64, f64, f64)> {
        let b = self.bucket(key, mode);
        for s in &self.slots[b..b + 2] {
            if s.used && s.key == key && s.mode == mode {
                return Some((s.depth as i64, s.lo, s.hi));
            }
        }
        None
    }
    #[inline]
    fn put(&mut self, key: u128, mode: u8, depth: i64, lo: f64, hi: f64) {
        let b = self.bucket(key, mode);
        let new = Slot { key, mode, used: true, depth: depth as i32, lo, hi };
        for i in b..b + 2 {
            if !self.slots[i].used || (self.slots[i].key == key && self.slots[i].mode == mode) {
                self.slots[i] = new;
                return;
            }
        }
        let i = if self.slots[b].depth <= self.slots[b + 1].depth { b } else { b + 1 };
        self.slots[i] = new;
    }
    fn clear(&mut self) {
        for s in self.slots.iter_mut() {
            s.used = false;
        }
    }
}

enum TT {
    Exact(FxMap<(u128, u8), (i64, f64, f64)>, usize),
    Fast(FastTT),
}

impl TT {
    #[inline]
    fn get(&self, key: u128, mode: u8) -> Option<(i64, f64, f64)> {
        match self {
            TT::Exact(m, _) => m.get(&(key, mode)).copied(),
            TT::Fast(t) => t.get(key, mode),
        }
    }
    #[inline]
    fn put(&mut self, key: u128, mode: u8, depth: i64, lo: f64, hi: f64) {
        match self {
            TT::Exact(m, max) => {
                if m.len() >= *max {
                    m.clear(); // Python: dict cleared when full
                }
                m.insert((key, mode), (depth, lo, hi));
            }
            TT::Fast(t) => t.put(key, mode, depth, lo, hi),
        }
    }
    fn clear(&mut self) {
        match self {
            TT::Exact(m, _) => m.clear(),
            TT::Fast(t) => t.clear(),
        }
    }
}

// ---------------------------------------------------------------------- transition cache
struct Kids {
    single: bool,                   // the tick had one outcome (no fight)
    v: Vec<(f64, GameState, u128)>, // (probability, next state, its id), most likely first
}

#[inline]
fn enc_moves(moves: &[Option<Action>]) -> [u32; MAXP] {
    let mut e = [0u32; MAXP];
    for (i, m) in moves.iter().enumerate() {
        if let Some(a) = m {
            e[i] = (1 << 31) | ((a.kind as u32) << 24) | ((a.dest as u32 & 0xFFF) << 12) | (a.hops as u32 & 0xFFF);
        }
    }
    e
}

pub struct AlphaBeta<'a> {
    b: &'a Bundle,
    p: AbParams,
    keys: Interner,
    kbuf: Box<Key>,
    tt: TT,
    trans: FxMap<(u128, [u32; MAXP]), Rc<Kids>>,
    trans_states: usize,
    trans_cap: usize,
    best: FxMap<(u128, usize), Action>,
    killers: Vec<[Option<Action>; 2]>, // index ply * MAXP + pid
    history: Vec<f64>,                 // index (pid * KINDS + kind) * n_nodes + dest; missing = 0, as in Python
    leaf_cache: FxMap<u128, (f64, f64, f64)>,
    act_cache: FxMap<(u128, usize), Rc<[(f64, Action)]>>,
    pub nodes: u64,
    fresh: bool, // tables are still empty (skip clearing them)
    pub stat_hit: u64,
    pub stat_miss: u64,
    deadline: Option<Instant>,
    node_cap: u64,
}

#[inline]
fn mode_pick(v: (f64, f64, f64), mode: u8) -> f64 {
    match mode {
        0 => v.0,
        1 => v.1,
        _ => v.2,
    }
}

impl<'a> AlphaBeta<'a> {
    pub fn new(b: &'a Bundle, p: AbParams) -> Self {
        let cap = p.max_nodes;
        let tt = if p.exact { TT::Exact(fxmap(), p.tt_max) } else { TT::Fast(FastTT::new(p.tt_mb, p.max_nodes)) };
        let per_state = std::mem::size_of::<GameState>() + 32;
        let trans_cap = ((p.cache_mb.max(0.0) * 1024.0 * 1024.0) as usize) / per_state;
        AlphaBeta {
            b,
            keys: Interner::new(),
            kbuf: Box::new(Key::new()),
            tt,
            trans: fxmap(),
            trans_states: 0,
            trans_cap,
            best: fxmap(),
            killers: Vec::new(),
            history: vec![0.0; MAXP * KINDS * b.gmap.info.len()],
            leaf_cache: fxmap(),
            act_cache: fxmap(),
            nodes: 0,
            fresh: true,
            stat_hit: 0,
            stat_miss: 0,
            deadline: None,
            node_cap: cap,
            p,
        }
    }

    fn reset(&mut self) {
        if !self.fresh {
            self.tt.clear();
        }
        self.fresh = false;
        self.keys = Interner::new();
        self.trans.clear();
        self.trans_states = 0;
        self.best.clear();
        self.killers.clear();
        for v in self.history.iter_mut() {
            *v = 0.0;
        }
        self.leaf_cache.clear();
        self.act_cache.clear();
        self.nodes = 0;
        self.deadline = None;
        self.node_cap = self.p.max_nodes;
    }

    /// Position id: interned full key (exact mode) or the state's 128-bit hash (fast mode).
    #[inline]
    fn id(&mut self, s: &GameState) -> u128 {
        if self.p.exact {
            s.key_into(&mut self.kbuf);
            self.keys.id(&self.kbuf) as u128
        } else {
            s.h
        }
    }

    #[inline]
    fn tick(&mut self) -> Result<(), Stop> {
        self.nodes += 1;
        if self.nodes >= self.node_cap {
            return Err(Stop);
        }
        if let Some(d) = self.deadline {
            if (self.nodes & 127) == 0 && Instant::now() > d {
                return Err(Stop);
            }
        }
        Ok(())
    }

    fn leaf_triple(&mut self, s: &GameState, id: u128) -> (f64, f64, f64) {
        if let Some(v) = self.leaf_cache.get(&id) {
            return *v;
        }
        let v = self.b.leaf(s);
        self.leaf_cache.insert(id, v);
        v
    }

    fn child_bounds(&mut self, s: &GameState, id: u128) -> (f64, f64) {
        if let Some(tv) = self.b.terminal_value(s) {
            return (tv, tv);
        }
        if self.p.star_global {
            return (0.0, 1.0);
        }
        let (_, lo, hi) = self.leaf_triple(s, id);
        (lo, hi)
    }

    fn order(s: &GameState) -> InlineVec<usize, MAXP> {
        let first = if s.tick % 2 == 0 { AM } else { HK };
        let mut v: InlineVec<usize, MAXP> = (0..s.players.len()).collect();
        v.sort_by_key(|&i| ((s.players[i].team() != first) as u8, s.players[i].pid()));
        v
    }

    fn actions(&mut self, s: &GameState, id: u128, i: usize) -> Rc<[(f64, Action)]> {
        let ck = (id, s.players[i].pid());
        if let Some(a) = self.act_cache.get(&ck) {
            return a.clone();
        }
        let a: Rc<[(f64, Action)]> = self.b.player_actions(s, i).into();
        self.act_cache.insert(ck, a.clone());
        a
    }

    #[inline]
    fn hist_ix(&self, pid: usize, a: &Action) -> usize {
        (pid * KINDS + a.kind as usize) * self.b.gmap.info.len() + a.dest
    }

    #[inline]
    fn killers_at(&self, ply: i64, pid: usize) -> [Option<Action>; 2] {
        let k = ply as usize * MAXP + pid;
        if k < self.killers.len() {
            self.killers[k]
        } else {
            [None, None]
        }
    }

    fn ordered_actions(&mut self, s: &GameState, id: u128, i: usize, moves: &[Option<Action>], ply: i64) -> Acts {
        let opts = self.actions(s, id, i);
        if opts.len() == 1 {
            let mut v = Acts::new();
            v.push(opts[0].1);
            return v;
        }
        let team = s.players[i].team();
        let pid = s.players[i].pid();
        let tt_best = self.best.get(&(id, pid)).copied();
        let killers = self.killers_at(ply, pid);
        let mut mates_farm: InlineVec<usize, MAXP> = InlineVec::new();
        for (j, m) in moves.iter().enumerate() {
            if let Some(x) = m {
                if x.kind == Kind::Farm && s.players[j].team() == team {
                    mates_farm.push(x.dest);
                }
            }
        }
        let mut scored: InlineVec<(f64, Action), 32> = InlineVec::new();
        for &(sc, a) in opts.iter() {
            let mut sc = sc;
            if a.kind == Kind::Farm && mates_farm.contains(&a.dest) {
                sc *= 0.5;
            }
            let mut pri = sc + self.p.history_weight * self.history[self.hist_ix(pid, &a)];
            if killers.contains(&Some(a)) {
                pri += 1e6;
            }
            if Some(a) == tt_best {
                pri += 1e9;
            }
            scored.push((pri, a));
        }
        scored.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
        scored.iter().map(|&(_, a)| a).collect()
    }

    fn record_cutoff(&mut self, ply: i64, pid: usize, a: Action, depth: i64) {
        let k = ply as usize * MAXP + pid;
        if k >= self.killers.len() {
            self.killers.resize(k + 1, [None, None]);
        }
        let ks = &mut self.killers[k];
        if !ks.contains(&Some(a)) {
            ks[1] = ks[0];
            ks[0] = Some(a);
        }
        let h = self.hist_ix(pid, &a);
        self.history[h] += (depth * depth) as f64;
    }

    /// Outcomes of one tick for (position, joint move), from the transition cache if possible.
    fn transition(&mut self, s: &GameState, id: u128, moves: &[Option<Action>]) -> Rc<Kids> {
        let ck = (id, enc_moves(moves));
        if let Some(k) = self.trans.get(&ck) {
            self.stat_hit += 1;
            return k.clone();
        }
        self.stat_miss += 1;
        let pl = self.b.plan(s, moves);
        let mut outs = self.b.outcomes(s, &pl, None);
        let single = outs.len() == 1;
        if !single {
            outs.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap_or(std::cmp::Ordering::Equal));
        }
        let mut v = Vec::with_capacity(outs.len());
        for (p, o) in &outs {
            let ns = self.b.apply(s, &pl, o);
            let k = self.id(&ns);
            v.push((*p, ns, k));
        }
        let kids = Rc::new(Kids { single, v });
        if self.trans_cap > 0 {
            if self.trans_states + kids.v.len() > self.trans_cap {
                self.trans.clear();
                self.trans_states = 0;
            }
            self.trans_states += kids.v.len();
            self.trans.insert(ck, kids.clone());
        }
        kids
    }

    // ------------------------------------------------------------------ search
    #[allow(clippy::too_many_arguments)]
    pub fn search_tick(&mut self, s: &GameState, id: u128, d: i64, alpha: f64, beta: f64, mode: u8, ext: i64, ply: i64) -> Result<f64, Stop> {
        self.tick()?;
        if let Some(tv) = self.b.terminal_value(s) {
            return Ok(tv);
        }
        let (mut d, mut ext) = (d, ext);
        if d <= 0 {
            if ext < self.p.quiescence && s.unstable(self.b.gmap.info.len()) {
                d = 1;
                ext += 1;
            } else {
                let v = self.leaf_triple(s, id);
                return Ok(mode_pick(v, mode));
            }
        }
        let (mut alpha, mut beta) = (alpha, beta);
        let e = self.tt.get(id, mode);
        if let Some((ed, lo, hi)) = e {
            if ed >= d {
                if lo >= beta {
                    return Ok(lo);
                }
                if hi <= alpha {
                    return Ok(hi);
                }
                alpha = alpha.max(lo);
                beta = beta.min(hi);
            }
        }
        let (a0, b0) = (alpha, beta);
        let order = Self::order(s);
        let mut moves: Moves = InlineVec::filled(s.players.len(), None);
        let v = self.search_player(s, id, d, alpha, beta, mode, ext, ply, &order, 0, &mut moves, 0)?;
        let (mut lo, mut hi) = match e {
            Some((ed, l, h)) if ed == d => (l, h),
            _ => (0.0, 1.0),
        };
        if v <= a0 {
            hi = hi.min(v);
        } else if v >= b0 {
            lo = lo.max(v);
        } else {
            lo = v;
            hi = v;
        }
        if lo > hi {
            lo = v;
            hi = v;
        }
        self.tt.put(id, mode, d, lo, hi);
        Ok(v)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_player(&mut self, s: &GameState, id: u128, d: i64, alpha: f64, beta: f64, mode: u8, ext: i64, ply: i64,
                     order: &[usize], i: usize, moves: &mut Moves, red: i64) -> Result<f64, Stop> {
        if i == order.len() {
            return self.search_chance(s, id, d, alpha, beta, mode, ext, ply, moves, red);
        }
        let pi = order[i];
        let acts = self.ordered_actions(s, id, pi, moves, ply);
        if acts.len() == 1 {
            moves[pi] = Some(acts[0]);
            let v = self.search_player(s, id, d, alpha, beta, mode, ext, ply, order, i + 1, moves, red);
            moves[pi] = None;
            return v;
        }
        let maxing = s.players[pi].team() == AM;
        let pid = s.players[pi].pid();
        let (mut alpha, mut beta) = (alpha, beta);
        let mut best = if maxing { f64::NEG_INFINITY } else { f64::INFINITY };
        let mut best_a: Option<Action> = None;
        let killers = self.killers_at(ply, pid);
        for (idx, &a) in acts.iter().enumerate() {
            moves[pi] = Some(a);
            let mut r = 0;
            if self.p.lmr && idx >= self.p.lmr_full_moves && d >= 2 && red == 0 && !killers.contains(&Some(a)) {
                r = 1;
            }
            let mut v = match self.search_player(s, id, d, alpha, beta, mode, ext, ply, order, i + 1, moves, red.max(r)) {
                Ok(v) => v,
                Err(e) => {
                    moves[pi] = None;
                    return Err(e);
                }
            };
            if r != 0 && ((maxing && v > alpha) || (!maxing && v < beta)) {
                v = match self.search_player(s, id, d, alpha, beta, mode, ext, ply, order, i + 1, moves, red) {
                    Ok(v) => v,
                    Err(e) => {
                        moves[pi] = None;
                        return Err(e);
                    }
                };
            }
            moves[pi] = None;
            if maxing {
                if v > best {
                    best = v;
                    best_a = Some(a);
                }
                alpha = if alpha >= v { alpha } else { v };
            } else {
                if v < best {
                    best = v;
                    best_a = Some(a);
                }
                beta = if beta <= v { beta } else { v };
            }
            if alpha >= beta {
                self.record_cutoff(ply, pid, a, d);
                break;
            }
        }
        if let Some(a) = best_a {
            self.best.insert((id, pid), a);
        }
        Ok(best)
    }

    #[allow(clippy::too_many_arguments)]
    fn search_chance(&mut self, s: &GameState, id: u128, d: i64, alpha: f64, beta: f64, mode: u8, ext: i64, ply: i64,
                     moves: &[Option<Action>], red: i64) -> Result<f64, Stop> {
        let kids = self.transition(s, id, moves);
        let nd = d - 1 - red;
        if kids.single {
            let (_, ns, k) = &kids.v[0];
            return self.search_tick(ns, *k, nd, alpha, beta, mode, ext, ply + 1);
        }
        let mut bounds: InlineVec<(f64, f64), 64> = InlineVec::new();
        let mut bvec: Vec<(f64, f64)> = Vec::new();
        let big = kids.v.len() > 64;
        for (_, ns, k) in &kids.v {
            let bd = self.child_bounds(ns, *k);
            if big {
                bvec.push(bd);
            } else {
                bounds.push(bd);
            }
        }
        let bounds: &[(f64, f64)] = if big { &bvec } else { &bounds };
        let mut sum_lo = py_sum(kids.v.iter().zip(bounds).map(|((p, _, _), (lo, _))| p * lo));
        let mut sum_hi = py_sum(kids.v.iter().zip(bounds).map(|((p, _, _), (_, hi))| p * hi));
        let mut acc = 0.0;
        for ((p, ns, k), (lo, hi)) in kids.v.iter().zip(bounds) {
            if acc + sum_lo >= beta {
                return Ok(acc + sum_lo);
            }
            if acc + sum_hi <= alpha {
                return Ok(acc + sum_hi);
            }
            sum_lo -= p * lo;
            sum_hi -= p * hi;
            let x = (alpha - acc - sum_hi) / p;
            let mut ca = if x >= 0.0 { x } else { 0.0 };
            let y = (beta - acc - sum_lo) / p;
            let cb = if y <= 1.0 { y } else { 1.0 };
            if ca >= cb {
                ca = cb - NULL;
            }
            let v = self.search_tick(ns, *k, nd, ca, cb, mode, ext, ply + 1)?;
            acc += p * v;
        }
        Ok(acc)
    }

    // ------------------------------------------------------------------ null-window driver
    fn test(&mut self, s: &GameState, id: u128, d: i64, x: f64, mode: u8) -> Result<(bool, f64), Stop> {
        let v = self.search_tick(s, id, d, x - NULL, x, mode, 0, 0)?;
        Ok((v >= x, v))
    }

    fn bisect(&mut self, s: &GameState, id: u128, d: i64, mode: u8, first_x: f64, tol: f64) -> Result<(f64, f64), Stop> {
        let (mut lo, mut hi) = (0.0f64, 1.0f64);
        let mut x = first_x.max(lo + tol / 4.0).min(hi - tol / 4.0);
        let mut tests = 0;
        while hi - lo > tol && tests < 14 {
            let (ge, v) = self.test(s, id, d, x, mode)?;
            tests += 1;
            if ge {
                lo = lo.max(v.min(hi));
            } else {
                hi = hi.min(v.max(lo));
            }
            x = (lo + hi) / 2.0;
        }
        Ok((lo, hi))
    }

    // ------------------------------------------------------------------ principal variation
    fn principal_variation(&mut self, state: &GameState, depth: i64) -> Vec<Json> {
        let mut line = Vec::new();
        let mut s = state.clone();
        for _ in 0..depth.max(1) {
            if self.b.terminal_value(&s).is_some() {
                break;
            }
            let id = self.id(&s);
            let mut moves: Moves = InlineVec::filled(s.players.len(), None);
            for &i in Self::order(&s).iter() {
                let pid = s.players[i].pid();
                let a = match self.best.get(&(id, pid)) {
                    Some(a) => *a,
                    None => self.ordered_actions(&s, id, i, &moves, 0)[0],
                };
                moves[i] = Some(a);
            }
            let pl = self.b.plan(&s, &moves);
            let outs = self.b.outcomes(&s, &pl, None);
            let mut bi = 0;
            for k in 1..outs.len() {
                if outs[k].0 > outs[bi].0 {
                    bi = k;
                }
            }
            line.push(pv_entry(self.b, &s, &moves, &pl.fights.iter().map(|f| f.node).collect::<Vec<_>>()));
            s = self.b.apply(&s, &pl, &outs[bi].1);
        }
        line
    }

    // ------------------------------------------------------------------ run
    pub fn search(&mut self, state: &GameState) -> Json {
        let start = Instant::now();
        self.reset();
        let tl = self.p.time_limit;
        let main_deadline = tl.map(|t| start + std::time::Duration::from_secs_f64(0.7 * t));
        let final_deadline = tl.map(|t| start + std::time::Duration::from_secs_f64(t));
        let root_id = self.id(state);
        let mut guess = mode_pick(self.leaf_triple(state, root_id), 0);
        let (mut done_depth, mut point) = (0i64, guess);

        self.deadline = main_deadline;
        self.node_cap = if self.p.interval { (0.7 * self.p.max_nodes as f64) as u64 } else { self.p.max_nodes };
        for d in 1..=self.p.horizon {
            match self.bisect(state, root_id, d, 0, guess, self.p.tol) {
                Ok((lo, hi)) => {
                    point = (lo + hi) / 2.0;
                    done_depth = d;
                    guess = point;
                    for v in self.history.iter_mut() {
                        *v *= 0.5;
                    }
                }
                Err(_) => break,
            }
        }

        let delta = self.b.heur.delta(state.t);
        let mut low = (point - delta).max(0.0);
        let mut high = (point + delta).min(1.0);
        if self.p.interval && done_depth > 0 {
            self.deadline = final_deadline;
            self.node_cap = self.p.max_nodes;
            let itol = self.p.interval_tol;
            if let Ok((l, _)) = self.bisect(state, root_id, done_depth, 1, 0.5, itol) {
                low = l;
                if let Ok((_, h)) = self.bisect(state, root_id, done_depth, 2, 0.5, itol) {
                    high = h;
                }
            }
        }
        if !(low <= point) {
            low = point;
        }
        if !(high >= point) {
            high = point;
        }
        if std::env::var("EAC_STATS").is_ok() {
            eprintln!("nodes {} trans hit {} miss {}", self.nodes, self.stat_hit, self.stat_miss);
        }
        let pv = self.principal_variation(state, done_depth);
        let best_moves = pv.first().and_then(|e| e.get("moves")).cloned().unwrap_or(Json::Obj(vec![]));
        let decided = low > 0.5 || high < 0.5;
        obj(vec![
            ("p_archmother", Json::Num(point)),
            ("low", Json::Num(low)),
            ("high", Json::Num(high)),
            ("confidence", Json::Num(1.0 - (high - low))),
            ("decided", Json::Bool(decided)),
            ("favoured", Json::Str(if point >= 0.5 { "Archmother" } else { "Hidden King" }.into())),
            ("expansions", Json::Int(self.nodes as i64)),
            ("depth", Json::Int(done_depth)),
            ("seconds", Json::Num(start.elapsed().as_secs_f64())),
            ("best_moves", best_moves),
            ("pv", Json::Arr(pv)),
        ])
    }
}

/// One principal-variation step, in the same shape as Python's.
pub fn pv_entry(b: &Bundle, s: &GameState, moves: &[Option<Action>], fights: &[usize]) -> Json {
    let mut ms: Vec<(usize, String)> = Vec::new();
    for (i, m) in moves.iter().enumerate() {
        if let Some(a) = m {
            ms.push((s.players[i].pid(), format!("{}->{}", a.kind.name(), b.gmap.name(a.dest))));
        }
    }
    ms.sort_by_key(|x| x.0);
    obj(vec![
        ("minute", Json::Num(py_round(s.t, 1))),
        ("moves", Json::Obj(ms.into_iter().map(|(pid, m)| (pid.to_string(), Json::Str(m))).collect())),
        ("fights", Json::Arr(fights.iter().map(|&n| Json::Str(b.gmap.name(n).to_string())).collect())),
    ])
}
