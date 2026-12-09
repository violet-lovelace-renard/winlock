//! Port of state.py: players, lanes, structure HP, the transposition-table key and the
//! quiescence ("unstable") test.
//!
//! Optimised layout: players, lanes and structure HP live inline (fixed capacity, no heap), so
//! copying a state is one memcpy. Hero names and the structure-HP layout are shared (Arc).
//!
//! Derived values are stored with the state and refreshed by `finalize()` (called once whenever a
//! state is created or a tick is applied): team soul totals and mean (same Python-style sums, so
//! identical values), a bitmask of living structures, and a 128-bit hash of the position key.

use crate::json::py_sum;
use crate::map::{GameMap, StructKind};
use crate::util::InlineVec;
use std::sync::Arc;

pub const MAXP: usize = 16; // players
pub const MAXL: usize = 6; // lanes
pub const MAXH: usize = 48; // structure-HP phases in total (and structures, <= 64 for the masks)
pub const MAXN: usize = 256; // map nodes
pub const KEYCAP: usize = 1 + MAXP * 5 + MAXL * 2 + 2 * MAXH;

/// 48 bytes: small integer fields keep state copies cheap.
#[derive(Clone, Copy, Debug, Default)]
pub struct Player {
    pub pid: u16,
    pub team: u8,
    pub dead: bool,
    pub node: u16,
    pub hero_idx: Option<u32>, // row in the character table, None = unknown hero (curve 0.5)
    pub souls: f64,
    pub hp: f64,
    pub busy: f64,
    pub hp_max: f64,
}

impl Player {
    #[inline]
    pub fn pid(&self) -> usize {
        self.pid as usize
    }
    #[inline]
    pub fn team(&self) -> usize {
        self.team as usize
    }
    #[inline]
    pub fn node(&self) -> usize {
        self.node as usize
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Lane {
    pub lane: usize, // index into GameMap::lanes
    pub front: i64,
    pub delta: f64,
}

/// Where each structure's phases sit in the flat HP array, plus Python's dict order, plus
/// precomputed bitmasks (bit i = layout.order[i]) for the structure-order rules.
#[derive(Clone, Debug)]
pub struct HpLayout {
    pub order: Vec<usize>,      // structure nodes in Python's dict order
    pub off: Vec<(u32, u32)>,   // per node: (start, len); len 0 = no structure
    pub ord_ix: Vec<i16>,       // per node: index in `order`, -1 if absent
    pub blockers: Vec<u64>,     // per node: same-team, same-lane, lower-tier structures
    pub end_bg: [u64; 2],       // per team: its base guardians
    pub end_bg_missing: [bool; 2], // a base guardian of this team is absent from the data (counts as dead)
}

impl HpLayout {
    /// `items` = (node, number of phases) in dict order; phases are stored contiguously.
    pub fn build(gmap: &GameMap, bg_type: Option<usize>, items: &[(usize, usize)]) -> HpLayout {
        let n_nodes = gmap.info.len();
        let mut off = vec![(0u32, 0u32); n_nodes];
        let mut ord_ix = vec![-1i16; n_nodes];
        let mut start = 0u32;
        let mut order = Vec::with_capacity(items.len());
        for &(n, len) in items {
            off[n] = (start, len as u32);
            ord_ix[n] = order.len() as i16;
            start += len as u32;
            order.push(n);
        }
        assert!(start as usize <= MAXH, "too many structure phases (max {})", MAXH);
        assert!(order.len() <= MAXH && order.len() <= 64, "too many structures (max {})", MAXH);
        let mut blockers = vec![0u64; n_nodes];
        for &n in &order {
            let info = &gmap.info[n];
            if let (Some(team), Some(StructKind::Phase(_))) = (info.team, &info.structure) {
                for &m in &gmap.team_structs[team] {
                    let o = &gmap.info[m];
                    if o.lane == info.lane && o.tier < info.tier && ord_ix[m] >= 0 {
                        blockers[n] |= 1u64 << ord_ix[m];
                    }
                }
            }
        }
        let mut end_bg = [0u64; 2];
        let mut end_bg_missing = [false; 2];
        for team in 0..2 {
            for &m in &gmap.team_structs[team] {
                if matches!(gmap.info[m].structure, Some(StructKind::Phase(st)) if Some(st) == bg_type) {
                    if ord_ix[m] >= 0 {
                        end_bg[team] |= 1u64 << ord_ix[m];
                    } else {
                        end_bg_missing[team] = true;
                    }
                }
            }
        }
        HpLayout { order, off, ord_ix, blockers, end_bg, end_bg_missing }
    }
}

pub type Key = InlineVec<i64, KEYCAP>;

#[derive(Clone, Debug)]
pub struct GameState {
    pub t: f64,
    pub players: InlineVec<Player, MAXP>,
    pub lanes: InlineVec<Lane, MAXL>,
    pub hp: InlineVec<f64, MAXH>,
    pub layout: Arc<HpLayout>,
    pub heroes: Arc<Vec<String>>, // display names, by player index
    pub tick: i64,
    pub fight: bool, // meta["fight"]: a fight happened on the tick that produced this state
    // ---- derived, kept current by finalize() / damage()
    pub alive: u64,           // bit i: structure layout.order[i] has HP left
    pub souls_team: [f64; 2], // Python sum() of each team's souls
    pub souls_mean: f64,      // Python sum() of all souls / players
    pub h: u128,              // 128-bit hash of the position key
}

/// Round half to even, identical to f64::round_ties_even / C rint, without a libm call:
/// adding and subtracting 2^52 rounds in the FPU's default (ties-to-even) mode.
#[inline]
pub fn rte(x: f64) -> f64 {
    const TWO52: f64 = 4_503_599_627_370_496.0;
    if !(x.abs() < TWO52) {
        return x; // already an integer (or NaN/inf)
    }
    let c = TWO52.copysign(x);
    (x + c) - c
}

#[inline]
fn q(x: f64, scale: f64) -> i64 {
    rte(x * scale) as i64
}

/// Two independent 64-bit streams -> 128-bit hash (collision chance ~2^-128 per pair).
struct H128 {
    a: u64,
    b: u64,
}

impl H128 {
    #[inline]
    fn new() -> Self {
        H128 { a: 0x9E37_79B9_7F4A_7C15, b: 0xD1B5_4A32_D192_ED03 }
    }
    #[inline]
    fn add(&mut self, x: i64) {
        let x = x as u64;
        self.a = (self.a.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        self.b = (self.b ^ x.wrapping_add(0x9E37_79B9_7F4A_7C15)).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(29);
    }
    #[inline]
    fn finish(&self) -> u128 {
        fn mix(mut z: u64) -> u64 {
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        ((mix(self.a) as u128) << 64) | mix(self.b ^ self.a.rotate_left(17)) as u128
    }
}

impl GameState {
    #[inline]
    pub fn hp_node(&self, node: usize) -> &[f64] {
        let (s, l) = self.layout.off[node];
        &self.hp[s as usize..(s + l) as usize]
    }

    #[inline]
    pub fn hp_node_mut(&mut self, node: usize) -> &mut [f64] {
        let (s, l) = self.layout.off[node];
        &mut self.hp[s as usize..(s + l) as usize]
    }

    /// Is the structure at `node` alive (any phase with HP > 0)? Bitmask lookup.
    #[inline]
    pub fn alive_at(&self, node: usize) -> bool {
        let i = self.layout.ord_ix[node];
        i >= 0 && (self.alive >> i) & 1 == 1
    }

    /// Recompute the alive bit of one structure (call after changing its HP).
    #[inline]
    pub fn refresh_alive(&mut self, node: usize) {
        let i = self.layout.ord_ix[node];
        if i >= 0 {
            let on = self.hp_node(node).iter().any(|h| *h > 0.0);
            if on {
                self.alive |= 1u64 << i;
            } else {
                self.alive &= !(1u64 << i);
            }
        }
    }

    /// Recompute every derived value. Call whenever a state is created or a tick finished.
    pub fn finalize(&mut self) {
        let mut alive = 0u64;
        for (i, &n) in self.layout.order.iter().enumerate() {
            if self.hp_node(n).iter().any(|h| *h > 0.0) {
                alive |= 1u64 << i;
            }
        }
        self.alive = alive;
        self.souls_team = [
            py_sum(self.players.iter().filter(|p| p.team() == 0).map(|p| p.souls)),
            py_sum(self.players.iter().filter(|p| p.team() == 1).map(|p| p.souls)),
        ];
        self.souls_mean = py_sum(self.players.iter().map(|p| p.souls)) / (self.players.len().max(1) as f64);
        self.h = self.hash128();
    }

    /// 128-bit hash of exactly the values in key_into (same rounding).
    pub fn hash128(&self) -> u128 {
        let mut h = H128::new();
        h.add(q(self.t, 100.0));
        for p in self.players.iter() {
            h.add(p.node as i64);
            h.add(rte(p.souls / 10.0) as i64);
            h.add(q(p.hp, 100.0));
            h.add(p.dead as i64);
            h.add(rte(p.busy) as i64);
        }
        for ln in self.lanes.iter() {
            h.add(ln.front);
            h.add(q(ln.delta, 100.0));
        }
        for &n in &self.layout.order {
            h.add(n as i64);
            for x in self.hp_node(n) {
                h.add(rte(*x) as i64);
            }
        }
        h.finish()
    }

    /// Same information and rounding as Python's GameState.key(), written into `k`.
    /// Capacity is guaranteed: players <= MAXP, lanes <= MAXL, structures and phases <= MAXH each.
    pub fn key_into(&self, k: &mut Key) {
        k.clear();
        k.push_unchecked(q(self.t, 100.0));
        for p in self.players.iter() {
            k.push_unchecked(p.node as i64);
            k.push_unchecked(rte(p.souls / 10.0) as i64);
            k.push_unchecked(q(p.hp, 100.0));
            k.push_unchecked(p.dead as i64);
            k.push_unchecked(rte(p.busy) as i64);
        }
        for ln in self.lanes.iter() {
            k.push_unchecked(ln.front);
            k.push_unchecked(q(ln.delta, 100.0));
        }
        for &n in &self.layout.order {
            k.push_unchecked(n as i64);
            for h in self.hp_node(n) {
                k.push_unchecked(rte(*h) as i64);
            }
        }
    }

    pub fn key(&self) -> Key {
        let mut k = Key::new();
        self.key_into(&mut k);
        k
    }

    pub fn unstable(&self, n_nodes: usize) -> bool {
        if self.fight {
            return true;
        }
        assert!(n_nodes <= MAXN);
        let mut teams = [0u8; MAXN];
        for p in self.players.iter() {
            if !p.dead {
                teams[p.node()] |= 1 << p.team();
            }
        }
        self.players.iter().any(|p| !p.dead && p.hp < 0.35 && teams[p.node()] == 3)
    }

    #[inline]
    pub fn team_souls(&self, team: usize) -> f64 {
        self.souls_team[team]
    }

    #[inline]
    pub fn mean_souls(&self) -> f64 {
        self.souls_mean
    }

    pub fn player_index(&self, pid: usize) -> usize {
        self.players.iter().position(|p| p.pid() == pid).expect("unknown pid")
    }
}
