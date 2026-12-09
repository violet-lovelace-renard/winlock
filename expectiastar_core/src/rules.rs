//! Port of rules.py: one 30-second tick. Same iteration orders and the same arithmetic order as
//! the Python code, so results agree bit for bit.
//! Players are referred to by their index in `state.players` (Python uses pid; the bridge maps).
//!
//! Optimised: per-node player sets are bitmasks (players in index order = Python's list order),
//! small lists live inline on the stack, and joint moves are ranked by index before being built.

use crate::config::Config;
use crate::json::py_sum;
use crate::map::{GameMap, StructKind, AM, HK};
use crate::models::{hp_of, CharacterTable, FightModel, Heuristic, LossModel};
use crate::pyrand::PyRandom;
use crate::state::{GameState, MAXN, MAXP};
use crate::util::InlineVec;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord, Default)]
pub enum Kind {
    Farm,
    Goto,
    Engage,
    Siege,
    Reset,
    Hold,
    #[default]
    Wait,
}

impl Kind {
    pub fn name(&self) -> &'static str {
        match self {
            Kind::Farm => "farm",
            Kind::Goto => "goto",
            Kind::Engage => "engage",
            Kind::Siege => "siege",
            Kind::Reset => "reset",
            Kind::Hold => "hold",
            Kind::Wait => "wait",
        }
    }
    pub fn from_name(s: &str) -> Option<Kind> {
        Some(match s {
            "farm" => Kind::Farm,
            "goto" => Kind::Goto,
            "engage" => Kind::Engage,
            "siege" => Kind::Siege,
            "reset" => Kind::Reset,
            "hold" => Kind::Hold,
            "wait" => Kind::Wait,
            _ => return None,
        })
    }
    #[inline]
    pub fn present(&self) -> bool {
        matches!(self, Kind::Farm | Kind::Goto | Kind::Engage | Kind::Siege | Kind::Hold)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub struct Action {
    pub kind: Kind,
    pub dest: usize,
    pub hops: i64,
}

pub type Idx = InlineVec<usize, MAXP>;
pub type Moves = InlineVec<Option<Action>, MAXP>;

#[derive(Clone, Copy, Debug)]
pub struct Fight {
    pub node: usize,
    pub a: Idx, // player indices, Archmother side
    pub b: Idx, // Hidden King side
    pub tower_owner: Option<usize>,
    pub p_a: f64,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub action: InlineVec<Action, MAXP>,
    pub avail: InlineVec<f64, MAXP>,
    pub travel: InlineVec<f64, MAXP>,
    pub fights: Vec<Fight>,
}

/// Fight result for one player: None = not in a fight, Some(None) = dead, Some(Some(hp)).
pub type Res = InlineVec<Option<Option<f64>>, MAXP>;

#[derive(Clone, Copy, Debug)]
pub struct Outcome {
    pub res: Res,
    pub wins: InlineVec<(usize, usize), MAXP>, // (node, winning team)
}

impl Outcome {
    #[inline]
    pub fn win_at(&self, node: usize) -> Option<usize> {
        self.wins.iter().find(|(n, _)| *n == node).map(|(_, w)| *w)
    }
}

type Branch = (f64, InlineVec<(usize, Option<f64>), MAXP>, usize);

pub struct Bundle {
    pub cfg: Config,
    pub gmap: GameMap,
    pub chars: CharacterTable,
    pub fight: FightModel,
    pub loss: LossModel,
    pub heur: Heuristic,
}

#[inline]
fn desc(a: f64, b: f64) -> std::cmp::Ordering {
    b.partial_cmp(&a).unwrap_or(std::cmp::Ordering::Equal)
}

#[inline]
fn bits(mut m: u32) -> impl Iterator<Item = usize> {
    std::iter::from_fn(move || {
        if m == 0 {
            None
        } else {
            let i = m.trailing_zeros() as usize;
            m &= m - 1;
            Some(i)
        }
    })
}

impl Bundle {
    // -------------------------------------------------------------- helpers
    #[inline]
    pub fn avail(&self, busy: f64) -> f64 {
        (self.cfg.tick_s - busy).max(0.0)
    }

    #[inline]
    pub fn node_of(&self, s: &GameState, i: usize) -> usize {
        let p = &s.players[i];
        if p.dead {
            self.gmap.end_node[p.team()]
        } else {
            p.node()
        }
    }

    #[inline]
    pub fn struct_alive(&self, s: &GameState, node: usize) -> bool {
        s.alive_at(node)
    }

    /// Same rule as Python (structures fall in order; the end node opens once any base guardian
    /// of that team is down), evaluated with the precomputed bitmasks.
    #[inline]
    pub fn vulnerable(&self, s: &GameState, node: usize) -> bool {
        let info = &self.gmap.info[node];
        let kind = match &info.structure {
            None => return false,
            Some(k) => k,
        };
        if !s.alive_at(node) {
            return false;
        }
        let team = info.team.unwrap();
        if *kind == StructKind::End {
            return s.layout.end_bg_missing[team] || (s.layout.end_bg[team] & !s.alive) != 0;
        }
        (s.alive & s.layout.blockers[node]) == 0
    }

    pub fn phase_type(&self, s: &GameState, node: usize) -> usize {
        match self.gmap.structure(node) {
            Some(StructKind::Phase(st)) => *st,
            Some(StructKind::End) => {
                for (i, h) in s.hp_node(node).iter().enumerate() {
                    if *h > 0.0 {
                        return self.cfg.end_phases[i];
                    }
                }
                *self.cfg.end_phases.last().unwrap()
            }
            None => panic!("phase_type on a node without a structure"),
        }
    }

    pub fn damage(&self, s: &mut GameState, node: usize, raw_by_type: &dyn Fn(usize) -> f64) {
        let mut budget: Option<f64> = None;
        let n = s.hp_node(node).len();
        for i in 0..n {
            let h = s.hp_node(node)[i];
            if h <= 0.0 {
                continue;
            }
            let b = match budget {
                Some(b) => b,
                None => {
                    let pt = self.phase_type(s, node);
                    raw_by_type(pt)
                }
            };
            let take = if h <= b { h } else { b };
            s.hp_node_mut(node)[i] = h - take;
            let b = b - take;
            budget = Some(b);
            if b <= 0.0 {
                break;
            }
        }
        s.refresh_alive(node);
    }

    #[inline]
    pub fn max_hp(&self, s: &GameState, i: usize) -> f64 {
        let p = &s.players[i];
        if p.hp_max != 0.0 {
            p.hp_max
        } else {
            self.cfg.hero_max_hp(p.souls)
        }
    }

    pub fn structure_damage_to(&self, s: &GameState, node: usize, i: usize, exposure: f64, n_heroes: usize, shield_s: f64) -> f64 {
        let owner = self.gmap.owner(node);
        let team = s.players[i].team();
        if owner.is_none() || owner == Some(team) || !self.struct_alive(s, node) || exposure <= 0.0 {
            return 0.0;
        }
        let a = self.cfg.attack(self.phase_type(s, node));
        let hpmax = self.max_hp(s, i);
        let nh = n_heroes as f64;
        let share = if a.targets >= nh { 1.0 } else { a.targets / nh };
        let shoot = (exposure - if self.cfg.structure_targets_troopers_first { shield_s } else { 0.0 }).max(0.0);
        let mut dmg = (a.dps + a.pct_dps * hpmax) * share * shoot;
        if a.burst_n != 0.0 && exposure > a.delay {
            let burst = (a.burst + a.burst_pct * hpmax) * a.burst_n;
            dmg += if a.aoe { burst } else { burst / nh };
        }
        dmg
    }

    pub fn tower_risk(&self, s: &GameState, node: usize, i: usize, exposure: f64, n_heroes: usize, loss: f64) -> f64 {
        let owner = self.gmap.owner(node);
        let team = s.players[i].team();
        if owner.is_none() || owner == Some(team) || !self.struct_alive(s, node) {
            return 0.0;
        }
        let shield = self.own_wave_shield(s, node, team);
        let dmg = self.structure_damage_to(s, node, i, exposure, n_heroes, shield);
        if dmg <= 0.0 {
            return 0.0;
        }
        let frac = dmg / self.max_hp(s, i);
        if hp_of(&s.players[i]) - frac < self.cfg.death_hp_frac {
            return loss;
        }
        frac * loss
    }

    fn own_wave_shield(&self, s: &GameState, node: usize, team: usize) -> f64 {
        if self.gmap.structure(node).is_none() || !self.struct_alive(s, node) {
            return 0.0;
        }
        for ln in s.lanes.iter() {
            if self.gmap.lanes[ln.lane].path[ln.front as usize] == node {
                let (a_s, b_s) = self.lane_strengths(s.t, ln.delta);
                let own = if team == AM { a_s } else { b_s };
                return self.cfg.wave_time_at_structure(self.phase_type(s, node), own);
            }
        }
        0.0
    }

    #[inline]
    pub fn lane_strengths(&self, t: f64, delta: f64) -> (f64, f64) {
        let k = self.cfg.waves_per_tick(t);
        (k + delta.max(0.0), k + (-delta).max(0.0))
    }

    // -------------------------------------------------------------- actions
    pub fn player_actions(&self, s: &GameState, i: usize) -> Vec<(f64, Action)> {
        let cfg = &self.cfg;
        let gmap = &self.gmap;
        let t = s.t;
        let p = &s.players[i];
        let av = self.avail(p.busy);
        let node = self.node_of(s, i);
        if av <= 0.0 {
            return vec![(0.0, Action { kind: Kind::Wait, dest: node, hops: 0 })];
        }
        let n_nodes = gmap.info.len();
        assert!(n_nodes <= MAXN);
        let maxh = cfg.max_hops.min((av / cfg.travel_s_per_hop).floor() as i64);
        let reach = gmap.within(node, maxh);
        let mut reach_h = [-1i32; MAXN];
        for &(n, h) in reach {
            reach_h[n] = h as i32;
        }
        let v = cfg.wave_value(t);
        let tt = cfg.wave_interval(t);
        let hp = hp_of(p);
        let mean = s.mean_souls();
        let mut enemies_at = [0u32; MAXN];
        let mut allies_at = [0u32; MAXN];
        for (j, q) in s.players.iter().enumerate() {
            if !q.dead {
                if q.team() == p.team() {
                    allies_at[q.node()] |= 1 << j;
                } else {
                    enemies_at[q.node()] |= 1 << j;
                }
            }
        }
        let mut out: Vec<(f64, Action)> = Vec::with_capacity(24);
        out.push((0.0, Action { kind: Kind::Hold, dest: node, hops: 0 }));
        let mut farm_risk: InlineVec<(usize, f64, usize), 8> = InlineVec::new();

        for ln in s.lanes.iter() {
            let f = gmap.lanes[ln.lane].path[ln.front as usize];
            let (a_s, b_s) = self.lane_strengths(t, ln.delta);
            let enemy_s = if p.team() == AM { b_s } else { a_s };
            if reach_h[f] >= 0 {
                let rem = av - cfg.travel_s_per_hop * reach_h[f] as f64;
                let mut score = v * enemy_s * rem / cfg.tick_s;
                if gmap.owner(f) == Some(p.team()) && self.vulnerable(s, f) {
                    let pt = self.phase_type(s, f);
                    score += enemy_s * cfg.troopers_per_wave * cfg.trooper_dps(pt, t)
                        * cfg.wave_time_at_structure(pt, enemy_s)
                        * cfg.struct_souls_per_hp;
                }
                farm_risk.push((f, rem, out.len()));
                out.push((score, Action { kind: Kind::Farm, dest: f, hops: reach_h[f] as i64 }));
            } else {
                let (dest, used) = gmap.step_toward(node, f, maxh);
                out.push((0.5 * v * enemy_s / (1 + gmap.dist[dest][f]) as f64, Action { kind: Kind::Goto, dest, hops: used }));
            }
        }

        let p_die_full = self.loss.p_die(1.0, t);
        let bounty = cfg.kill_bounty(t);
        let end_own = gmap.end_node[p.team()];
        let death_cost = |dest: usize| -> f64 {
            let d_home = gmap.dist[dest][end_own] as f64;
            let tau = p_die_full * (cfg.respawn(t) + cfg.travel_s_per_hop * d_home)
                + (1.0 - p_die_full) * (2.0 * cfg.travel_s_per_hop * d_home + cfg.fountain_s);
            p_die_full * bounty + tau / tt * v * cfg.alpha_deny
        };

        for &(f, rem_f, k) in farm_risk.iter() {
            let n_here = 1 + allies_at[f].count_ones() as usize;
            let (sc, act) = out[k];
            out[k] = (sc - self.tower_risk(s, f, i, rem_f, n_here, death_cost(f)), act);
        }

        let self_bit = 1u32 << i;
        for &(dest, h) in reach {
            let enemies = enemies_at[dest];
            let allies = allies_at[dest] & !self_bit;
            let n_en = enemies.count_ones() as usize;
            let owner = if self.struct_alive(s, dest) { gmap.owner(dest) } else { None };
            let loss = death_cost(dest);
            let n_here = 1 + allies.count_ones() as usize;
            let stay = av - cfg.travel_s_per_hop * h as f64;
            let side_a = || -> Idx {
                let mut a = Idx::new();
                a.push(i);
                for j in bits(allies) {
                    a.push(j);
                }
                a
            };
            if let Some(o) = owner {
                if o != p.team() && self.vulnerable(s, dest) {
                    let rem = av - cfg.travel_s_per_hop * h as f64 - if n_en > 0 { cfg.fight_s } else { 0.0 };
                    if rem > 0.0 {
                        let pt = self.phase_type(s, dest);
                        let dmg = cfg.hero_dps(p.souls) * (1.0 - cfg.bullet_resist[pt]) * rem;
                        let mut score = dmg * cfg.struct_souls_per_hp;
                        if n_en > 0 {
                            let sb: Idx = bits(enemies).collect();
                            let pw = self.fight.p_win(s, &side_a(), &sb, t, mean, &self.chars, owner);
                            score = pw * (score + n_en as f64 * p_die_full * bounty) - (1.0 - pw) * loss;
                        }
                        score -= self.tower_risk(s, dest, i, stay, n_here, loss);
                        out.push((score, Action { kind: Kind::Siege, dest, hops: h }));
                    }
                }
            }
            if n_en > 0 && cfg.travel_s_per_hop * h as f64 + cfg.fight_s <= av {
                let sb: Idx = bits(enemies).collect();
                let pw = self.fight.p_win(s, &side_a(), &sb, t, mean, &self.chars, owner);
                let mut gain = n_en as f64 * p_die_full * bounty + cfg.alpha_deny * v * cfg.waves_per_tick(t);
                if owner == Some(p.team()) && self.vulnerable(s, dest) {
                    let pt = self.phase_type(s, dest);
                    let sum = py_sum(bits(enemies).map(|e| cfg.hero_dps(s.players[e].souls)));
                    gain += sum * (cfg.tick_s - cfg.fight_s) * (1.0 - cfg.bullet_resist[pt]) * cfg.struct_souls_per_hp;
                }
                let farm_lost = cfg.fight_s / tt * v;
                let risk = self.tower_risk(s, dest, i, stay, n_here, loss);
                out.push((pw * gain - (1.0 - pw) * loss - farm_lost - risk + cfg.engage_bias, Action { kind: Kind::Engage, dest, hops: h }));
            }
        }

        if hp < 1.0 {
            let d = gmap.dist[node][end_own];
            let cost = cfg.travel_s_per_hop * d as f64 + cfg.fountain_s;
            out.push(((1.0 - hp).powf(1.5) * 3.0 * v - cost / tt * v * 0.5, Action { kind: Kind::Reset, dest: end_own, hops: d }));
        }

        out.sort_by(|a, b| desc(a.0, b.0));
        let mut seen: InlineVec<(Kind, usize), 64> = InlineVec::new();
        let mut top = Vec::with_capacity(cfg.max_actions_per_player);
        for (sc, a) in out {
            if !seen.contains(&(a.kind, a.dest)) {
                seen.push((a.kind, a.dest));
                top.push((sc, a));
            }
            if top.len() >= cfg.max_actions_per_player {
                break;
            }
        }
        top
    }

    /// Top-M joint moves for a team: (score, [(player index, Action)]) in pid order.
    pub fn joint_moves(&self, s: &GameState, team: usize) -> Vec<(f64, Vec<(usize, Action)>)> {
        let mut players: Idx = (0..s.players.len()).filter(|&i| s.players[i].team() == team).collect();
        players.sort_by_key(|&i| s.players[i].pid());
        let options: Vec<Vec<(f64, Action)>> = players.iter().map(|&i| self.player_actions(s, i)).collect();
        let n = players.len();
        if options.iter().any(|o| o.is_empty()) {
            return Vec::new();
        }
        let total_combos: usize = options.iter().map(|o| o.len()).product();
        let mut scored: Vec<(f64, InlineVec<u8, MAXP>)> = Vec::with_capacity(total_combos);
        let mut idx: InlineVec<u8, MAXP> = InlineVec::filled(n, 0);
        loop {
            let mut total = 0.0f64;
            let mut farm: InlineVec<(usize, f64), MAXP> = InlineVec::new();
            for k in 0..n {
                let (sc, a) = options[k][idx[k] as usize];
                if a.kind == Kind::Farm {
                    match farm.iter_mut().find(|(d, _)| *d == a.dest) {
                        Some(e) => {
                            if sc > e.1 {
                                e.1 = sc;
                            }
                        }
                        None => farm.push((a.dest, if -1e18 >= sc { -1e18 } else { sc })),
                    }
                } else {
                    total += sc;
                }
            }
            total += py_sum(farm.iter().map(|(_, v)| *v));
            scored.push((total, idx));
            // itertools.product order: last position changes fastest
            let mut k = n;
            let mut done = true;
            while k > 0 {
                k -= 1;
                idx[k] += 1;
                if (idx[k] as usize) < options[k].len() {
                    done = false;
                    break;
                }
                idx[k] = 0;
            }
            if done {
                break;
            }
        }
        scored.sort_by(|a, b| desc(a.0, b.0)); // stable, like Python's sort
        scored.truncate(self.cfg.max_joint_moves);
        scored.into_iter().map(|(sc, ix)| (sc, (0..n).map(|k| (players[k], options[k][ix[k] as usize].1)).collect())).collect()
    }

    // -------------------------------------------------------------- plan
    /// `moves[i]` = action for player index i (None = wait).
    pub fn plan(&self, s: &GameState, moves: &[Option<Action>]) -> Plan {
        let cfg = &self.cfg;
        let np = s.players.len();
        let mut action = InlineVec::new();
        let mut avail = InlineVec::new();
        let mut travel = InlineVec::new();
        let mut present: InlineVec<(usize, u32, u32), MAXP> = InlineVec::new();
        for i in 0..np {
            let p = &s.players[i];
            let av = self.avail(p.busy);
            let wait = Action { kind: Kind::Wait, dest: self.node_of(s, i), hops: 0 };
            let mut act = moves.get(i).copied().flatten().unwrap_or(wait);
            if av <= 0.0 {
                act = wait;
            }
            action.push(act);
            avail.push(av);
            travel.push(if act.kind.present() { cfg.travel_s_per_hop * act.hops as f64 } else { 0.0 });
            if act.kind.present() {
                let e = match present.iter().position(|(d, _, _)| *d == act.dest) {
                    Some(k) => k,
                    None => {
                        present.push((act.dest, 0, 0));
                        present.len() - 1
                    }
                };
                if p.team() == AM {
                    present[e].1 |= 1 << i;
                } else {
                    present[e].2 |= 1 << i;
                }
            }
        }
        let mean = s.mean_souls();
        let mut fights = Vec::new();
        for &(node, am, hk) in present.iter() {
            if am == 0 || hk == 0 {
                continue;
            }
            let owner = if self.struct_alive(s, node) { self.gmap.owner(node) } else { None };
            let fight = match owner {
                Some(o) => {
                    let attackers = if o == AM { hk } else { am };
                    bits(attackers).any(|q| matches!(action[q].kind, Kind::Siege | Kind::Engage))
                }
                None => bits(am).any(|q| action[q].kind == Kind::Engage) && bits(hk).any(|q| action[q].kind == Kind::Engage),
            };
            if fight {
                let a: Idx = bits(am).collect();
                let b: Idx = bits(hk).collect();
                let p_a = self.fight.p_win(s, &a, &b, s.t, mean, &self.chars, owner);
                fights.push(Fight { node, a, b, tower_owner: owner, p_a });
            }
        }
        Plan { action, avail, travel, fights }
    }

    // -------------------------------------------------------------- chance
    pub fn fight_branches(&self, s: &GameState, f: &Fight) -> Vec<Branch> {
        let t = s.t;
        let df = self.cfg.death_hp_frac;
        let mut out = Vec::new();
        for (win_team, win_ids, lose_ids, pw) in [(AM, &f.a, &f.b, f.p_a), (HK, &f.b, &f.a, 1.0 - f.p_a)] {
            if pw <= 1e-9 {
                continue;
            }
            let mut base: InlineVec<(usize, Option<f64>), MAXP> = InlineVec::new();
            for &j in win_ids.iter() {
                base.push((j, Some(hp_of(&s.players[j]) - (1.0 - pw))));
            }
            let mut opts: InlineVec<InlineVec<(f64, usize, Option<f64>), 2>, MAXP> = InlineVec::new();
            for &j in lose_ids.iter() {
                let h = hp_of(&s.players[j]);
                let pd = self.loss.p_die(h, t);
                let mut o = InlineVec::new();
                if pd > 1e-9 {
                    o.push((pd, j, None));
                }
                if pd < 1.0 - 1e-9 {
                    o.push((1.0 - pd, j, Some(self.loss.survive_hp(h, t))));
                }
                opts.push(o);
            }
            if opts.iter().any(|o| o.is_empty()) {
                continue;
            }
            let mut idx: InlineVec<usize, MAXP> = InlineVec::filled(opts.len(), 0);
            loop {
                let mut prob = pw;
                let mut res = base;
                for (k, o) in opts.iter().enumerate() {
                    let (pr, j, val) = o[idx[k]];
                    prob *= pr;
                    res.push((j, val));
                }
                let left = |v: &Option<f64>| match v {
                    None => -1.0,
                    Some(x) => *x,
                };
                if res.iter().all(|(_, v)| left(v) < df) {
                    let mut surv = 0usize;
                    for k in 1..res.len() {
                        let ka = (left(&res[k].1), s.players[res[k].0].souls);
                        let kb = (left(&res[surv].1), s.players[res[surv].0].souls);
                        if ka > kb {
                            surv = k;
                        }
                    }
                    let sj = res[surv].0;
                    for e in res.iter_mut() {
                        e.1 = if e.0 == sj { Some(df) } else { None };
                    }
                } else {
                    for e in res.iter_mut() {
                        if e.1.is_none() || e.1.unwrap() < df {
                            e.1 = None;
                        }
                    }
                }
                out.push((prob, res, win_team));
                let mut k = opts.len();
                let mut done = true;
                while k > 0 {
                    k -= 1;
                    idx[k] += 1;
                    if idx[k] < opts[k].len() {
                        done = false;
                        break;
                    }
                    idx[k] = 0;
                }
                if done {
                    break;
                }
            }
        }
        out
    }

    pub fn outcomes(&self, s: &GameState, pl: &Plan, rng: Option<&mut PyRandom>) -> Vec<(f64, Outcome)> {
        let np = s.players.len();
        let empty = Outcome { res: InlineVec::filled(np, None), wins: InlineVec::new() };
        if pl.fights.is_empty() {
            return vec![(1.0, empty)];
        }
        let per: Vec<Vec<Branch>> = pl.fights.iter().map(|f| self.fight_branches(s, f)).collect();
        let mut total: u128 = 1;
        for x in &per {
            total = total.saturating_mul(x.len() as u128);
        }
        if total <= self.cfg.max_chance_outcomes as u128 {
            let mut out = Vec::with_capacity(total as usize);
            if per.iter().any(|x| x.is_empty()) {
                return out;
            }
            let mut idx: InlineVec<usize, MAXP> = InlineVec::filled(per.len(), 0);
            loop {
                let mut prob = 1.0;
                let mut o = empty;
                for (k, f) in pl.fights.iter().enumerate() {
                    let (pr, r, w) = &per[k][idx[k]];
                    prob *= *pr;
                    for (j, v) in r.iter() {
                        o.res[*j] = Some(*v);
                    }
                    o.wins.push((f.node, *w));
                }
                out.push((prob, o));
                let mut k = per.len();
                let mut done = true;
                while k > 0 {
                    k -= 1;
                    idx[k] += 1;
                    if idx[k] < per[k].len() {
                        done = false;
                        break;
                    }
                    idx[k] = 0;
                }
                if done {
                    return out;
                }
            }
        }
        // Monte Carlo: K joint outcomes, equal weights, duplicates merged
        let mut own;
        let rng: &mut PyRandom = match rng {
            Some(r) => r,
            None => {
                own = PyRandom::new(fnv_key(&s.key()) & 0xFFFF_FFFF);
                &mut own
            }
        };
        let kk = self.cfg.max_chance_outcomes;
        let mut merged: Vec<(InlineVec<usize, MAXP>, f64, Outcome)> = Vec::new();
        for _ in 0..kk {
            let mut o = empty;
            let mut key: InlineVec<usize, MAXP> = InlineVec::new();
            for (k, f) in pl.fights.iter().enumerate() {
                let w: Vec<f64> = per[k].iter().map(|b| b.0).collect();
                let i = rng.choice_index(&w);
                let (_, r, win) = &per[k][i];
                for (j, v) in r.iter() {
                    o.res[*j] = Some(*v);
                }
                o.wins.push((f.node, *win));
                key.push(i);
            }
            match merged.iter_mut().find(|(k, _, _)| **k == *key) {
                Some(e) => e.1 += 1.0 / kk as f64,
                None => merged.push((key, 1.0 / kk as f64, o)),
            }
        }
        merged.into_iter().map(|(_, p, o)| (p, o)).collect()
    }

    /// One random draw of every fight (loser HP loss drawn from the Beta). Used by synth.
    pub fn sample_outcome(&self, s: &GameState, pl: &Plan, rng: &mut PyRandom) -> Outcome {
        let np = s.players.len();
        let df = self.cfg.death_hp_frac;
        let t = s.t;
        let mut o = Outcome { res: InlineVec::filled(np, None), wins: InlineVec::new() };
        for f in &pl.fights {
            let am_won = rng.random() < f.p_a;
            let (win_ids, lose_ids) = if am_won { (&f.a, &f.b) } else { (&f.b, &f.a) };
            let pw = if am_won { f.p_a } else { 1.0 - f.p_a };
            let mut r: InlineVec<(usize, f64), MAXP> = InlineVec::new();
            for &j in win_ids.iter() {
                r.push((j, hp_of(&s.players[j]) - (1.0 - pw)));
            }
            let (a, b) = self.loss.ab(t);
            for &j in lose_ids.iter() {
                let x = rng.betavariate(a.max(1e-3), b.max(1e-3));
                r.push((j, hp_of(&s.players[j]) - x));
            }
            if r.iter().all(|(_, v)| *v < df) {
                let mut surv = 0usize;
                for k in 1..r.len() {
                    let ka = (r[k].1, s.players[r[k].0].souls);
                    let kb = (r[surv].1, s.players[r[surv].0].souls);
                    if ka > kb {
                        surv = k;
                    }
                }
                let sj = r[surv].0;
                for (j, _) in r.iter() {
                    o.res[*j] = Some(if *j == sj { Some(df) } else { None });
                }
            } else {
                for (j, v) in r.iter() {
                    o.res[*j] = Some(if *v < df { None } else { Some(*v) });
                }
            }
            o.wins.push((f.node, if am_won { AM } else { HK }));
        }
        o
    }

    // -------------------------------------------------------------- apply
    pub fn apply(&self, state: &GameState, pl: &Plan, out: &Outcome) -> GameState {
        let cfg = &self.cfg;
        let gmap = &self.gmap;
        let mut s = state.clone();
        s.fight = false;
        let t = s.t;
        let np = s.players.len();
        let mut rem = [0.0f64; MAXP];
        let mut new_busy: [Option<f64>; MAXP] = [None; MAXP];

        // 1) revive, then move
        for i in 0..np {
            let av = pl.avail[i];
            let act = pl.action[i];
            let p = &mut s.players[i];
            if av > 0.0 && p.dead {
                p.dead = false;
                p.hp = 1.0;
                p.node = (gmap.end_node[p.team()]) as u16;
            }
            if act.kind == Kind::Reset {
                let cost = cfg.travel_s_per_hop * act.hops as f64 + cfg.fountain_s;
                p.node = (gmap.end_node[p.team()]) as u16;
                p.hp = 1.0;
                new_busy[i] = Some((cost - av).max(0.0));
                rem[i] = 0.0;
            } else if act.kind.present() {
                p.node = (act.dest) as u16;
                rem[i] = (av - pl.travel[i]).max(0.0);
            } else {
                rem[i] = 0.0;
            }
        }
        let exposure = rem;
        if !pl.fights.is_empty() {
            s.fight = true;
        }

        // 2) fights
        let bounty = cfg.kill_bounty(t);
        for f in &pl.fights {
            for &j in f.a.iter().chain(f.b.iter()) {
                rem[j] = (rem[j] - cfg.fight_s).max(0.0);
            }
            let is_dead = |j: usize| matches!(out.res[j], Some(None));
            let dead_a: Idx = f.a.iter().copied().filter(|&j| is_dead(j)).collect();
            let dead_b: Idx = f.b.iter().copied().filter(|&j| is_dead(j)).collect();
            for &j in f.a.iter().chain(f.b.iter()) {
                if let Some(Some(h)) = out.res[j] {
                    s.players[j].hp = h;
                }
            }
            for (killers, dead) in [(&f.b, &dead_a), (&f.a, &dead_b)] {
                for &j in killers.iter() {
                    s.players[j].souls += bounty * dead.len() as f64 / killers.len() as f64;
                }
            }
            for &j in dead_a.iter().chain(dead_b.iter()) {
                let p = &mut s.players[j];
                p.dead = true;
                p.hp = 0.0;
                p.node = (gmap.end_node[p.team()]) as u16;
                new_busy[j] = Some(cfg.respawn(t));
                rem[j] = 0.0;
            }
        }

        // 3) lanes
        let v = cfg.wave_value(t);
        let mut shield: InlineVec<(usize, f64), MAXP> = InlineVec::new(); // node -> seconds of trooper cover
        for li in 0..s.lanes.len() {
            let f_node = gmap.lanes[s.lanes[li].lane].path[s.lanes[li].front as usize];
            let (a0, b0) = self.lane_strengths(s.t, s.lanes[li].delta);
            let am: Idx = (0..np).filter(|&j| { let q = &s.players[j]; q.team() == AM && !q.dead && q.node() == f_node && rem[j] > 0.0 }).collect();
            let hk: Idx = (0..np).filter(|&j| { let q = &s.players[j]; q.team() == HK && !q.dead && q.node() == f_node && rem[j] > 0.0 }).collect();
            for &j in am.iter() {
                s.players[j].souls += v * b0 / am.len() as f64;
            }
            for &j in hk.iter() {
                s.players[j].souls += v * a0 / hk.len() as f64;
            }
            let a1 = if !hk.is_empty() { 0.0 } else { (a0 - if !am.is_empty() { cfg.clear_self_loss } else { 0.0 }).max(0.0) };
            let b1 = if !am.is_empty() { 0.0 } else { (b0 - if !hk.is_empty() { cfg.clear_self_loss } else { 0.0 }).max(0.0) };
            if a1 > 0.0 && a1 >= 2.0 * b1 {
                self.push(&mut s, li, 1, a1, b1, &mut shield);
            } else if b1 > 0.0 && b1 >= 2.0 * a1 {
                self.push(&mut s, li, -1, b1, a1, &mut shield);
            } else {
                s.lanes[li].delta = a1 - b1;
            }
        }

        // 4) structures shoot heroes at their node; heroes siege while they survive
        let layout = s.layout.clone();
        for &node in &layout.order {
            let owner = gmap.owner(node).unwrap();
            let mut here_mask = 0u32;
            for (j, q) in s.players.iter().enumerate() {
                if q.team() != owner && !q.dead && q.node() == node && exposure[j] > 0.0 {
                    here_mask |= 1 << j;
                }
            }
            if here_mask == 0 || !s.alive_at(node) {
                continue;
            }
            let here: Idx = bits(here_mask).collect();
            let vulnerable = self.vulnerable(&s, node);
            let any_defender = s.players.iter().any(|q| q.team() == owner && !q.dead && q.node() == node);
            let win_here = out.win_at(node);
            let mut dmg_total = 0.0f64;
            let mut killed = Idx::new();
            for &j in here.iter() {
                let e = exposure[j];
                let hpmax = self.max_hp(&s, j);
                let sh = shield.iter().find(|(n, _)| *n == node).map_or(0.0, |(_, v)| *v);
                let dmg = self.structure_damage_to(&s, node, j, e, here.len(), sh);
                let hp_now = s.players[j].hp;
                let hp_left = hp_now - dmg / hpmax;
                let mut siege_s = rem[j];
                if hp_left < cfg.death_hp_frac {
                    let dps_in = (dmg / e.max(1e-6)).max(1e-6);
                    let t_alive = (hp_now - cfg.death_hp_frac) * hpmax / dps_in;
                    siege_s = siege_s.min(t_alive - (e - rem[j])).max(0.0);
                    killed.push(j);
                } else {
                    s.players[j].hp = hp_left;
                }
                let act = pl.action[j];
                let allowed = vulnerable
                    && act.kind == Kind::Siege
                    && match win_here {
                        Some(w) => w == s.players[j].team(),
                        None => !any_defender,
                    };
                if allowed && siege_s > 0.0 {
                    dmg_total += cfg.hero_dps(s.players[j].souls) * siege_s;
                }
            }
            if dmg_total > 0.0 {
                let br = &cfg.bullet_resist;
                self.damage(&mut s, node, &|pt| dmg_total * (1.0 - br[pt]));
            }
            for &j in killed.iter() {
                {
                    let p = &mut s.players[j];
                    p.dead = true;
                    p.hp = 0.0;
                    p.node = (gmap.end_node[p.team()]) as u16;
                }
                new_busy[j] = Some(cfg.respawn(t));
                rem[j] = 0.0;
                let mut receivers: Idx = (0..np).filter(|&k| s.players[k].team() == owner && !s.players[k].dead).collect();
                if receivers.is_empty() {
                    receivers = (0..np).filter(|&k| s.players[k].team() == owner).collect();
                }
                let nr = receivers.len() as f64;
                for &k in receivers.iter() {
                    s.players[k].souls += bounty / nr;
                }
            }
        }

        // 4b) unmodelled income
        for i in 0..np {
            if !s.players[i].dead && pl.avail[i] > 0.0 {
                s.players[i].souls += cfg.unmodelled_income(t, pl.avail[i]);
            }
        }

        // 5) timers and clock
        for i in 0..np {
            let p = &mut s.players[i];
            p.busy = match new_busy[i] {
                Some(b) => b,
                None => (p.busy - cfg.tick_s).max(0.0),
            };
            if p.dead && p.busy <= 0.0 {
                p.dead = false;
                p.hp = 1.0;
                p.node = (gmap.end_node[p.team()]) as u16;
            }
        }
        s.t = t + cfg.tick_s / 60.0;
        s.tick = state.tick + 1;
        s.finalize();
        s
    }

    fn push(&self, s: &mut GameState, li: usize, direction: i64, strong: f64, weak: f64, shield: &mut InlineVec<(usize, f64), MAXP>) {
        let cfg = &self.cfg;
        let path = &self.gmap.lanes[s.lanes[li].lane].path;
        let enemy = if direction > 0 { HK } else { AM };
        let cur = path[s.lanes[li].front as usize];
        let target;
        if self.gmap.owner(cur) == Some(enemy) && self.struct_alive(s, cur) {
            target = cur;
        } else {
            let nf = (s.lanes[li].front + direction).clamp(0, path.len() as i64 - 1);
            s.lanes[li].front = nf;
            target = path[nf as usize];
            if !(self.gmap.owner(target) == Some(enemy) && self.struct_alive(s, target)) {
                s.lanes[li].delta = direction as f64 * (strong - weak);
                return;
            }
        }
        let pt = self.phase_type(s, target);
        let live_s = cfg.wave_time_at_structure(pt, strong);
        if cfg.structure_targets_troopers_first {
            match shield.iter_mut().find(|(n, _)| *n == target) {
                Some(e) => {
                    if live_s > e.1 {
                        e.1 = live_s;
                    }
                }
                None => shield.push((target, if live_s > 0.0 { live_s } else { 0.0 })),
            }
        }
        if self.vulnerable(s, target) {
            let t = s.t;
            let alive_share = if cfg.attack(pt).targets == 1.0 { 0.5 } else { 1.0 };
            self.damage(s, target, &|p2| strong * cfg.troopers_per_wave * cfg.trooper_dps(p2, t) * live_s * alive_share);
        }
        s.lanes[li].delta = 0.0;
    }

    // -------------------------------------------------------------- terminal
    pub fn terminal_value(&self, s: &GameState) -> Option<f64> {
        let am_dead = !self.struct_alive(s, self.gmap.end_node[AM]);
        let hk_dead = !self.struct_alive(s, self.gmap.end_node[HK]);
        if am_dead && hk_dead {
            return Some(0.5);
        }
        if hk_dead {
            return Some(1.0);
        }
        if am_dead {
            return Some(0.0);
        }
        let lead = s.team_souls(AM) - s.team_souls(HK);
        if lead.abs() >= self.cfg.lead_threshold(s.t) {
            let p = self.cfg.lead_win_prob(s.t);
            return Some(if lead > 0.0 { p } else { 1.0 - p });
        }
        None
    }

    #[inline]
    pub fn leaf(&self, s: &GameState) -> (f64, f64, f64) {
        self.heur.value(s, &self.gmap, &self.chars, &self.cfg)
    }
}

pub fn fnv_key(k: &[i64]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for x in k {
        for b in x.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}
