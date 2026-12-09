//! Port of search.py (ExpectiAStar): best-first interval search with iterative deepening,
//! quiescence, transposition table and principal variation.

use crate::json::{obj, py_round, py_sum, Json};
use crate::map::{AM, HK};
use crate::rules::{Bundle, Moves};
use crate::state::{GameState, Key};
use crate::util::{fxmap, FxMap, InlineVec, Interner};
use std::time::{Duration, Instant};

const EPS: f64 = 1e-12;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum NK {
    Dec1,
    Dec2,
    Chance,
}

struct SNode {
    kind: NK,
    team: Option<usize>,
    state: usize, // index into Tree::states
    moves: Moves,
    children: Vec<usize>,
    probs: Vec<f64>,
    l: f64,
    u: f64,
    v: f64,
    prior: f64,
    expanded: bool,
    frozen: bool,
    parents: Vec<usize>,
    depth: i64,
}

#[derive(Clone, Debug)]
pub struct BfParams {
    pub horizon: i64,
    pub budget: i64,
    pub eps: f64,
    pub stop_when_decided: bool,
    pub time_limit: Option<f64>,
    pub quiescence: i64,
    pub deepen_step: i64,
    pub exact: bool, // true: identify positions by full key (bit-identical to Python); false: 128-bit hash
}

impl BfParams {
    pub fn from_json(j: &Json) -> BfParams {
        BfParams {
            horizon: j.i64_or("horizon", 6),
            budget: j.i64_or("budget", 1500),
            eps: j.f64_or("eps", 0.02),
            stop_when_decided: j.bool_or("stop_when_decided", false),
            time_limit: match j.get("time_limit") {
                None | Some(Json::Null) => None,
                Some(v) => v.f64().ok(),
            },
            quiescence: j.i64_or("quiescence", 2),
            deepen_step: j.i64_or("deepen_step", 2),
            exact: j.bool_or("exact", false),
        }
    }
}

struct Tree<'a> {
    b: &'a Bundle,
    nodes: Vec<SNode>,
    states: Vec<GameState>,
    keys: Interner,
    kbuf: Box<Key>,
    tt: FxMap<(u128, i64), usize>,
    exact: bool,
    horizon: i64,
    quiescence: i64,
}

impl<'a> Tree<'a> {
    fn new_node(&mut self, kind: NK, team: Option<usize>, state: usize, depth: i64, moves: Moves, prior: f64) -> usize {
        self.nodes.push(SNode {
            kind,
            team,
            state,
            moves,
            children: Vec::new(),
            probs: Vec::new(),
            l: 0.0,
            u: 1.0,
            v: 0.5,
            prior,
            expanded: false,
            frozen: false,
            parents: Vec::new(),
            depth,
        });
        self.nodes.len() - 1
    }

    fn make_tick_node(&mut self, state: GameState, depth: i64) -> usize {
        let id = if self.exact {
            state.key_into(&mut self.kbuf);
            self.keys.id(&self.kbuf) as u128
        } else {
            state.h
        };
        let key = (id, depth);
        if let Some(&n) = self.tt.get(&key) {
            return n;
        }
        let first = if state.tick % 2 == 0 { AM } else { HK };
        self.states.push(state);
        let si = self.states.len() - 1;
        let np = self.states[si].players.len();
        let n = self.new_node(NK::Dec1, Some(first), si, depth, InlineVec::filled(np, None), 0.0);
        let tv = self.b.terminal_value(&self.states[si]);
        match tv {
            Some(v) => {
                let nd = &mut self.nodes[n];
                nd.l = v;
                nd.u = v;
                nd.v = v;
                nd.frozen = true;
            }
            None => {
                let (p, lo, hi) = self.b.leaf(&self.states[si]);
                let unstable = self.states[si].unstable(self.b.gmap.info.len());
                let nd = &mut self.nodes[n];
                nd.l = lo;
                nd.u = hi;
                nd.v = p;
                let h = self.horizon;
                if depth >= h + self.quiescence || (depth >= h && !unstable) {
                    nd.frozen = true;
                }
            }
        }
        self.tt.insert(key, n);
        n
    }

    fn link(&mut self, parent: usize, child: usize, prob: f64) {
        self.nodes[parent].children.push(child);
        self.nodes[parent].probs.push(prob);
        self.nodes[child].parents.push(parent);
    }

    fn expand(&mut self, n: usize) {
        let kind = self.nodes[n].kind;
        let si = self.nodes[n].state;
        match kind {
            NK::Dec1 => {
                let team = self.nodes[n].team.unwrap();
                let jm = self.b.joint_moves(&self.states[si], team);
                let np = self.states[si].players.len();
                let depth = self.nodes[n].depth;
                let (l, u, v) = (self.nodes[n].l, self.nodes[n].u, self.nodes[n].v);
                for (score, mv) in jm {
                    let mut moves: Moves = InlineVec::filled(np, None);
                    for (i, a) in mv {
                        moves[i] = Some(a);
                    }
                    let c = self.new_node(NK::Dec2, Some(1 - team), si, depth, moves, score);
                    self.nodes[c].l = l;
                    self.nodes[c].u = u;
                    self.nodes[c].v = v;
                    self.link(n, c, 1.0);
                }
            }
            NK::Dec2 => {
                let team = self.nodes[n].team.unwrap();
                let jm = self.b.joint_moves(&self.states[si], team);
                let depth = self.nodes[n].depth;
                for (score, mv) in jm {
                    let mut moves = self.nodes[n].moves;
                    for (i, a) in mv {
                        moves[i] = Some(a);
                    }
                    let c = self.new_node(NK::Chance, None, si, depth, moves, score);
                    self.link(n, c, 1.0);
                    self.expand_chance(c);
                }
            }
            NK::Chance => self.expand_chance(n),
        }
        self.nodes[n].expanded = true;
        self.recompute(n);
    }

    fn expand_chance(&mut self, c: usize) {
        if self.nodes[c].expanded {
            return;
        }
        let si = self.nodes[c].state;
        let moves = self.nodes[c].moves;
        let depth = self.nodes[c].depth;
        let pl = self.b.plan(&self.states[si], &moves);
        let outs = self.b.outcomes(&self.states[si], &pl, None);
        for (prob, out) in outs {
            let ns = self.b.apply(&self.states[si], &pl, &out);
            let child = self.make_tick_node(ns, depth + 1);
            self.link(c, child, prob);
        }
        self.nodes[c].expanded = true;
        self.recompute(c);
    }

    fn recompute(&mut self, n: usize) -> bool {
        if self.nodes[n].children.is_empty() {
            return false;
        }
        let old = (self.nodes[n].l, self.nodes[n].u, self.nodes[n].v, self.nodes[n].frozen);
        let (mut l, mut u, mut v);
        let nd = &self.nodes[n];
        if nd.kind == NK::Chance {
            l = py_sum(nd.probs.iter().zip(&nd.children).map(|(p, &c)| p * self.nodes[c].l));
            u = py_sum(nd.probs.iter().zip(&nd.children).map(|(p, &c)| p * self.nodes[c].u));
            v = py_sum(nd.probs.iter().zip(&nd.children).map(|(p, &c)| p * self.nodes[c].v));
        } else {
            let is_max = nd.team == Some(AM);
            let c0 = nd.children[0];
            l = self.nodes[c0].l;
            u = self.nodes[c0].u;
            v = self.nodes[c0].v;
            for &c in &nd.children[1..] {
                let cn = &self.nodes[c];
                if is_max {
                    if cn.l > l { l = cn.l; }
                    if cn.u > u { u = cn.u; }
                    if cn.v > v { v = cn.v; }
                } else {
                    if cn.l < l { l = cn.l; }
                    if cn.u < u { u = cn.u; }
                    if cn.v < v { v = cn.v; }
                }
            }
        }
        let all_frozen = nd.children.iter().all(|&c| self.nodes[c].frozen);
        let nd = &mut self.nodes[n];
        nd.l = l;
        nd.u = u;
        nd.v = v;
        nd.frozen = nd.frozen || all_frozen;
        old != (nd.l, nd.u, nd.v, nd.frozen)
    }

    fn backup(&mut self, n: usize) {
        let mut stack: Vec<usize> = self.nodes[n].parents.clone();
        while let Some(m) = stack.pop() {
            if self.recompute(m) {
                stack.extend(self.nodes[m].parents.iter().copied());
            }
        }
    }

    fn select(&mut self, root: usize) -> Option<usize> {
        let mut n = root;
        while self.nodes[n].expanded {
            let nd = &self.nodes[n];
            let pick: Option<usize>;
            if nd.kind != NK::Chance {
                if nd.team == Some(AM) {
                    let mut best_l = f64::NEG_INFINITY;
                    for &c in &nd.children {
                        if self.nodes[c].l > best_l { best_l = self.nodes[c].l; }
                    }
                    let mut p: Option<usize> = None;
                    for &c in &nd.children {
                        let cn = &self.nodes[c];
                        if cn.frozen || !(cn.u >= best_l - EPS && cn.u - cn.l > EPS) { continue; }
                        match p {
                            None => p = Some(c),
                            Some(b) => {
                                let bn = &self.nodes[b];
                                if (cn.u, cn.prior) > (bn.u, bn.prior) { p = Some(c); }
                            }
                        }
                    }
                    pick = p;
                } else {
                    let mut best_u = f64::INFINITY;
                    for &c in &nd.children {
                        if self.nodes[c].u < best_u { best_u = self.nodes[c].u; }
                    }
                    let mut p: Option<usize> = None;
                    for &c in &nd.children {
                        let cn = &self.nodes[c];
                        if cn.frozen || !(cn.l <= best_u + EPS && cn.u - cn.l > EPS) { continue; }
                        match p {
                            None => p = Some(c),
                            Some(b) => {
                                let bn = &self.nodes[b];
                                if (cn.l, -cn.prior) < (bn.l, -bn.prior) { p = Some(c); }
                            }
                        }
                    }
                    pick = p;
                }
            } else {
                let mut p: Option<(f64, f64, usize)> = None;
                for (pr, &c) in nd.probs.iter().zip(&nd.children) {
                    let cn = &self.nodes[c];
                    if cn.frozen || !(cn.u - cn.l > EPS) { continue; }
                    let k = (pr * (cn.u - cn.l), *pr);
                    match p {
                        None => p = Some((k.0, k.1, c)),
                        Some((a, b, _)) => {
                            if k > (a, b) { p = Some((k.0, k.1, c)); }
                        }
                    }
                }
                pick = p.map(|x| x.2);
            }
            match pick {
                None => {
                    self.nodes[n].frozen = true;
                    self.backup(n);
                    return None;
                }
                Some(c) => n = c,
            }
        }
        Some(n)
    }

    fn principal_variation(&self, root: usize, max_ticks: usize) -> Vec<Json> {
        let mut line = Vec::new();
        let mut n = Some(root);
        while let Some(ni) = n {
            let nd = &self.nodes[ni];
            if nd.children.is_empty() || line.len() >= max_ticks {
                break;
            }
            if nd.kind == NK::Chance {
                let mut bi = 0;
                for k in 1..nd.children.len() {
                    if nd.probs[k] > nd.probs[bi] { bi = k; }
                }
                n = Some(nd.children[bi]);
                continue;
            }
            let pick = self.pick_by_v(ni);
            if nd.kind == NK::Dec2 {
                let pn = &self.nodes[pick];
                let s = &self.states[nd.state];
                let mut ms: Vec<(usize, String)> = Vec::new();
                for (i, m) in pn.moves.iter().enumerate() {
                    if let Some(a) = m {
                        ms.push((s.players[i].pid(), format!("{}->{}", a.kind.name(), self.b.gmap.name(a.dest))));
                    }
                }
                ms.sort_by_key(|x| x.0);
                line.push(obj(vec![
                    ("minute", Json::Num(py_round(s.t, 1))),
                    ("P(Archmother)", Json::Num(py_round(pn.v, 3))),
                    ("moves", Json::Obj(ms.into_iter().map(|(pid, m)| (pid.to_string(), Json::Str(m))).collect())),
                ]));
            }
            n = Some(pick);
        }
        line
    }

    fn pick_by_v(&self, n: usize) -> usize {
        let nd = &self.nodes[n];
        let is_max = nd.team == Some(AM);
        let mut best = nd.children[0];
        for &c in &nd.children[1..] {
            let better = if is_max { self.nodes[c].v > self.nodes[best].v } else { self.nodes[c].v < self.nodes[best].v };
            if better { best = c; }
        }
        best
    }
}

pub fn search(b: &Bundle, state: &GameState, p: &BfParams) -> Json {
    let start = Instant::now();
    let deadline = p.time_limit.map(|t| start + Duration::from_secs_f64(t));
    let mut left = p.budget;
    let mut best: Option<(Tree, usize, i64)> = None;
    let mut h = p.deepen_step.min(p.horizon);
    loop {
        let mut tree = Tree { b, nodes: Vec::new(), states: Vec::new(), keys: Interner::new(), kbuf: Box::new(Key::new()), tt: fxmap(), exact: p.exact, horizon: h, quiescence: p.quiescence };
        let root = tree.make_tick_node(state.clone(), 0);
        let budget = left;
        let (mut expansions, mut guard) = (0i64, 0i64);
        let mut completed = true;
        while guard < budget * 20 {
            guard += 1;
            let r = &tree.nodes[root];
            if r.frozen || r.u - r.l < p.eps {
                break;
            }
            if p.stop_when_decided && (r.l > 0.5 || r.u < 0.5) {
                break;
            }
            if expansions >= budget || deadline.map_or(false, |d| Instant::now() > d) {
                completed = false;
                break;
            }
            let leaf = match tree.select(root) {
                None => continue,
                Some(l) => l,
            };
            tree.expand(leaf);
            tree.backup(leaf);
            expansions += 1;
        }
        left -= expansions;
        if completed || best.is_none() {
            best = Some((tree, root, h));
        }
        if h >= p.horizon || left <= 0 || deadline.map_or(false, |d| Instant::now() > d) {
            break;
        }
        h = (h + p.deepen_step).min(p.horizon);
    }
    let (tree, root, depth) = best.unwrap();
    let r = &tree.nodes[root];
    let (lo, hi) = (r.l, r.u);
    let pt = r.v.max(lo).min(hi);
    let mut moves = Vec::new();
    if !r.children.is_empty() {
        let pick = tree.pick_by_v(root);
        let s = &tree.states[r.state];
        for (i, m) in tree.nodes[pick].moves.iter().enumerate() {
            if let Some(a) = m {
                moves.push((s.players[i].pid().to_string(), Json::Str(format!("{}->{}", a.kind.name(), b.gmap.name(a.dest)))));
            }
        }
    }
    let pv = tree.principal_variation(root, 12);
    obj(vec![
        ("p_archmother", Json::Num(pt)),
        ("low", Json::Num(lo)),
        ("high", Json::Num(hi)),
        ("confidence", Json::Num(1.0 - (hi - lo))),
        ("decided", Json::Bool(lo > 0.5 || hi < 0.5)),
        ("favoured", Json::Str(if pt >= 0.5 { "Archmother" } else { "Hidden King" }.into())),
        ("expansions", Json::Int(p.budget - left)),
        ("depth", Json::Int(depth)),
        ("seconds", Json::Num(start.elapsed().as_secs_f64())),
        ("best_moves", Json::Obj(moves)),
        ("pv", Json::Arr(pv)),
    ])
}
