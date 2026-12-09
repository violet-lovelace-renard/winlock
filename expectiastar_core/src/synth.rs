//! Port of synth.py play_game / draft / _pick and data.py initial_state / row_from_state.
//! With the same seed and bundle, the generated rows equal Python's.

use crate::json::{py_round, py_sum, Json};
use crate::map::{StructKind, AM, HK};
use crate::pyrand::PyRandom;
use crate::rules::{Action, Bundle};
use crate::state::{GameState, HpLayout, Lane, Player};
use crate::util::InlineVec;
use std::sync::Arc;

pub fn full_phases(b: &Bundle, node: usize) -> Vec<f64> {
    match b.gmap.structure(node) {
        Some(StructKind::End) => b.cfg.end_phases.iter().map(|&ph| b.cfg.structure_hp[ph]).collect(),
        Some(StructKind::Phase(st)) => vec![b.cfg.structure_hp[*st]],
        None => Vec::new(),
    }
}

pub fn initial_state(b: &Bundle, heroes_am: &[String], heroes_hk: &[String]) -> GameState {
    let g = &b.gmap;
    let mut players = InlineVec::new();
    let mut heroes = Vec::new();
    for (i, h) in heroes_am.iter().enumerate() {
        players.push(Player { pid: i as u16, team: AM as u8, hero_idx: b.chars.lookup(h).map(|x| x as u32), node: g.end_node[AM] as u16, souls: 0.0, hp: 1.0, dead: false, busy: 0.0, hp_max: 0.0 });
        heroes.push(h.clone());
    }
    for (j, h) in heroes_hk.iter().enumerate() {
        players.push(Player { pid: (heroes_am.len() + j) as u16, team: HK as u8, hero_idx: b.chars.lookup(h).map(|x| x as u32), node: g.end_node[HK] as u16, souls: 0.0, hp: 1.0, dead: false, busy: 0.0, hp_max: 0.0 });
        heroes.push(h.clone());
    }
    let lanes = (0..g.lanes.len()).map(|li| Lane { lane: li, front: ((g.lanes[li].path.len() - 1) / 2) as i64, delta: 0.0 }).collect();
    let mut items = Vec::new();
    let mut hp = InlineVec::new();
    for team in [AM, HK] {
        for &n in &g.team_structs[team] {
            let ph = full_phases(b, n);
            items.push((n, ph.len()));
            for x in ph {
                hp.push(x);
            }
        }
    }
    let layout = Arc::new(HpLayout::build(g, b.cfg.stype("base_guardian"), &items));
    let mut s = GameState { t: 0.0, players, lanes, hp, layout, heroes: Arc::new(heroes), tick: 0, fight: false,
                            alive: 0, souls_team: [0.0; 2], souls_mean: 0.0, h: 0 };
    s.finalize();
    s
}

pub fn row_from_state(b: &Bundle, s: &GameState) -> Vec<(String, Json)> {
    let cfg = &b.cfg;
    let mut row: Vec<(String, Json)> = vec![("time_s".into(), Json::Num(py_round(s.t * 60.0, 1)))];
    for (pi, p) in s.players.iter().enumerate() {
        let i = p.pid() + 1;
        let hpm = if p.hp_max != 0.0 { p.hp_max } else { cfg.hero_max_hp(p.souls) };
        row.push((format!("p{}_hero", i), Json::Str(s.heroes[pi].clone())));
        row.push((format!("p{}_team", i), Json::Str(if p.team() == AM { "archmother" } else { "hidden_king" }.into())));
        row.push((format!("p{}_node", i), Json::Str(b.gmap.name(p.node()).to_string())));
        row.push((format!("p{}_souls", i), Json::Num(py_round(p.souls, 1))));
        row.push((format!("p{}_hp", i), Json::Num(py_round(p.hp * hpm, 1))));
        row.push((format!("p{}_hp_max", i), Json::Num(py_round(hpm, 1))));
        row.push((format!("p{}_alive", i), Json::Int(if p.dead { 0 } else { 1 })));
        row.push((format!("p{}_respawn_s", i), if p.dead { Json::Num(py_round(p.busy, 1)) } else { Json::Str(String::new()) }));
    }
    for ln in s.lanes.iter() {
        let lane = &b.gmap.lanes[ln.lane];
        let k = cfg.waves_per_tick(s.t);
        for (team, tag) in [(AM, "am"), (HK, "hk")] {
            let sv = k + (if team == AM { ln.delta } else { -ln.delta }).max(0.0);
            row.push((format!("lane_{}_{}_count", lane.name, tag), Json::Num(py_round(sv * cfg.troopers_per_wave, 2))));
            row.push((format!("lane_{}_{}_avg_hp", lane.name, tag), Json::Num(cfg.trooper_max_hp)));
            row.push((format!("lane_{}_{}_node", lane.name, tag), Json::Str(b.gmap.name(lane.path[ln.front as usize]).to_string())));
        }
    }
    for &n in &s.layout.order {
        let sum = py_sum(s.hp_node(n).iter().copied());
        row.push((format!("s_{}_hp", b.gmap.name(n)), Json::Num(py_round(sum, 1))));
    }
    row
}

pub fn draft(b: &Bundle, rng: &mut PyRandom, n: usize, weighted: bool) -> Vec<String> {
    let mut names = b.chars.names.clone();
    let mut weights: Vec<f64> = if weighted { b.chars.pick_weights.clone() } else { vec![1.0; names.len()] };
    let mut picked = Vec::new();
    for _ in 0..n.min(names.len()) {
        let i = rng.choice_index(&weights);
        picked.push(names.remove(i));
        weights.remove(i);
    }
    picked
}

fn pick(scored: &[(f64, Vec<(usize, Action)>)], rng: &mut PyRandom, temp: f64) -> usize {
    if scored.len() == 1 || temp <= 0.0 {
        return 0;
    }
    let top = scored[0].0;
    let t = if temp >= 1e-6 { temp } else { 1e-6 };
    let w: Vec<f64> = scored.iter().map(|(s, _)| ((s - top) / t).exp()).collect();
    rng.choice_index(&w)
}

pub fn play_game(b: &Bundle, rng: &mut PyRandom, team_size: usize, max_minutes: f64, temp: f64, weighted: bool) -> Vec<Vec<(String, Json)>> {
    let heroes = draft(b, rng, 2 * team_size, weighted);
    let n = team_size.min(heroes.len());
    let mut s = initial_state(b, &heroes[..n], &heroes[n..]);
    let mut rows = Vec::new();
    let win: i64;
    loop {
        rows.push(row_from_state(b, &s));
        if let Some(tv) = b.terminal_value(&s) {
            win = if tv >= 1.0 || (0.0 < tv && tv < 1.0 && rng.random() < tv) { 1 } else { 0 };
            break;
        }
        if s.t >= max_minutes {
            win = if s.team_souls(AM) > s.team_souls(HK) { 1 } else { 0 };
            break;
        }
        let mut moves: Vec<Option<Action>> = vec![None; s.players.len()];
        let jm = b.joint_moves(&s, AM);
        let k = pick(&jm, rng, temp);
        for (i, a) in &jm[k].1 {
            moves[*i] = Some(*a);
        }
        let jm = b.joint_moves(&s, HK);
        let k = pick(&jm, rng, temp);
        for (i, a) in &jm[k].1 {
            moves[*i] = Some(*a);
        }
        let pl = b.plan(&s, &moves);
        let out = b.sample_outcome(&s, &pl, rng);
        s = b.apply(&s, &pl, &out);
    }
    for r in rows.iter_mut() {
        r.push(("am_win".into(), Json::Int(win)));
    }
    rows
}

pub fn generate(b: &Bundle, n_games: usize, seed: u64, team_size: usize, max_minutes: f64, temp: f64, weighted: bool) -> Json {
    let mut rng = PyRandom::new(seed);
    let mut all = Vec::new();
    for _ in 0..n_games {
        for r in play_game(b, &mut rng, team_size, max_minutes, temp, weighted) {
            all.push(Json::Obj(r));
        }
    }
    Json::Arr(all)
}
