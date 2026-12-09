//! ExpectiAStar core in Rust, called from Python through a small C interface (ctypes):
//!
//!   eac_bundle_new(bundle_json) -> handle      (NULL on error, see eac_last_error)
//!   eac_call(handle, request_json) -> json     (free with eac_string_free)
//!   eac_bundle_free(handle)
//!
//! Requests are {"op": ..., ...}. Ops: alphabeta, bestfirst, synth, and helpers used to check the
//! port against the Python reference (heuristic, player_actions, joint_moves, step, terminal,
//! loss, win_prob). Calls release no shared state, so several Python threads can call at once.

pub mod alphabeta;
pub mod bestfirst;
pub mod config;
pub mod json;
pub mod map;
pub mod models;
pub mod pyrand;
pub mod rules;
pub mod state;
pub mod synth;
pub mod util;

use json::{obj, Json};
use rules::{Action, Bundle, Kind};
use state::{GameState, HpLayout, Lane, Player};
use std::sync::Arc;
use util::InlineVec;
use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};

// ---------------------------------------------------------------------- bundle / state I/O
pub fn bundle_from_json(j: &Json) -> Result<Bundle, String> {
    let cfg = config::Config::from_json(j.req("config")?)?;
    let gmap = {
        let c = &cfg;
        map::GameMap::from_json(j.req("map")?, &|s: &str| c.stype(s))?
    };
    Ok(Bundle {
        chars: models::CharacterTable::from_json(j.req("chars")?)?,
        fight: models::FightModel::from_json(j.req("fight")?)?,
        loss: models::LossModel::from_json(j.req("loss")?)?,
        heur: models::Heuristic::from_json(j.req("heur")?)?,
        cfg,
        gmap,
    })
}

pub fn state_from_json(b: &Bundle, j: &Json) -> Result<GameState, String> {
    let node = |n: &Json| -> Result<usize, String> {
        let s = n.str()?;
        b.gmap.index.get(s).copied().ok_or_else(|| format!("unknown node '{}'", s))
    };
    let mut players = InlineVec::new();
    let mut heroes = Vec::new();
    let parr = j.req("players")?.arr()?;
    if parr.len() > state::MAXP {
        return Err(format!("at most {} players are supported", state::MAXP));
    }
    for p in parr {
        let pid = p.req("pid")?.i64()?;
        if pid < 0 || pid as usize >= state::MAXP {
            return Err(format!("player ids must be 0..{}", state::MAXP - 1));
        }
        let hero = p.req("hero")?.str()?.to_string();
        let hero_idx = match p.get("hero_key") {
            Some(Json::Str(k)) => b.chars.keys.get(k).copied(),
            _ => b.chars.lookup(&hero),
        };
        heroes.push(hero);
        players.push(Player {
            pid: p.req("pid")?.i64()? as u16,
            team: p.req("team")?.i64()? as u8,
            hero_idx: hero_idx.map(|x| x as u32),
            node: node(p.req("node")?)? as u16,
            souls: p.req("souls")?.f64()?,
            hp: p.req("hp")?.f64()?,
            dead: p.req("dead")?.bool()?,
            busy: p.req("busy")?.f64()?,
            hp_max: p.f64_or("hp_max", 0.0),
        });
    }
    let mut lanes = InlineVec::new();
    if j.req("lanes")?.arr()?.len() > state::MAXL {
        return Err(format!("at most {} lanes are supported", state::MAXL));
    }
    for l in j.req("lanes")?.arr()? {
        let name = l.req("name")?.str()?;
        let li = b.gmap.lanes.iter().position(|x| x.name == name).ok_or_else(|| format!("unknown lane '{}'", name))?;
        lanes.push(Lane { lane: li, front: l.req("front")?.i64()?, delta: l.req("delta")?.f64()? });
    }
    let mut items = Vec::new();
    let mut hp = InlineVec::new();
    for e in j.req("struct_hp")?.arr()? {
        let e = e.arr()?;
        let n = node(&e[0])?;
        let v = e[1].f64_vec()?;
        if items.len() >= state::MAXH {
            return Err(format!("at most {} structures are supported", state::MAXH));
        }
        items.push((n, v.len()));
        for x in v {
            if hp.len() >= state::MAXH {
                return Err(format!("at most {} structure phases are supported", state::MAXH));
            }
            hp.push(x);
        }
    }
    let mut s = GameState {
        t: j.req("t")?.f64()?,
        players,
        lanes,
        hp,
        layout: Arc::new(HpLayout::build(&b.gmap, b.cfg.stype("base_guardian"), &items)),
        heroes: Arc::new(heroes),
        tick: j.i64_or("tick", 0),
        fight: j.bool_or("fight", false),
        alive: 0,
        souls_team: [0.0; 2],
        souls_mean: 0.0,
        h: 0,
    };
    s.finalize();
    Ok(s)
}

pub fn state_to_json(b: &Bundle, s: &GameState) -> Json {
    obj(vec![
        ("t", Json::Num(s.t)),
        ("tick", Json::Int(s.tick)),
        ("fight", Json::Bool(s.fight)),
        (
            "players",
            Json::Arr(
                s.players
                    .iter()
                    .enumerate()
                    .map(|(i, p)| {
                        obj(vec![
                            ("pid", Json::Int(p.pid() as i64)),
                            ("team", Json::Int(p.team() as i64)),
                            ("hero", Json::Str(s.heroes[i].clone())),
                            ("node", Json::Str(b.gmap.name(p.node()).into())),
                            ("souls", Json::Num(p.souls)),
                            ("hp", Json::Num(p.hp)),
                            ("dead", Json::Bool(p.dead)),
                            ("busy", Json::Num(p.busy)),
                            ("hp_max", Json::Num(p.hp_max)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            "lanes",
            Json::Arr(
                s.lanes
                    .iter()
                    .map(|l| obj(vec![("name", Json::Str(b.gmap.lanes[l.lane].name.clone())), ("front", Json::Int(l.front)), ("delta", Json::Num(l.delta))]))
                    .collect(),
            ),
        ),
        (
            "struct_hp",
            Json::Arr(
                s.layout
                    .order
                    .iter()
                    .map(|&n| Json::Arr(vec![Json::Str(b.gmap.name(n).into()), Json::Arr(s.hp_node(n).iter().map(|h| Json::Num(*h)).collect())]))
                    .collect(),
            ),
        ),
    ])
}

fn action_to_json(b: &Bundle, a: &Action) -> Json {
    Json::Arr(vec![Json::Str(a.kind.name().into()), Json::Str(b.gmap.name(a.dest).into()), Json::Int(a.hops)])
}

fn action_from_json(b: &Bundle, j: &Json) -> Result<Action, String> {
    let v = j.arr()?;
    Ok(Action {
        kind: Kind::from_name(v[0].str()?).ok_or("bad action kind")?,
        dest: *b.gmap.index.get(v[1].str()?).ok_or("bad action node")?,
        hops: v[2].i64()?,
    })
}

/// {"pid": [kind, node, hops], ...} -> per player index
fn moves_from_json(b: &Bundle, s: &GameState, j: &Json) -> Result<rules::Moves, String> {
    let mut m: rules::Moves = InlineVec::filled(s.players.len(), None);
    for (pid, a) in j.obj()? {
        let pid: usize = pid.parse().map_err(|_| "bad pid")?;
        let i = s.player_index(pid);
        m[i] = Some(action_from_json(b, a)?);
    }
    Ok(m)
}

// ---------------------------------------------------------------------- dispatcher
pub fn call(b: &Bundle, req: &Json) -> Result<Json, String> {
    let op = req.req("op")?.str()?;
    match op {
        "alphabeta" => {
            let s = state_from_json(b, req.req("state")?)?;
            let p = alphabeta::AbParams::from_json(req.get("params").unwrap_or(&Json::Null));
            Ok(alphabeta::AlphaBeta::new(b, p).search(&s))
        }
        "bestfirst" => {
            let s = state_from_json(b, req.req("state")?)?;
            let p = bestfirst::BfParams::from_json(req.get("params").unwrap_or(&Json::Null));
            Ok(bestfirst::search(b, &s, &p))
        }
        "synth" => Ok(synth::generate(
            b,
            req.i64_or("n_games", 40) as usize,
            req.i64_or("seed", 0) as u64,
            req.i64_or("team_size", 6) as usize,
            req.f64_or("max_minutes", 50.0),
            req.f64_or("temp", 150.0),
            req.bool_or("weighted_draft", true),
        )),
        "heuristic" => {
            let s = state_from_json(b, req.req("state")?)?;
            let (p, lo, hi) = b.leaf(&s);
            let f = b.heur.features(&s, &b.gmap, &b.chars, &b.cfg);
            Ok(obj(vec![("value", Json::Arr(vec![Json::Num(p), Json::Num(lo), Json::Num(hi)])), ("features", Json::Arr(f.iter().map(|x| Json::Num(*x)).collect()))]))
        }
        "player_actions" => {
            let s = state_from_json(b, req.req("state")?)?;
            let i = s.player_index(req.req("pid")?.i64()? as usize);
            Ok(Json::Arr(b.player_actions(&s, i).iter().map(|(sc, a)| Json::Arr(vec![Json::Num(*sc), action_to_json(b, a)])).collect()))
        }
        "joint_moves" => {
            let s = state_from_json(b, req.req("state")?)?;
            let jm = b.joint_moves(&s, req.req("team")?.i64()? as usize);
            Ok(Json::Arr(
                jm.iter()
                    .map(|(sc, mv)| {
                        Json::Arr(vec![Json::Num(*sc), Json::Obj(mv.iter().map(|(i, a)| (s.players[*i].pid().to_string(), action_to_json(b, a))).collect())])
                    })
                    .collect(),
            ))
        }
        "step" => {
            let s = state_from_json(b, req.req("state")?)?;
            let moves = moves_from_json(b, &s, req.req("moves")?)?;
            let pl = b.plan(&s, &moves);
            let outs = b.outcomes(&s, &pl, None);
            let fights = Json::Arr(pl.fights.iter().map(|f| obj(vec![("node", Json::Str(b.gmap.name(f.node).into())), ("p_a", Json::Num(f.p_a))])).collect());
            let branches = Json::Arr(outs.iter().map(|(pr, o)| obj(vec![("prob", Json::Num(*pr)), ("state", state_to_json(b, &b.apply(&s, &pl, o)))])).collect());
            Ok(obj(vec![("fights", fights), ("branches", branches)]))
        }
        "terminal" => {
            let s = state_from_json(b, req.req("state")?)?;
            Ok(match b.terminal_value(&s) {
                Some(v) => Json::Num(v),
                None => Json::Null,
            })
        }
        "loss" => {
            let h = req.req("h")?.f64()?;
            let t = req.req("t")?.f64()?;
            Ok(Json::Arr(vec![Json::Num(b.loss.p_die(h, t)), Json::Num(b.loss.survive_hp(h, t))]))
        }
        "win_prob" => {
            let t = req.req("t")?.f64()?;
            let idx = b.chars.lookup(req.req("hero")?.str()?);
            Ok(Json::Num(b.chars.win_prob(idx, t)))
        }
        _ => Err(format!("unknown op '{}'", op)),
    }
}

// ---------------------------------------------------------------------- C interface
thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_error(e: &str) {
    LAST_ERROR.with(|c| *c.borrow_mut() = CString::new(e.replace('\0', " ")).unwrap());
}

fn to_c(s: String) -> *mut c_char {
    CString::new(s.replace('\0', " ")).unwrap().into_raw()
}

/// # Safety
/// `json` must be a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn eac_bundle_new(json_ptr: *const c_char) -> *mut Bundle {
    let r = std::panic::catch_unwind(|| {
        let s = CStr::from_ptr(json_ptr).to_str().map_err(|e| e.to_string())?;
        let j = json::parse(s)?;
        bundle_from_json(&j)
    });
    match r {
        Ok(Ok(b)) => Box::into_raw(Box::new(b)),
        Ok(Err(e)) => {
            set_error(&e);
            std::ptr::null_mut()
        }
        Err(_) => {
            set_error("panic while building the bundle");
            std::ptr::null_mut()
        }
    }
}

/// # Safety
/// `b` must come from eac_bundle_new and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn eac_bundle_free(b: *mut Bundle) {
    if !b.is_null() {
        drop(Box::from_raw(b));
    }
}

/// Returns {"ok": result} or {"error": message}. Free the string with eac_string_free.
/// # Safety
/// `b` must be a live bundle and `req` a valid NUL-terminated UTF-8 string.
#[no_mangle]
pub unsafe extern "C" fn eac_call(b: *const Bundle, req: *const c_char) -> *mut c_char {
    let r = std::panic::catch_unwind(|| {
        let s = CStr::from_ptr(req).to_str().map_err(|e| e.to_string())?;
        let j = json::parse(s)?;
        call(&*b, &j)
    });
    let out = match r {
        Ok(Ok(v)) => obj(vec![("ok", v)]),
        Ok(Err(e)) => obj(vec![("error", Json::Str(e))]),
        Err(p) => {
            let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "panic".into());
            obj(vec![("error", Json::Str(format!("panic: {}", msg)))])
        }
    };
    to_c(out.dump())
}

/// # Safety
/// `s` must come from eac_call.
#[no_mangle]
pub unsafe extern "C" fn eac_string_free(s: *mut c_char) {
    if !s.is_null() {
        drop(CString::from_raw(s));
    }
}

#[no_mangle]
pub extern "C" fn eac_last_error() -> *const c_char {
    LAST_ERROR.with(|c| c.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn eac_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}
