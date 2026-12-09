//! Port of config.py: fixed rules and fitted equations. Read from Python's Config.to_dict().

use crate::json::Json;

pub fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

#[derive(Clone, Debug)]
pub struct Attack {
    pub dps: f64,
    pub pct_dps: f64,
    pub targets: f64,
    pub burst: f64,
    pub burst_pct: f64,
    pub burst_n: f64,
    pub aoe: bool,
    pub delay: f64,
}

/// Structure phase types ("lane_guardian", "walker", ...) are indices into `stype_names`.
#[derive(Clone, Debug)]
pub struct Config {
    pub tick_s: f64,
    pub travel_s_per_hop: f64,
    pub fight_s: f64,
    pub fountain_s: f64,
    pub max_hops: i64,
    pub trooper_souls_base: f64,
    pub trooper_souls_slope: f64,
    pub troopers_per_wave: f64,
    pub wave_interval_steps: Vec<(f64, f64)>,
    pub kill_base: f64,
    pub kill_slope: f64,
    pub kill_cap: f64,
    pub clear_self_loss: f64,
    pub alpha_deny: f64,
    pub expected_souls_a: f64,
    pub expected_souls_b: f64,
    pub respawn_base: f64,
    pub respawn_slope: f64,
    pub respawn_cap: f64,
    pub death_hp_frac: f64,
    pub p_death_base: f64,
    pub p_death_slope: f64,
    pub p_death_max: f64,
    pub dive_base_win: f64,
    pub hero_dps_a: f64,
    pub hero_dps_b: f64,
    pub stype_names: Vec<String>,
    pub structure_hp: Vec<f64>,
    pub trooper_dps_base: Vec<f64>,
    pub bullet_resist: Vec<f64>, // 0.0 where Python's dict has no entry
    pub structure_attack: Vec<Option<Attack>>,
    pub end_phases: Vec<usize>,
    pub trooper_hp: f64,
    pub hero_hp_base: f64,
    pub hero_hp_per_1k_souls: f64,
    pub structure_targets_troopers_first: bool,
    pub unmodelled_income_share: f64,
    pub lead_t0: f64,
    pub lead_base: f64,
    pub lead_slope: f64,
    pub lead_p0: f64,
    pub lead_p_slope: f64,
    pub lead_p_cap: f64,
    pub trooper_max_hp: f64,
    pub struct_souls_per_hp: f64,
    pub max_actions_per_player: usize,
    pub max_joint_moves: usize,
    pub max_chance_outcomes: usize,
    pub engage_bias: f64,
    // type indices used by formulas
    pub st_patron: Option<usize>,
    pub st_weakened_patron: Option<usize>,
    pub st_lane_guardian: Option<usize>,
    pub st_walker: Option<usize>,
}

impl Config {
    pub fn from_json(j: &Json) -> Result<Config, String> {
        let f = |k: &str| -> Result<f64, String> { j.req(k)?.f64().map_err(|e| format!("{}: {}", k, e)) };
        // collect every structure type name mentioned anywhere
        let mut names: Vec<String> = Vec::new();
        let add = |n: &str, names: &mut Vec<String>| {
            if !names.iter().any(|x| x == n) {
                names.push(n.to_string());
            }
        };
        for key in ["structure_hp", "trooper_dps_base", "bullet_resist", "structure_attack"] {
            if let Some(Json::Obj(items)) = j.get(key) {
                for (k, _) in items {
                    add(k, &mut names);
                }
            }
        }
        for p in j.req("end_phases")?.arr()? {
            add(p.str()?, &mut names);
        }
        let idx = |n: &str, names: &Vec<String>| names.iter().position(|x| x == n);
        let table = |key: &str, default: Option<f64>, names: &Vec<String>| -> Result<Vec<f64>, String> {
            let o = j.req(key)?.obj()?;
            names
                .iter()
                .map(|n| match o.iter().find(|(k, _)| k == n) {
                    Some((_, v)) => v.f64(),
                    None => default.ok_or_else(|| format!("{} has no entry for '{}'", key, n)),
                })
                .collect()
        };
        let structure_hp = table("structure_hp", Some(f64::NAN), &names)?;
        let trooper_dps_base = table("trooper_dps_base", Some(f64::NAN), &names)?;
        let bullet_resist = table("bullet_resist", Some(0.0), &names)?;
        let sa = j.req("structure_attack")?.obj()?;
        let structure_attack = names
            .iter()
            .map(|n| {
                sa.iter().find(|(k, _)| k == n).map(|(_, a)| Attack {
                    dps: a.f64_or("dps", 0.0),
                    pct_dps: a.f64_or("pct_dps", 0.0),
                    targets: a.f64_or("targets", 1.0),
                    burst: a.f64_or("burst", 0.0),
                    burst_pct: a.f64_or("burst_pct", 0.0),
                    burst_n: a.f64_or("burst_n", 0.0),
                    aoe: a.bool_or("aoe", false),
                    delay: a.f64_or("delay", 0.0),
                })
            })
            .collect();
        let end_phases = j
            .req("end_phases")?
            .arr()?
            .iter()
            .map(|p| Ok(idx(p.str()?, &names).unwrap()))
            .collect::<Result<Vec<usize>, String>>()?;
        let wis = j
            .req("wave_interval_steps")?
            .arr()?
            .iter()
            .map(|s| {
                let v = s.f64_vec()?;
                Ok((v[0], v[1]))
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(Config {
            tick_s: f("tick_s")?,
            travel_s_per_hop: f("travel_s_per_hop")?,
            fight_s: f("fight_s")?,
            fountain_s: f("fountain_s")?,
            max_hops: j.req("max_hops")?.i64()?,
            trooper_souls_base: f("trooper_souls_base")?,
            trooper_souls_slope: f("trooper_souls_slope")?,
            troopers_per_wave: f("troopers_per_wave")?,
            wave_interval_steps: wis,
            kill_base: f("kill_base")?,
            kill_slope: f("kill_slope")?,
            kill_cap: f("kill_cap")?,
            clear_self_loss: f("clear_self_loss")?,
            alpha_deny: f("alpha_deny")?,
            expected_souls_a: f("expected_souls_a")?,
            expected_souls_b: f("expected_souls_b")?,
            respawn_base: f("respawn_base")?,
            respawn_slope: f("respawn_slope")?,
            respawn_cap: f("respawn_cap")?,
            death_hp_frac: f("death_hp_frac")?,
            p_death_base: f("p_death_base")?,
            p_death_slope: f("p_death_slope")?,
            p_death_max: f("p_death_max")?,
            dive_base_win: f("dive_base_win")?,
            hero_dps_a: f("hero_dps_a")?,
            hero_dps_b: f("hero_dps_b")?,
            st_patron: idx("patron", &names),
            st_weakened_patron: idx("weakened_patron", &names),
            st_lane_guardian: idx("lane_guardian", &names),
            st_walker: idx("walker", &names),
            stype_names: names,
            structure_hp,
            trooper_dps_base,
            bullet_resist,
            structure_attack,
            end_phases,
            trooper_hp: f("trooper_hp")?,
            hero_hp_base: f("hero_hp_base")?,
            hero_hp_per_1k_souls: f("hero_hp_per_1k_souls")?,
            structure_targets_troopers_first: j.req("structure_targets_troopers_first")?.bool()?,
            unmodelled_income_share: f("unmodelled_income_share")?,
            lead_t0: f("lead_t0")?,
            lead_base: f("lead_base")?,
            lead_slope: f("lead_slope")?,
            lead_p0: f("lead_p0")?,
            lead_p_slope: f("lead_p_slope")?,
            lead_p_cap: f("lead_p_cap")?,
            trooper_max_hp: f("trooper_max_hp")?,
            struct_souls_per_hp: f("struct_souls_per_hp")?,
            max_actions_per_player: {
                let k = j.req("max_actions_per_player")?.i64()?;
                if !(1..=32).contains(&k) {
                    return Err("max_actions_per_player must be between 1 and 32".into());
                }
                k as usize
            },
            max_joint_moves: j.req("max_joint_moves")?.i64()? as usize,
            max_chance_outcomes: j.req("max_chance_outcomes")?.i64()? as usize,
            engage_bias: f("engage_bias")?,
        })
    }

    pub fn stype(&self, name: &str) -> Option<usize> {
        self.stype_names.iter().position(|x| x == name)
    }

    // ---------------------------------------------------------------- formulas
    pub fn wave_interval(&self, t: f64) -> f64 {
        let mut interval = self.wave_interval_steps[0].1;
        for &(start, iv) in &self.wave_interval_steps {
            if t >= start {
                interval = iv;
            }
        }
        interval
    }
    pub fn waves_per_tick(&self, t: f64) -> f64 {
        self.tick_s / self.wave_interval(t)
    }
    pub fn wave_value(&self, t: f64) -> f64 {
        self.troopers_per_wave * (self.trooper_souls_base + self.trooper_souls_slope * t)
    }
    pub fn kill_bounty(&self, t: f64) -> f64 {
        (self.kill_base + self.kill_slope * t).min(self.kill_cap)
    }
    pub fn respawn(&self, t: f64) -> f64 {
        (self.respawn_base + self.respawn_slope * t).min(self.respawn_cap)
    }
    pub fn p_death_full_hp(&self, t: f64) -> f64 {
        clip(self.p_death_base + self.p_death_slope * t, self.p_death_base, self.p_death_max)
    }
    pub fn expected_souls(&self, t: f64) -> f64 {
        self.expected_souls_a * ((self.expected_souls_b * t).exp() - 1.0)
    }
    pub fn hero_dps(&self, souls: f64) -> f64 {
        self.hero_dps_a * souls.max(0.0).powf(self.hero_dps_b)
    }
    pub fn trooper_dps(&self, st: usize, t: f64) -> f64 {
        let base = self.trooper_dps_base[st];
        let is_patron = Some(st) == self.st_patron || Some(st) == self.st_weakened_patron;
        let g = if is_patron { 1.0 } else { 1.0 + 0.25 * clip((t - 10.0) / 20.0, 0.0, 1.0) };
        let m = if Some(st) == self.st_lane_guardian {
            (0.3 + 0.1 * t).min(1.3)
        } else if Some(st) == self.st_walker {
            if t >= 18.0 {
                1.65
            } else {
                1.0
            }
        } else {
            1.0
        };
        base * g * m
    }
    pub fn expected_income_rate(&self, t: f64) -> f64 {
        self.expected_souls_a * self.expected_souls_b * (self.expected_souls_b * t).exp()
    }
    pub fn unmodelled_income(&self, t: f64, seconds: f64) -> f64 {
        self.unmodelled_income_share * self.expected_income_rate(t) * seconds / 60.0
    }
    pub fn hero_max_hp(&self, souls: f64) -> f64 {
        self.hero_hp_base + self.hero_hp_per_1k_souls * souls / 1000.0
    }
    pub fn attack(&self, st: usize) -> &Attack {
        self.structure_attack[st].as_ref().expect("structure_attack missing a phase type")
    }
    pub fn wave_time_at_structure(&self, st: usize, strength: f64) -> f64 {
        let a = self.attack(st);
        let wave_hp = strength * self.troopers_per_wave * self.trooper_hp;
        if wave_hp <= 0.0 {
            return 0.0;
        }
        let dps = (a.dps + a.pct_dps * self.trooper_hp) * a.targets.min(self.troopers_per_wave);
        let mut best: Option<f64> = None;
        let mut push = |v: f64| {
            best = Some(match best {
                None => v,
                Some(b) => {
                    if v < b {
                        v
                    } else {
                        b
                    }
                }
            })
        };
        if dps > 0.0 {
            push(wave_hp / dps);
        }
        if a.burst_n > 0.0 && a.aoe && a.burst + a.burst_pct * self.trooper_hp >= self.trooper_hp {
            push(a.delay);
        }
        let m = best.unwrap_or(self.tick_s);
        m.min(self.tick_s)
    }
    pub fn lead_threshold(&self, t: f64) -> f64 {
        self.lead_base + self.lead_slope * (t - self.lead_t0).max(0.0)
    }
    pub fn lead_win_prob(&self, t: f64) -> f64 {
        (self.lead_p0 + self.lead_p_slope * (t - self.lead_t0).max(0.0)).min(self.lead_p_cap)
    }
}
