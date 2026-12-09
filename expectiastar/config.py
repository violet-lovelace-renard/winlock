"""Fixed rules and fitted equations ("expected values").

Every number the model treats as known lives here. To plug in better data later:
  * change a value:            Config(kill_slope=47.0)
  * load from JSON:            Config.from_dict(json.load(f))
  * replace a whole formula:   subclass Config and override the method, e.g.

        class MyConfig(Config):
            def hero_dps(self, souls):
                return my_trained_model(souls)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields


def clip(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


@dataclass
class Config:
    # ---- time & movement -------------------------------------------------
    tick_s: float = 30.0              # one search step
    travel_s_per_hop: float = 5.0     # expected time to cross one edge
    fight_s: float = 20.0             # expected skirmish length
    fountain_s: float = 10.0          # heal time at the patron node
    max_hops: int = 3                 # search cap per tick (the rules allow 6)

    # ---- economy ---------------------------------------------------------
    trooper_souls_base: float = 100.0     # souls per trooper = 100 + 2t
    trooper_souls_slope: float = 2.0
    troopers_per_wave: int = 4
    # [start_minute, interval_s] steps for wave spawns
    wave_interval_steps: list = field(default_factory=lambda: [[0.0, 30.0], [20.0, 25.0], [35.0, 20.0]])
    kill_base: float = 275.0              # hero kill bounty = min(275 + 45t, 2000)
    kill_slope: float = 45.0
    kill_cap: float = 2000.0
    clear_self_loss: float = 0.20         # own wave strength lost when clearing enemy troopers
    alpha_deny: float = 0.85              # share of missed wave value that is denied
    expected_souls_a: float = 33856.0     # S(t) = a (e^{bt} - 1), per player
    expected_souls_b: float = 0.02624

    # ---- deaths & fights -------------------------------------------------
    respawn_base: float = 12.0            # respawn = min(12 + 1.8t, 75) seconds
    respawn_slope: float = 1.8
    respawn_cap: float = 75.0
    death_hp_frac: float = 0.05           # below 5% HP after a fight = dead
    p_death_base: float = 0.35            # prior: full-HP loser dies with clip(0.35+0.012t, .35, .85)
    p_death_slope: float = 0.012
    p_death_max: float = 0.85
    dive_base_win: float = 0.30           # attacker's base win chance under an enemy structure

    # ---- siege -----------------------------------------------------------
    hero_dps_a: float = 0.00403           # hero structure DPS = a * souls^b
    hero_dps_b: float = 1.167
    structure_hp: dict = field(default_factory=lambda: {
        "lane_guardian": 5500.0, "walker": 6000.0, "base_guardian": 4000.0,
        "shrine": 5000.0, "patron": 12000.0, "weakened_patron": 12000.0})
    trooper_dps_base: dict = field(default_factory=lambda: {
        "lane_guardian": 14.4, "walker": 24.0, "base_guardian": 80.0,
        "shrine": 50.0, "patron": 50.0, "weakened_patron": 50.0})
    bullet_resist: dict = field(default_factory=lambda: {
        "lane_guardian": 0.0, "walker": 0.0, "base_guardian": 0.0,
        "shrine": 0.0, "patron": 0.0, "weakened_patron": 0.0})
    end_phases: list = field(default_factory=lambda: ["shrine", "shrine", "patron", "weakened_patron"])

    # ---- structures fighting back (naive expectations) ------------------------
    # Per phase:  dps       sustained damage per second
    #             pct_dps   + this share of the target's max HP per second (Patron laser: 5%)
    #             targets   how many targets it hits at once (1 = focuses one target)
    #             burst     flat damage once per tick (Walker stomp + ~half a rocket barrage = 900;
    #                       shrine defence / pit explosion = 300), plus burst_pct of target max HP
    #             burst_n   bursts per tick (pit explosion has a 15 s cooldown -> 2 per 30 s tick)
    #             aoe       burst hits every enemy present (True) or is split between them (False)
    #             delay     seconds before the burst lands (3.5 s explosions)
    # During the shrine phases the Patron defends with its shrine-defence explosion.
    structure_attack: dict = field(default_factory=lambda: {
        "lane_guardian":   {"dps": 80.0,  "pct_dps": 0.0,  "targets": 1, "burst": 0.0,   "burst_pct": 0.0, "burst_n": 0, "aoe": False, "delay": 0.0},
        "walker":          {"dps": 125.0, "pct_dps": 0.0,  "targets": 1, "burst": 900.0, "burst_pct": 0.0, "burst_n": 1, "aoe": False, "delay": 0.0},
        "base_guardian":   {"dps": 116.0, "pct_dps": 0.0,  "targets": 1, "burst": 0.0,   "burst_pct": 0.0, "burst_n": 0, "aoe": False, "delay": 0.0},
        "shrine":          {"dps": 0.0,   "pct_dps": 0.0,  "targets": 1, "burst": 300.0, "burst_pct": 0.2, "burst_n": 1, "aoe": True,  "delay": 3.5},
        "patron":          {"dps": 440.0, "pct_dps": 0.05, "targets": 1, "burst": 300.0, "burst_pct": 0.2, "burst_n": 1, "aoe": True,  "delay": 3.5},
        "weakened_patron": {"dps": 75.0,  "pct_dps": 0.0,  "targets": 3, "burst": 300.0, "burst_pct": 0.2, "burst_n": 2, "aoe": True,  "delay": 3.5},
    })
    trooper_hp: float = 250.0             # absolute HP of one trooper (naive; used for how long a wave survives)
    hero_hp_base: float = 650.0           # max HP if the data gives none: 650 + 40 per 1k souls (naive)
    hero_hp_per_1k_souls: float = 40.0
    structure_targets_troopers_first: bool = True   # structures shoot troopers before heroes

    # ---- income the map doesn't model ------------------------------------------
    # Eternus soul sources: lane creeps 38.8%, hero kills 10.9%, assists 6.9% are modelled.
    # Jungle 15.8% + objectives 9.0% + breakables 9.7% + urn 3.4% + team bonus 5.4% = 43.3% are not,
    # so every player who is up gets that share of the expected income rate as passive income.
    unmodelled_income_share: float = 0.433

    # ---- end of game -----------------------------------------------------
    lead_t0: float = 10.0                 # lead needed = 5000 + 700 (t - 10), flat before 10 min
    lead_base: float = 5000.0
    lead_slope: float = 700.0
    lead_p0: float = 0.90                 # leader's win prob = min(0.90 + 0.0046 (t - 10), 0.99)
    lead_p_slope: float = 0.0046
    lead_p_cap: float = 0.99

    # ---- data ------------------------------------------------------------
    trooper_max_hp: float = 100.0         # avg trooper HP in data is divided by this (values <= 1 are read as fractions)

    # ---- search shortcuts (not game rules) ---------------------------------
    struct_souls_per_hp: float = 0.15     # souls-equivalent of 1 structure HP, for move ordering only
    max_actions_per_player: int = 3       # top-k macro-actions kept per player
    max_joint_moves: int = 10             # top-M joint moves kept per team
    max_chance_outcomes: int = 24         # above this, fight outcomes are Monte Carlo sampled
    engage_bias: float = 0.0              # souls added to every "engage" score (models aggression)

    # ======================================================================
    # Formulas. Override any of these in a subclass to plug in better ones.
    # ======================================================================
    def wave_interval(self, t: float) -> float:
        interval = self.wave_interval_steps[0][1]
        for start, iv in self.wave_interval_steps:
            if t >= start:
                interval = iv
        return interval

    def waves_per_tick(self, t: float) -> float:
        return self.tick_s / self.wave_interval(t)

    def wave_value(self, t: float) -> float:
        """Souls for clearing one full wave (solo)."""
        return self.troopers_per_wave * (self.trooper_souls_base + self.trooper_souls_slope * t)

    def kill_bounty(self, t: float) -> float:
        return min(self.kill_base + self.kill_slope * t, self.kill_cap)

    def respawn(self, t: float) -> float:
        return min(self.respawn_base + self.respawn_slope * t, self.respawn_cap)

    def p_death_full_hp(self, t: float) -> float:
        return clip(self.p_death_base + self.p_death_slope * t, self.p_death_base, self.p_death_max)

    def expected_souls(self, t: float) -> float:
        return self.expected_souls_a * (math.exp(self.expected_souls_b * t) - 1.0)

    def hero_dps(self, souls: float) -> float:
        return self.hero_dps_a * max(souls, 0.0) ** self.hero_dps_b

    def trooper_dps(self, stype: str, t: float) -> float:
        base = self.trooper_dps_base[stype]
        g = 1.0 if stype in ("patron", "weakened_patron") else 1.0 + 0.25 * clip((t - 10.0) / 20.0, 0.0, 1.0)
        if stype == "lane_guardian":
            m = min(0.3 + 0.1 * t, 1.3)
        elif stype == "walker":
            m = 1.65 if t >= 18.0 else 1.0
        else:
            m = 1.0
        return base * g * m

    def expected_income_rate(self, t: float) -> float:
        """d/dt of the expected soul curve, souls per minute per player."""
        return self.expected_souls_a * self.expected_souls_b * math.exp(self.expected_souls_b * t)

    def unmodelled_income(self, t: float, seconds: float) -> float:
        """Passive souls for `seconds` of being up (jungle, objectives, breakables, urn, bonuses)."""
        return self.unmodelled_income_share * self.expected_income_rate(t) * seconds / 60.0

    def hero_max_hp(self, souls: float) -> float:
        return self.hero_hp_base + self.hero_hp_per_1k_souls * souls / 1000.0

    def wave_time_at_structure(self, ptype: str, strength: float) -> float:
        """How long a wave of `strength` survives under a structure, capped at one tick."""
        a = self.structure_attack[ptype]
        wave_hp = strength * self.troopers_per_wave * self.trooper_hp
        if wave_hp <= 0:
            return 0.0
        dps = (a["dps"] + a["pct_dps"] * self.trooper_hp) * min(a["targets"], self.troopers_per_wave)
        times = []
        if dps > 0:
            times.append(wave_hp / dps)
        if a["burst_n"] > 0 and a["aoe"] and a["burst"] + a["burst_pct"] * self.trooper_hp >= self.trooper_hp:
            times.append(a["delay"])
        return min(min(times) if times else self.tick_s, self.tick_s)

    def lead_threshold(self, t: float) -> float:
        return self.lead_base + self.lead_slope * max(t - self.lead_t0, 0.0)

    def lead_win_prob(self, t: float) -> float:
        return min(self.lead_p0 + self.lead_p_slope * max(t - self.lead_t0, 0.0), self.lead_p_cap)

    # ---- (de)serialisation -------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})
