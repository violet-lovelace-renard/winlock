"""One 30-second tick of the game: actions, fights, farming, waves, siege, deaths, end of game.

A tick runs:   plan(state, moves) -> outcomes(state, plan) -> apply(state, plan, outcome)
  plan      where everyone ends up, how much time they have, which fights happen
  outcomes  the chance branches of every fight, with probabilities
  apply     the deterministic rest: HP/deaths/bounties, farming, wave pushes, siege, timers
"""
from __future__ import annotations

import itertools
import math
import random
from collections import namedtuple
from dataclasses import dataclass, field

from .mapdata import AM, HK
from .state import GameState

# kind: farm | goto | engage | siege | reset | hold | wait
Action = namedtuple("Action", "kind dest hops")
PRESENT_KINDS = {"farm", "goto", "engage", "siege", "hold"}
DEAD = None


@dataclass
class Fight:
    node: str
    a: list            # Archmother pids
    b: list            # Hidden King pids
    tower_owner: int | None
    p_a: float = 0.5   # P(Archmother side wins)


@dataclass
class Plan:
    action: dict = field(default_factory=dict)
    end: dict = field(default_factory=dict)
    avail: dict = field(default_factory=dict)
    travel: dict = field(default_factory=dict)
    fights: list = field(default_factory=list)


class Rules:
    def __init__(self, bundle):
        self.b = bundle
        self.cfg = bundle.cfg
        self.gmap = bundle.gmap

    # ------------------------------------------------------------------ helpers
    def avail(self, p) -> float:
        return max(0.0, self.cfg.tick_s - p.busy)

    def node_of(self, p) -> str:
        return self.gmap.end_node[p.team] if p.dead else p.node

    def hp_of(self, p) -> float:
        return 1.0 if p.dead else p.hp

    def struct_alive(self, state, node) -> bool:
        return any(h > 0 for h in state.struct_hp.get(node, ()))

    def vulnerable(self, state, node) -> bool:
        info = self.gmap.info[node]
        s = info.get("structure")
        if not s or not self.struct_alive(state, node):
            return False
        team = info["team"]
        if s == "end":
            return any(self.gmap.info[n]["structure"] == "base_guardian" and not self.struct_alive(state, n)
                       for n in self.gmap.team_structs[team])
        for n in self.gmap.team_structs[team]:
            o = self.gmap.info[n]
            if o.get("lane") == info["lane"] and o["tier"] < info["tier"] and self.struct_alive(state, n):
                return False
        return True

    def phase_type(self, state, node) -> str:
        s = self.gmap.structure(node)
        if s != "end":
            return s
        for ph, h in zip(self.cfg.end_phases, state.struct_hp[node]):
            if h > 0:
                return ph
        return self.cfg.end_phases[-1]

    def damage(self, state, node, raw_by_type):
        """raw_by_type(phase_type) -> damage this source deals; overflow carries into the next phase."""
        hps = state.struct_hp[node]
        budget = None
        for i, h in enumerate(hps):
            if h <= 0:
                continue
            if budget is None:
                ptype = self.phase_type(state, node)
                budget = raw_by_type(ptype)
            take = min(h, budget)
            hps[i] = h - take
            budget -= take
            if budget <= 0:
                break

    def max_hp(self, p) -> float:
        return p.hp_max or self.cfg.hero_max_hp(p.souls)

    def structure_damage_to(self, state, node, hero, exposure, n_heroes, shield_s=0.0) -> float:
        """Expected absolute damage a living enemy structure at `node` deals to `hero` who stays
        `exposure` seconds, with `n_heroes` enemy heroes there and troopers soaking `shield_s` seconds."""
        owner = self.gmap.owner(node)
        if owner is None or owner == hero.team or not self.struct_alive(state, node) or exposure <= 0:
            return 0.0
        a = self.cfg.structure_attack[self.phase_type(state, node)]
        hpmax = self.max_hp(hero)
        share = 1.0 if a["targets"] >= n_heroes else a["targets"] / n_heroes
        shoot = max(0.0, exposure - (shield_s if self.cfg.structure_targets_troopers_first else 0.0))
        dmg = (a["dps"] + a["pct_dps"] * hpmax) * share * shoot
        if a["burst_n"] and exposure > a["delay"]:
            burst = (a["burst"] + a["burst_pct"] * hpmax) * a["burst_n"]
            dmg += burst if a["aoe"] else burst / n_heroes
        return dmg

    def tower_risk(self, state, node, p, exposure, n_heroes, loss) -> float:
        """Souls-equivalent cost of standing under an enemy structure (move ordering only)."""
        owner = self.gmap.owner(node)
        if owner is None or owner == p.team or not self.struct_alive(state, node):
            return 0.0
        dmg = self.structure_damage_to(state, node, p, exposure, n_heroes, self._own_wave_shield(state, node, p.team))
        if dmg <= 0:
            return 0.0
        frac = dmg / self.max_hp(p)
        if self.hp_of(p) - frac < self.cfg.death_hp_frac:
            return loss
        return frac * loss

    def _own_wave_shield(self, state, node, team) -> float:
        if not self.gmap.structure(node) or not self.struct_alive(state, node):
            return 0.0
        for ln in state.lanes:
            if self.gmap.lanes[ln.name][ln.front] == node:
                a_s, b_s = self.lane_strengths(state, ln)
                own = a_s if team == AM else b_s
                return self.cfg.wave_time_at_structure(self.phase_type(state, node), own)
        return 0.0

    def lane_strengths(self, state, ln):
        k = self.cfg.waves_per_tick(state.t)
        return k + max(ln.delta, 0.0), k + max(-ln.delta, 0.0)

    def fronts(self, state) -> dict:
        return {ln.name: self.gmap.lanes[ln.name][ln.front] for ln in state.lanes}

    # ------------------------------------------------------------------ actions
    def player_actions(self, state, p) -> list:
        """Top-k macro-actions for one player, scored in souls-equivalent (move ordering only)."""
        cfg, gmap, t = self.cfg, self.gmap, state.t
        av = self.avail(p)
        node = self.node_of(p)
        if av <= 0:
            return [(0.0, Action("wait", node, 0))]
        maxh = min(cfg.max_hops, int(av // cfg.travel_s_per_hop))
        reach = gmap.within(node, maxh)
        V, T = cfg.wave_value(t), cfg.wave_interval(t)
        hp = self.hp_of(p)
        mean = state.mean_souls()
        enemies_at = {}
        allies_at = {}
        for q in state.players:
            if not q.dead:
                (allies_at if q.team == p.team else enemies_at).setdefault(q.node, []).append(q)
        out = [(0.0, Action("hold", node, 0))]
        farm_risk = []

        for ln in state.lanes:
            f = gmap.lanes[ln.name][ln.front]
            a_s, b_s = self.lane_strengths(state, ln)
            enemy_s = b_s if p.team == AM else a_s
            if f in reach:
                rem = av - cfg.travel_s_per_hop * reach[f]
                score = V * enemy_s * rem / cfg.tick_s
                # defending: clearing a wave that sits on one of our structures saves its HP
                if self.gmap.owner(f) == p.team and self.vulnerable(state, f):
                    ptype = self.phase_type(state, f)
                    score += enemy_s * cfg.troopers_per_wave * cfg.trooper_dps(ptype, t) * \
                        cfg.wave_time_at_structure(ptype, enemy_s) * cfg.struct_souls_per_hp
                farm_risk.append((f, rem, len(out)))
                out.append((score, Action("farm", f, reach[f])))
            else:
                dest, used = gmap.step_toward(node, f, maxh)
                out.append((0.5 * V * enemy_s / (1 + gmap.dist[dest][f]), Action("goto", dest, used)))

        p_die_full = self.b.loss.p_die(1.0, t)
        bounty = cfg.kill_bounty(t)

        def death_cost(dest):
            d_home = gmap.dist[dest][gmap.end_node[p.team]]
            tau = p_die_full * (cfg.respawn(t) + cfg.travel_s_per_hop * d_home) + \
                (1 - p_die_full) * (2 * cfg.travel_s_per_hop * d_home + cfg.fountain_s)
            return p_die_full * bounty + tau / T * V * cfg.alpha_deny

        # farming a front that sits under an enemy structure means taking its fire
        for f, rem_f, i in farm_risk:
            n_here = 1 + len(allies_at.get(f, []))
            sc, act = out[i]
            out[i] = (sc - self.tower_risk(state, f, p, rem_f, n_here, death_cost(f)), act)

        for dest, h in reach.items():
            enemies = enemies_at.get(dest, [])
            allies = [q for q in allies_at.get(dest, []) if q.pid != p.pid]
            owner = self.gmap.owner(dest) if self.struct_alive(state, dest) else None
            loss = death_cost(dest)
            n_here = 1 + len(allies)
            stay = av - cfg.travel_s_per_hop * h
            # siege an enemy structure
            if owner is not None and owner != p.team and self.vulnerable(state, dest):
                rem = av - cfg.travel_s_per_hop * h - (cfg.fight_s if enemies else 0.0)
                if rem > 0:
                    ptype = self.phase_type(state, dest)
                    dmg = cfg.hero_dps(p.souls) * (1 - cfg.bullet_resist.get(ptype, 0.0)) * rem
                    score = dmg * cfg.struct_souls_per_hp
                    if enemies:
                        pw = self.b.fight.p_win([p] + allies, enemies, t, mean, self.b.chars, owner, self.hp_of)
                        score = pw * (score + len(enemies) * p_die_full * bounty) - (1 - pw) * loss
                    score -= self.tower_risk(state, dest, p, stay, n_here, loss)
                    out.append((score, Action("siege", dest, h)))
            # engage enemies that are there now
            if enemies and cfg.travel_s_per_hop * h + cfg.fight_s <= av:
                pw = self.b.fight.p_win([p] + allies, enemies, t, mean, self.b.chars, owner, self.hp_of)
                gain = len(enemies) * p_die_full * bounty + cfg.alpha_deny * V * cfg.waves_per_tick(t)
                if owner == p.team and self.vulnerable(state, dest):
                    # defending: the structure HP the enemies would otherwise take this tick
                    ptype = self.phase_type(state, dest)
                    gain += sum(cfg.hero_dps(e.souls) for e in enemies) * (cfg.tick_s - cfg.fight_s) * \
                        (1 - cfg.bullet_resist.get(ptype, 0.0)) * cfg.struct_souls_per_hp
                farm_lost = cfg.fight_s / T * V
                risk = self.tower_risk(state, dest, p, stay, n_here, loss)
                out.append((pw * gain - (1 - pw) * loss - farm_lost - risk + cfg.engage_bias,
                            Action("engage", dest, h)))

        if hp < 1.0:
            d = gmap.dist[node][gmap.end_node[p.team]]
            cost = cfg.travel_s_per_hop * d + cfg.fountain_s
            out.append(((1 - hp) ** 1.5 * 3 * V - cost / T * V * 0.5, Action("reset", gmap.end_node[p.team], d)))

        out.sort(key=lambda x: -x[0])
        seen, top = set(), []
        for s, a in out:
            if (a.kind, a.dest) not in seen:
                seen.add((a.kind, a.dest))
                top.append((s, a))
            if len(top) >= cfg.max_actions_per_player:
                break
        return top

    def joint_moves(self, state, team) -> list:
        """Top-M joint moves for a team: list of (score, {pid: Action}). Farming is shared, so
        two players farming the same wave only count it once."""
        players = sorted(state.team_players(team), key=lambda q: q.pid)
        options = [self.player_actions(state, p) for p in players]
        scored = []
        for combo in itertools.product(*options):
            total, farm = 0.0, {}
            for s, a in combo:
                if a.kind == "farm":
                    farm[a.dest] = max(farm.get(a.dest, -1e18), s)
                else:
                    total += s
            total += sum(farm.values())
            scored.append((total, {p.pid: a for p, (_, a) in zip(players, combo)}))
        scored.sort(key=lambda x: -x[0])
        return scored[: self.cfg.max_joint_moves]

    # ------------------------------------------------------------------ plan
    def plan(self, state, moves: dict) -> Plan:
        cfg, pl = self.cfg, Plan()
        present = {}
        for p in state.players:
            av = self.avail(p)
            act = moves.get(p.pid) or Action("wait", self.node_of(p), 0)
            if av <= 0:
                act = Action("wait", self.node_of(p), 0)
            pl.action[p.pid], pl.avail[p.pid] = act, av
            pl.travel[p.pid] = cfg.travel_s_per_hop * act.hops if act.kind in PRESENT_KINDS else 0.0
            pl.end[p.pid] = act.dest
            if act.kind in PRESENT_KINDS:
                present.setdefault(act.dest, {AM: [], HK: []})[p.team].append(p)
        mean = state.mean_souls()
        for node, sides in present.items():
            a, b = sides[AM], sides[HK]
            if not a or not b:
                continue
            owner = self.gmap.owner(node) if self.struct_alive(state, node) else None
            if owner is not None:
                attackers = b if owner == AM else a
                fight = any(pl.action[q.pid].kind in ("siege", "engage") for q in attackers)
            else:
                fight = any(pl.action[q.pid].kind == "engage" for q in a) and \
                    any(pl.action[q.pid].kind == "engage" for q in b)
            if fight:
                p_a = self.b.fight.p_win(a, b, state.t, mean, self.b.chars, owner, self.hp_of)
                pl.fights.append(Fight(node, [q.pid for q in a], [q.pid for q in b], owner, p_a))
        return pl

    # ------------------------------------------------------------------ chance
    def fight_branches(self, state, fight: Fight) -> list:
        """Branches: (prob, {pid: new hp or DEAD}, winning team)."""
        t = state.t
        byid = {p.pid: p for p in state.players}
        df = self.cfg.death_hp_frac
        out = []
        for win_team, win_ids, lose_ids, pw in ((AM, fight.a, fight.b, fight.p_a),
                                                 (HK, fight.b, fight.a, 1 - fight.p_a)):
            if pw <= 1e-9:
                continue
            base = {pid: self.hp_of(byid[pid]) - (1 - pw) for pid in win_ids}
            opts = []
            for pid in lose_ids:
                h = self.hp_of(byid[pid])
                pd = self.b.loss.p_die(h, t)
                o = []
                if pd > 1e-9:
                    o.append((pd, pid, DEAD))
                if pd < 1 - 1e-9:
                    o.append((1 - pd, pid, self.b.loss.survive_hp(h, t)))
                opts.append(o)
            for combo in itertools.product(*opts):
                prob = pw
                res = dict(base)
                for pr, pid, val in combo:
                    prob *= pr
                    res[pid] = val
                # 5% rule; if everyone would die, the healthiest player survives
                hp_left = {pid: (-1.0 if v is DEAD else v) for pid, v in res.items()}
                if all(v < df for v in hp_left.values()):
                    surv = max(hp_left, key=lambda pid: (hp_left[pid], byid[pid].souls))
                    res = {pid: (df if pid == surv else DEAD) for pid in res}
                else:
                    res = {pid: (DEAD if (v is DEAD or v < df) else v) for pid, v in res.items()}
                out.append((prob, res, win_team))
        return out

    def outcomes(self, state, plan: Plan, rng: random.Random | None = None) -> list:
        """List of (prob, outcome). outcome = ({pid: hp or DEAD}, {node: winning team})."""
        if not plan.fights:
            return [(1.0, ({}, {}))]
        per = [self.fight_branches(state, f) for f in plan.fights]
        total = math.prod(len(x) for x in per)
        if total <= self.cfg.max_chance_outcomes:
            out = []
            for combo in itertools.product(*per):
                prob, res, wins = 1.0, {}, {}
                for f, (pr, r, w) in zip(plan.fights, combo):
                    prob *= pr
                    res.update(r)
                    wins[f.node] = w
                out.append((prob, (res, wins)))
            return out
        # Monte Carlo: sample K joint outcomes, equal weights, merged duplicates
        rng = rng or random.Random(hash(state.key()) & 0xFFFFFFFF)
        K = self.cfg.max_chance_outcomes
        merged = {}
        for _ in range(K):
            res, wins, key = {}, {}, []
            for f, branches in zip(plan.fights, per):
                i = rng.choices(range(len(branches)), weights=[b[0] for b in branches])[0]
                _, r, w = branches[i]
                res.update(r)
                wins[f.node] = w
                key.append(i)
            k = tuple(key)
            if k in merged:
                merged[k] = (merged[k][0] + 1.0 / K, merged[k][1])
            else:
                merged[k] = (1.0 / K, (res, wins))
        return list(merged.values())

    def sample_outcome(self, state, plan: Plan, rng: random.Random):
        """One random draw of every fight, with the loser's HP loss drawn from the Beta itself
        (not its conditional mean). Used to simulate games; the search uses outcomes()."""
        byid = {p.pid: p for p in state.players}
        df, t = self.cfg.death_hp_frac, state.t
        res, wins = {}, {}
        for f in plan.fights:
            am_won = rng.random() < f.p_a
            win_ids, lose_ids = (f.a, f.b) if am_won else (f.b, f.a)
            pw = f.p_a if am_won else 1 - f.p_a
            r = {pid: self.hp_of(byid[pid]) - (1 - pw) for pid in win_ids}
            a, b = self.b.loss.ab(t)
            for pid in lose_ids:
                r[pid] = self.hp_of(byid[pid]) - rng.betavariate(max(a, 1e-3), max(b, 1e-3))
            if all(v < df for v in r.values()):
                surv = max(r, key=lambda pid: (r[pid], byid[pid].souls))
                r = {pid: (df if pid == surv else DEAD) for pid in r}
            else:
                r = {pid: (DEAD if v < df else v) for pid, v in r.items()}
            res.update(r)
            wins[f.node] = AM if am_won else HK
        return res, wins

    # ------------------------------------------------------------------ apply
    def apply(self, state, plan: Plan, outcome) -> GameState:
        cfg, gmap = self.cfg, self.gmap
        res, wins = outcome
        s = state.copy()
        t = s.t
        byid = {p.pid: p for p in s.players}
        rem, new_busy = {}, {}

        # 1) revive players whose respawn ends this tick, then move
        for p in s.players:
            av, act = plan.avail[p.pid], plan.action[p.pid]
            if av > 0 and p.dead:
                p.dead, p.hp, p.node = False, 1.0, gmap.end_node[p.team]
            if act.kind == "reset":
                cost = cfg.travel_s_per_hop * act.hops + cfg.fountain_s
                p.node, p.hp = gmap.end_node[p.team], 1.0
                new_busy[p.pid] = max(0.0, cost - av)
                rem[p.pid] = 0.0
            elif act.kind in PRESENT_KINDS:
                p.node = act.dest
                rem[p.pid] = max(0.0, av - plan.travel[p.pid])
            else:
                rem[p.pid] = 0.0
        exposure = dict(rem)          # seconds each player spends at their end node (fight included)
        if plan.fights:
            s.meta["fight"] = True

        # 2) fights: HP, deaths, bounties
        bounty = cfg.kill_bounty(t)
        for f in plan.fights:
            for pid in f.a + f.b:
                rem[pid] = max(0.0, rem[pid] - cfg.fight_s)
            dead_a = [pid for pid in f.a if res.get(pid, 0) is DEAD]
            dead_b = [pid for pid in f.b if res.get(pid, 0) is DEAD]
            for pid in f.a + f.b:
                if pid in res and res[pid] is not DEAD:
                    byid[pid].hp = res[pid]
            for killers, dead in ((f.b, dead_a), (f.a, dead_b)):
                for pid in killers:
                    byid[pid].souls += bounty * len(dead) / len(killers)
            for pid in dead_a + dead_b:
                p = byid[pid]
                p.dead, p.hp, p.node = True, 0.0, gmap.end_node[p.team]
                new_busy[pid] = cfg.respawn(t)
                rem[pid] = 0.0

        # 3) lanes: clear troopers, farm, push (pushes record how long troopers soak structure fire)
        V = cfg.wave_value(t)
        shield = {}
        for ln in s.lanes:
            path = gmap.lanes[ln.name]
            f_node = path[ln.front]
            a0, b0 = self.lane_strengths(s, ln)
            am = [p for p in s.players if p.team == AM and not p.dead and p.node == f_node and rem[p.pid] > 0]
            hk = [p for p in s.players if p.team == HK and not p.dead and p.node == f_node and rem[p.pid] > 0]
            for p in am:
                p.souls += V * b0 / len(am)
            for p in hk:
                p.souls += V * a0 / len(hk)
            a1 = 0.0 if hk else max(a0 - (cfg.clear_self_loss if am else 0.0), 0.0)
            b1 = 0.0 if am else max(b0 - (cfg.clear_self_loss if hk else 0.0), 0.0)
            if a1 > 0 and a1 >= 2 * b1:
                self._push(s, ln, +1, a1, b1, shield)
            elif b1 > 0 and b1 >= 2 * a1:
                self._push(s, ln, -1, b1, a1, shield)
            else:
                ln.delta = a1 - b1

        # 4) structures shoot enemy heroes at their node; heroes siege for as long as they survive
        bounty = cfg.kill_bounty(t)
        for node, hps in list(s.struct_hp.items()):
            if not any(h > 0 for h in hps):
                continue
            owner = gmap.owner(node)
            here = [p for p in s.players if p.team != owner and not p.dead and p.node == node
                    and exposure[p.pid] > 0]
            if not here:
                continue
            vulnerable = self.vulnerable(s, node)
            defenders = [q for q in s.players if q.team == owner and not q.dead and q.node == node]
            dmg_total = 0.0
            killed = []
            for p in here:
                e = exposure[p.pid]
                hpmax = self.max_hp(p)
                dmg = self.structure_damage_to(s, node, p, e, len(here), shield.get(node, 0.0))
                hp_left = p.hp - dmg / hpmax
                # siege time: the last rem[p] seconds of the stay, cut short if the hero dies first
                siege_s = rem[p.pid]
                if hp_left < cfg.death_hp_frac:
                    dps_in = max(dmg / max(e, 1e-6), 1e-6)
                    t_alive = (p.hp - cfg.death_hp_frac) * hpmax / dps_in
                    siege_s = max(0.0, min(siege_s, t_alive - (e - rem[p.pid])))
                    killed.append(p)
                else:
                    p.hp = hp_left
                act = plan.action[p.pid]
                allowed = vulnerable and act.kind == "siege" and \
                    (wins.get(node) == p.team if node in wins else not defenders)
                if allowed and siege_s > 0:
                    dmg_total += cfg.hero_dps(p.souls) * siege_s
            if dmg_total > 0:
                self.damage(s, node, lambda ptype: dmg_total * (1 - cfg.bullet_resist.get(ptype, 0.0)))
            for p in killed:
                p.dead, p.hp, p.node = True, 0.0, gmap.end_node[p.team]
                new_busy[p.pid] = cfg.respawn(t)
                rem[p.pid] = 0.0
                receivers = [q for q in s.players if q.team == owner and not q.dead] or \
                    [q for q in s.players if q.team == owner]
                for q in receivers:
                    q.souls += bounty / len(receivers)

        # 4b) income the map doesn't model (jungle, objectives, breakables, urn, team bonus)
        for p in s.players:
            if not p.dead and plan.avail[p.pid] > 0:
                p.souls += cfg.unmodelled_income(t, plan.avail[p.pid])

        # 5) timers and clock
        for p in s.players:
            p.busy = new_busy[p.pid] if p.pid in new_busy else max(0.0, p.busy - cfg.tick_s)
            if p.dead and p.busy <= 0:
                p.dead, p.hp, p.node = False, 1.0, gmap.end_node[p.team]
        s.t = t + cfg.tick_s / 60.0
        s.tick = state.tick + 1
        return s

    def _push(self, s, ln, direction, strong, weak, shield=None):
        """Winning wave moves the front one node toward the enemy. At an enemy structure it hits
        for as long as it survives the structure's fire, soaks that fire meanwhile, and is spent."""
        cfg, path = self.cfg, self.gmap.lanes[ln.name]
        enemy = HK if direction > 0 else AM
        cur = path[ln.front]
        if self.gmap.owner(cur) == enemy and self.struct_alive(s, cur):
            target = cur
        else:
            ln.front = max(0, min(len(path) - 1, ln.front + direction))
            target = path[ln.front]
            if not (self.gmap.owner(target) == enemy and self.struct_alive(s, target)):
                ln.delta = direction * (strong - weak)
                return
        ptype = self.phase_type(s, target)
        live_s = cfg.wave_time_at_structure(ptype, strong)
        if shield is not None and cfg.structure_targets_troopers_first:
            shield[target] = max(shield.get(target, 0.0), live_s)
        if self.vulnerable(s, target):
            t = s.t
            # single-target fire kills troopers one by one: on average half the wave is alive
            alive_share = 0.5 if cfg.structure_attack[ptype]["targets"] == 1 else 1.0
            self.damage(s, target, lambda pt: strong * cfg.troopers_per_wave * cfg.trooper_dps(pt, t)
                        * live_s * alive_share)
        ln.delta = 0.0

    # ------------------------------------------------------------------ terminal
    def terminal_value(self, state):
        """P(Archmother wins) if the game is over, else None."""
        am_dead = not self.struct_alive(state, self.gmap.end_node[AM])
        hk_dead = not self.struct_alive(state, self.gmap.end_node[HK])
        if am_dead and hk_dead:
            return 0.5                      # both patrons fell on the same tick
        if hk_dead:
            return 1.0
        if am_dead:
            return 0.0
        lead = state.team_souls(AM) - state.team_souls(HK)
        if abs(lead) >= self.cfg.lead_threshold(state.t):
            p = self.cfg.lead_win_prob(state.t)
            return p if lead > 0 else 1 - p
        return None

    def step(self, state, moves: dict) -> list:
        """Convenience: all (prob, next_state) for given moves."""
        pl = self.plan(state, moves)
        return [(pr, self.apply(state, pl, out)) for pr, out in self.outcomes(state, pl)]
