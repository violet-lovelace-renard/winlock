"""Game state: players, lanes (front + net wave surplus), structure HP."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(slots=True)
class Player:
    pid: int
    team: int            # 0 = Archmother, 1 = Hidden King
    hero: str
    node: str
    souls: float
    hp: float = 1.0      # fraction of max HP
    dead: bool = False
    busy: float = 0.0    # seconds still unavailable (respawn, or a reset that spans ticks)
    hp_max: float = 0.0  # absolute max HP from data; 0 = estimate from souls (Config.hero_max_hp)

    def copy(self) -> "Player":
        return Player(self.pid, self.team, self.hero, self.node, self.souls,
                      self.hp, self.dead, self.busy, self.hp_max)


@dataclass(slots=True)
class Lane:
    name: str
    front: int           # index into the lane path where the waves meet
    delta: float = 0.0   # carried-over wave surplus in waves; + = Archmother's troopers

    def copy(self) -> "Lane":
        return Lane(self.name, self.front, self.delta)


@dataclass
class GameState:
    t: float                         # minutes
    players: list
    lanes: list
    struct_hp: dict                  # node -> [remaining HP per phase]
    tick: int = 0
    meta: dict = field(default_factory=dict)

    def copy(self) -> "GameState":
        return GameState(self.t, [p.copy() for p in self.players], [ln.copy() for ln in self.lanes],
                         {k: list(v) for k, v in self.struct_hp.items()}, self.tick)

    def unstable(self) -> bool:
        """Quiescence test: a fight just happened, or someone is low and next to enemies."""
        if self.meta.get("fight"):
            return True
        nodes = {}
        for p in self.players:
            if not p.dead:
                nodes.setdefault(p.node, set()).add(p.team)
        return any(not p.dead and p.hp < 0.35 and len(nodes.get(p.node, ())) == 2 for p in self.players)

    def key(self) -> tuple:
        """Hashable, slightly rounded, for the transposition table."""
        return (
            round(self.t, 2),
            tuple((p.node, round(p.souls, -1), round(p.hp, 2), p.dead, round(p.busy)) for p in self.players),
            tuple((ln.front, round(ln.delta, 2)) for ln in self.lanes),
            tuple((k, tuple(round(h) for h in v)) for k, v in sorted(self.struct_hp.items())),
        )

    def team_players(self, team: int) -> list:
        return [p for p in self.players if p.team == team]

    def team_souls(self, team: int) -> float:
        return sum(p.souls for p in self.players if p.team == team)

    def mean_souls(self) -> float:
        return sum(p.souls for p in self.players) / max(len(self.players), 1)
