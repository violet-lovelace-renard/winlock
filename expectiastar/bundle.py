"""ModelBundle: everything the search needs, saved and loaded as one JSON file."""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .config import Config
from .mapdata import GameMap
from .models import CharacterTable, FightModel, Heuristic, LossModel


@dataclass
class ModelBundle:
    cfg: Config = field(default_factory=Config)
    gmap: GameMap = field(default_factory=GameMap)
    chars: CharacterTable = field(default_factory=CharacterTable.default)   # bundled top-1% hero table
    fight: FightModel = field(default_factory=FightModel)
    loss: LossModel | None = None
    heur: Heuristic = field(default_factory=Heuristic)

    def __post_init__(self):
        if self.loss is None:
            self.loss = LossModel.calibrated(self.cfg)
        self.fight.dive_base = self.cfg.dive_base_win

    def save(self, path: str):
        d = {"config": self.cfg.to_dict(), "map": self.gmap.spec, "characters": self.chars.to_dict(),
             "fight": self.fight.to_dict(), "loss": self.loss.to_dict(), "heuristic": self.heur.to_dict()}
        with open(path, "w") as f:
            json.dump(d, f, indent=2)

    @classmethod
    def load(cls, path: str, config_cls=Config) -> "ModelBundle":
        with open(path) as f:
            d = json.load(f)
        return cls(config_cls.from_dict(d["config"]), GameMap(d["map"]), CharacterTable.from_dict(d["characters"]),
                   FightModel.from_dict(d["fight"]), LossModel.from_dict(d["loss"]), Heuristic.from_dict(d["heuristic"]))
