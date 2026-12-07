from boon import Demo, plot, team_names
from pathlib import Path
import polars as pl

type Snapshot = tuple[
    tuple[
        int, int,      # Gold
        int, int,      # Structures (not including lane guardians)

        int, int,      # Walkers
        int, int,      # Barracks (base guardians)
        int, int,      # Shrines
        float, float,  # Patron health %

        float, float,  # Gini coefficients
        float,         # Team gold ratio
        int, int,      # Player kills
        int, int,      # Midboss kills
        int, int,      # Rift wins
    ],
    int
]

def transform(demoPath: Path, snapshotRate: int) -> list[Snapshot]:
    demo = Demo(str(demoPath))
    sampled: pl.DataFrame = demo.snapshots(seconds=snapshotRate) # type: ignore

    nw = (
        sampled
          .filter(pl.col("steam_id").is_not_null())
          .select("tick", "steam_id", "gold_net_worth")
          .pivot(on="steam_id", index="tick", values="gold_net_worth")
          .sort("tick")
    )
    print(nw)
    print(nw.columns)

    # fig, ax = plot.summary(demo, columns=["net_worth"], portraits=False)
    # fig.savefig("plot.png", dpi=160)
    
    teams = team_names()

    destroyed = demo.objectives.filter(pl.col("health") == 0).sort("tick")
    for row in destroyed.iter_rows(named=True):
        time = demo.tick_to_clock_time(row["tick"])
        team = teams.get(row["team_num"], "Unknown")
        print(f"[{time}] {team} lost {row['objective_type']}")

    troopers = (demo.troopers
                .filter(pl.col("trooper_type") == "trooper_boss")\
                # .filter(pl.col("health") == 0)
                .sort("tick"))
    x = 0
    for row in troopers.iter_rows(named=True):
        time = demo.tick_to_clock_time(row["tick"])
        team = teams.get(row["team_num"], "Unknown")
        # print(f"[{time}] {team} lost guardian")
        print(f"{row["entity_id"]} {row["lane"]} {team}")
        x += 1
        if x > 20:
            break
    # Strategy: for each lane guardian, find the tick of the last row where it appears
