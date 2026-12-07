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
    int                # Won in the end? (0 or 1)
]


def prettyprint(snapshot: Snapshot) -> None:
    print(f"Total souls\t{snapshot[0][0]}\t{snapshot[0][1]}")
    print(f"Total structures\t{snapshot[0][2]}\t{snapshot[0][3]}")
    print(f".... walkers\t{snapshot[0][4]}\t{snapshot[0][5]}")
    print(f".... base guardians\t{snapshot[0][6]}\t{snapshot[0][7]}")
    print(f".... shrines\t{snapshot[0][8]}\t{snapshot[0][9]}")
    print(f".... patron %\t{snapshot[0][10]}\t{snapshot[0][11]}")
    print(f"Gini coeffs\t{snapshot[0][12]}\t{snapshot[0][13]}")
    print(f"Soul ratio\t{snapshot[0][14]}")
    print(f"Player kills\t{snapshot[0][15]}\t{snapshot[0][16]}")
    print(f"Midboss kills\t{snapshot[0][17]}\t{snapshot[0][18]}")
    print(f"Rift wins\t{snapshot[0][19]}\t{snapshot[0][20]}")
    print("------------------------")
    print(f"Winner\t{snapshot[1]}")
    print()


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
    
    teams = team_names()

    return []
