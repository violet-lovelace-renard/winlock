from boon import Demo, plot, team_names
from pathlib import Path
import polars as pl

# 3. Create dataset (demo data -> important values)
# -> Must determine how to extract data from demo

def transform(demoPath: Path, snapshotRate: int):
    """
    Given a demo, extract the important data from it.

    Data is static wrt match
    ---
    * Team composition: metadata -> player -> hero_id

    Data is dynamic wrt match
    ---
    * Team souls: GoldHistoryEvent, CurrencyChangedEvent
    * Team structure HPs: BossDamagedEvent, BossKilledEvent
        * Lane guardians (3/team)
        * Walkers (3/team)
        * Base guardians (6/team)
        * Shrines (2/team)
        * Patron (untransformed, 1/team)
        * Patron (transformed, 1/team)
    * Team won last rift?: ObjectiveMaskEvent
    * Individual rejuv credits: RejuvStatusEvent
    * Individual bridge buffs: ModifierAppliedEvent
    * Individual souls: GoldHistoryEvent, CurrencyChangedEvent
    """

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
