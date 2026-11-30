from boon import Demo, plot
from pathlib import Path

# 3. Create dataset (demo data -> important values)
# -> Must determine how to extract data from demo

def transform(demoPath: Path):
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
    print(demo.available_datasets())
    print(demo.players)
