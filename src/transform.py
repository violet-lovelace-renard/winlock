from boon import Demo
from pathlib import Path
import polars as pl

type SnapshotFeatures = tuple[
    int, int,      # Gold net worth
    int, int,      # Structures (walkers, barracks, and shrines)
    int, int,      # Walkers
    int, int,      # Barracks (base guardians)
    int, int,      # Shrines
    float, float,  # Patron health %
    float, float,  # Gini coefficients
    float,         # First team's gold ratio
    int, int,      # Player kills
    int, int,      # Midboss kills
    int, int,      # Rift wins
]
type Snapshot = tuple[SnapshotFeatures, int]  # Features and first-team win label


def _gini(values: list[int]) -> float:
    if not values:
        raise ValueError("Cannot calculate a Gini coefficient without player values.")
    if any(value < 0 for value in values):
        raise ValueError("Gold net worth values cannot be negative.")

    ordered = sorted(values)
    total = sum(ordered)
    if total == 0:
        return 0.0

    weighted_sum = sum(rank * value for rank, value in enumerate(ordered, start=1))
    count = len(ordered)
    return 2 * weighted_sum / (count * total) - (count + 1) / count


def _mirror_features(features: SnapshotFeatures) -> SnapshotFeatures:
    return (
        features[1], features[0],
        features[3], features[2],
        features[5], features[4],
        features[7], features[6],
        features[9], features[8],
        features[11], features[10],
        features[13], features[12],
        1 / features[14],
        features[16], features[15],
        features[18], features[17],
        features[20], features[19],
    )


def prettyprint(snapshot: Snapshot) -> None:
    print(f"Total souls\t\t{snapshot[0][0]}\t{snapshot[0][1]}")
    print(f"Total structures\t{snapshot[0][2]}\t{snapshot[0][3]}")
    print(f".... walkers\t\t{snapshot[0][4]}\t{snapshot[0][5]}")
    print(f".... base guardians\t{snapshot[0][6]}\t{snapshot[0][7]}")
    print(f".... shrines\t\t{snapshot[0][8]}\t{snapshot[0][9]}")
    print(f".... patron %\t\t{snapshot[0][10]*100}\t{snapshot[0][11]*100}")
    print(f"Gini coeffs\t\t{snapshot[0][12]}\t{snapshot[0][13]}")
    print(f"Soul ratio\t\t{snapshot[0][14]}")
    print(f"Player kills\t\t{snapshot[0][15]}\t{snapshot[0][16]}")
    print(f"Midboss kills\t\t{snapshot[0][17]}\t{snapshot[0][18]}")
    print(f"Rift wins\t\t{snapshot[0][19]}\t{snapshot[0][20]}")
    print("------------------------------------")
    print(f"Winner\t\t\t{snapshot[1]}")
    print()


def write_csv(snapshots: list[Snapshot], filepath: Path) -> None:
    with open(filepath, "w") as f:
        f.write("aiswinner,soulsa,soulsb,structuresa,structuresb,"
                "walkersa,walkersb,barracksa,barracksb,shrinesa,shrinesb,"
                "patrona,patronb,ginia,ginib,soulratio,killsa,killsb,"
                "midbossesa,midbossesb,riftsa,riftsb\n")

        for s in snapshots:
            f.write(f"{s[1]},")
            f.write(",".join([str(i) for i in s[0]]))
            f.write("\n")


def transform(demoPath: Path, snapshotRate: int) -> list[Snapshot]:
    if snapshotRate <= 0:
        raise ValueError("snapshotRate must be a positive number of seconds.")

    demo = Demo(str(demoPath))
    players = demo.players.select("steam_id", "team_num")
    if players.filter(
        pl.col("steam_id").is_null() | pl.col("team_num").is_null()
    ).height:
        print(f"Skipping {demoPath}: player roster contains missing IDs or teams.")
        return []

    roster = players.to_dicts()
    team_sizes = (
        players.group_by("team_num")
        .len()
        .sort("team_num")
        .to_dicts()
    )
    teams = [row["team_num"] for row in team_sizes]
    if (
        len(teams) != 2
        or any(row["len"] != 6 for row in team_sizes)
        or players["steam_id"].n_unique() != 12
    ):
        sizes = ", ".join(
            f"team {row['team_num']}: {row['len']}" for row in team_sizes
        ) or "no teams"
        print(f"Skipping {demoPath}: expected a 6v6 roster; found {sizes}.")
        return []

    winning_team = demo.winning_team_num
    game_over_tick = demo.game_over_tick
    if winning_team not in teams or game_over_tick is None:
        print(f"Skipping {demoPath}: no completed match winner is available.")
        return []

    world_samples = demo.snapshots("world_ticks", seconds=snapshotRate)
    if isinstance(world_samples, dict):
        world_samples = world_samples["world_ticks"]
    sample_ticks = (
        world_samples
        .filter(pl.col("tick") <= game_over_tick)
        .get_column("tick")
        .to_list()
    )
    if not sample_ticks:
        return []

    steam_to_team = {
        row["steam_id"]: row["team_num"]
        for row in roster
    }
    roster_ids = set(steam_to_team)

    player_events = iter(
        demo.player_ticks
        .filter(pl.col("steam_id").is_not_null())
        .sort(["tick", "steam_id"])
        .iter_rows(named=True)
    )
    next_player = next(player_events, None)
    player_state: dict[int, dict] = {}

    objective_events = iter(
        demo.objectives
        .sort(["tick", "entity_id", "entity_serial"])
        .iter_rows(named=True)
    )
    next_objective = next(objective_events, None)
    objective_state: dict[tuple[int, int], dict] = {}

    midboss_events = iter(
        demo.mid_boss
        .filter(pl.col("event") == "killed")
        .sort("tick")
        .iter_rows(named=True)
    )
    next_midboss = next(midboss_events, None)
    midboss_kills = {team: 0 for team in teams}

    rift_events = iter(
        demo.rift
        .filter(
            pl.col("capture_tick").is_not_null()
            & pl.col("winning_team").is_not_null()
        )
        .sort("capture_tick")
        .iter_rows(named=True)
    )
    next_rift = next(rift_events, None)
    rift_wins = {team: 0 for team in teams}

    snapshots: list[Snapshot] = []
    for tick in sample_ticks:
        while next_player is not None and next_player["tick"] <= tick:
            steam_id = next_player["steam_id"]
            if steam_id in roster_ids:
                player_state[steam_id] = next_player
            next_player = next(player_events, None)

        missing_players = roster_ids - player_state.keys()
        if missing_players:
            print(
                f"Skipping tick {tick} in {demoPath}: "
                f"no player state for {len(missing_players)} roster member(s)."
            )
            continue

        while next_objective is not None and next_objective["tick"] <= tick:
            key = (next_objective["entity_id"], next_objective["entity_serial"])
            objective_state[key] = next_objective
            next_objective = next(objective_events, None)

        while next_midboss is not None and next_midboss["tick"] <= tick:
            team = next_midboss["team_num"]
            if team in midboss_kills:
                midboss_kills[team] += 1
            next_midboss = next(midboss_events, None)

        while next_rift is not None and next_rift["capture_tick"] <= tick:
            team = next_rift["winning_team"]
            if team in rift_wins:
                rift_wins[team] += 1
            next_rift = next(rift_events, None)

        gold_by_team = {team: 0 for team in teams}
        gold_by_player = {team: [] for team in teams}
        kills_by_team = {team: 0 for team in teams}
        for steam_id, player in player_state.items():
            team = steam_to_team[steam_id]
            gold = player["gold_net_worth"]
            kills = player["kills"]
            if gold is None or kills is None:
                raise ValueError(
                    f"Missing gold net worth or kill count at tick {tick} "
                    f"for player {steam_id} in {demoPath}."
                )
            gold_by_team[team] += gold
            gold_by_player[team].append(gold)
            kills_by_team[team] += kills

        objectives_by_team = {
            team: {"walker": 0, "barracks": 0, "shrine": 0}
            for team in teams
        }
        patron_by_team = {}
        for objective in objective_state.values():
            team = objective["team_num"]
            objective_type = objective["objective_type"]
            if team not in objectives_by_team:
                continue
            if objective_type == "patron":
                patron_by_team[team] = objective
            elif objective_type in objectives_by_team[team] and objective["health"] > 0:
                objectives_by_team[team][objective_type] += 1

        if any(team not in patron_by_team for team in teams):
            print(
                f"Skipping tick {tick} in {demoPath}: "
                "patron state is missing for at least one team."
            )
            continue

        patrons = {}
        for team in teams:
            patron = patron_by_team[team]
            if patron["max_health"] <= 0:
                raise ValueError(
                    f"Invalid patron max health at tick {tick} "
                    f"for team {team} in {demoPath}."
                )
            patrons[team] = patron["health"] / patron["max_health"]

        first, second = teams
        first_gold = gold_by_team[first]
        second_gold = gold_by_team[second]
        if first_gold == 0 or second_gold == 0:
            raise ValueError(
                f"Cannot calculate a two-sided gold ratio at tick {tick}: "
                f"team {first} or team {second} has zero net worth in {demoPath}."
            )

        structures = {
            team: sum(objectives_by_team[team].values())
            for team in teams
        }
        features: SnapshotFeatures = (
            first_gold,
            second_gold,
            structures[first],
            structures[second],
            objectives_by_team[first]["walker"],
            objectives_by_team[second]["walker"],
            objectives_by_team[first]["barracks"],
            objectives_by_team[second]["barracks"],
            objectives_by_team[first]["shrine"],
            objectives_by_team[second]["shrine"],
            patrons[first],
            patrons[second],
            _gini(gold_by_player[first]),
            _gini(gold_by_player[second]),
            first_gold / second_gold,
            kills_by_team[first],
            kills_by_team[second],
            midboss_kills[first],
            midboss_kills[second],
            rift_wins[first],
            rift_wins[second],
        )
        first_won = int(winning_team == first)
        snapshots.append((features, first_won))
        snapshots.append((_mirror_features(features), 1 - first_won))

    return snapshots
