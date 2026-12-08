# winlock

real-time win-rate estimation for deadlock

## Notes

* Training data: [Deadlock API](https://api.deadlock-api.com/docs)
  * RESTful API
* Input: current match state (most wrt. time)
  * Souls (team): determines who is leading
  * Structures (team, hp): determines win state
  * Rejuv credits (individual/team, current number)
  * Rift (team, having won the last rift)
  * Bridge buffs (individual)
  * Team composition
    * Synergy (having two specific heroes on the same team)
    * Hero strength (individual hero strength depending on souls and game
      progress, i.e., lane, mid-, endgame)
* Model
  * Linear/logistic regression
  * Neural network
  * Continuous RL methods
* Output: confidence from 0 to 1 in the given team winning

MOST IMPORTANT: SOULS & STRUCTURES WRT TIME

## Replay snapshots

`transform(demo_path, snapshot_rate)` returns the extracted `Snapshot` rows.
Only completed 6v6 demos are used; other roster sizes are logged and skipped.
Each sampled tick produces two rows, ordered by `team_num` and then mirrored
for the other team's perspective, with the winner label reversed for the
mirrored row. The team "souls" value uses player `gold_net_worth`; player and
objective states carry forward between recorded ticks, while mid-boss and Rift
counts include events up to that tick.

Logistic regression variables

* Independent variables
  1. Basic model (simple summary stats)
     * Team gold (sum)
     * Enemy gold (sum)
     * Total structures alive (count)
     * Enemy total structures alive (count)
  2. Intermediate model (objectives)
     * Team number of walkers alive (count)
     * Enemy number of walkers alive (count)
     * Team number of base guardians alive (count)
     * Enemy number of base guardians alive (count)
     * Team number of shrines alive (count)
     * Enemy number of shrines alive (count)
     * Patron health (number)
     * Enemy patron health (number)
  3. Advanced model (economy)
     * Gold distribution (Gini coefficient)
     * Enemy gold distribution (Gini coefficient)
     * Teams gold ratio (team/enemy)
     * Team kills (count)
     * Enemy team kills (count)
     * Mid boss kills (count)
     * Enemy mid boss kills (count)
     * Rift wins (count)
     * Enemy rift wins (count)
* Dependent variables
  * Match win rate (log-odds)
