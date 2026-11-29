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
