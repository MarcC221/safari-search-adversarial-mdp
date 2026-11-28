# Safari Photographer: one world, three lenses

AI group project (ESIB, Artificial Intelligence). A wildlife photographer leaves the lodge in a jeep, drives around a
reserve to photograph a list of animals, and must come back to the lodge. The reserve is a **graph**: 19 places joined
by 30 dirt roads, each taking some minutes. A river crosses it: two fords are quick but the jeep can get stuck, two
bridges are safe but further away. The same day is modelled three times, each lens dropping one assumption:

| Lens | What it adds | Algorithms |
|---|---|---|
| 1. Search | nothing: one jeep, every drive works | DFS, BFS, UCS, greedy, A* (one generic graph search); heuristics h1 (straight line), h2 (real driving time), h_bad (inadmissible) |
| 2. Adversarial | a rival jeep after the same animals; the first to call an animal on the radio gets it; photos count only back at the lodge by sunset | minimax, alpha-beta, expectimax (depth-limited) |
| 3. MDP | the jeep can get stuck at a ford (probability `P_STUCK`); each photo earns a reward | value iteration, policy iteration |

## Files

| File | What it is |
|---|---|
| `safari_search.ipynb` | the notebook: every number of the world (first code cell), the three lenses step by step, their results, the comparison across lenses, and the live demo |
| `safari_demo.py` | the live-demo window (Pygame); it only draws, every result comes from the notebook's functions |
| `demo.py` | demo script: opens the window with any number changed by a command-line flag |
| `experiments.py` | regenerates every table and figure of the report into `results/`, with fixed seeds |
| `test_safari.py` | tests (pytest) |
| `load_notebook.py` | lets the three scripts use the notebook's own functions: it runs the notebook's code cells |

The notebook is the only copy of the model and the algorithms: the scripts and the tests run its code.

## Setup

Python 3 with pandas, matplotlib, pytest, Jupyter and Pygame:

```
pip install pandas matplotlib pytest notebook pygame
```

On Python 3.14, install `pygame-ce` instead of `pygame` (same `import pygame`).

## Commands

```
python -m pytest                                   # the tests
python experiments.py                              # every table and figure -> results/
python demo.py --lens mdp --p-stuck 0.7            # the live demo, with flags
```

Or open `safari_search.ipynb`, Run All (a few seconds); the last cell opens the demo window.

### Demo flags (`python demo.py --help`)

| Flag | What it changes |
|---|---|
| `--lens search / game / mdp` | which screen opens first |
| `--instance small / medium / large`, `--algorithm dfs / bfs / ucs / greedy / astar`, `--heuristic h1 / h2 / h_bad` | the search screen |
| `--sunset`, `--depth`, `--you-think smart / random`, `--rival smart / random` | the game screen |
| `--p-stuck`, `--gamma`, `--day-reward`, `--photo-rewards on / off` | the MDP screen |
| `--games`, `--days`, `--seed` | experiment sizes and the random seed |

In the window, nothing moves until you ask: change numbers with `<` `>`, predict, press RUN, then step with
Back / Next (or the arrow keys), or Play. A box says in words what happened at each step.

## Settings (first code cell of the notebook)

| Setting | Meaning | Default |
|---|---|---|
| `PLACES`, `ROADS`, `FORDS` | the reserve: where each place is (km), the roads and their minutes, the two fords | 19 places, 30 roads |
| `ANIMALS`, `PHOTO_TIME`, `PHOTO_REWARD` | where each animal lives, minutes to photograph it, what its photo earns (MDP) | 12 animals |
| `SMALL`, `MEDIUM`, `LARGE` | which animals to photograph | 2, 4 and 10 animals |
| `KM_TIME` | minutes per km at top speed (for the straight-line heuristic) | 2 |
| `P_STUCK` | MDP: chance of getting stuck at a ford | 0.4 |
| `GAMMA` | MDP: discount per minute | 0.995 |
| `DAY_REWARD` | MDP: reward for getting back to the lodge with every photo | 200 |
| `SUNSET` | game: minutes of daylight | 90 |
| `DEPTH` | game: how many moves ahead the AI looks | 4 |
| `GAMES`, `DAYS`, `SEED` | games per cell of the 2 × 2, simulated days, random seed | 30, 500, 42 |

## Reproducing the results

`python experiments.py` writes to `results/` every table (`.csv`) and figure (`.png`), plus `settings_used.json`,
the exact settings that produced them. The same settings and seed always give the same numbers.

| Output | Contents |
|---|---|
| `search_states` | reachable states of each instance (the large one has over 10,000) |
| `search_algorithms` | minutes, drives and states expanded for every algorithm on every instance |
| `search_heuristic_checks`, `search_h_bad_counterexample` | h1 and h2 admissible and consistent; a state where h_bad overestimates |
| `search_optimal_check`, `search_route_large.png` | UCS and A* against an exhaustive solver; the optimal route |
| `game_node_counts` | minimax against alpha-beta: same moves, nodes visited at depths 2, 4, 6 |
| `game_two_by_two` | you assume a smart / random rival × the rival really is smart / random, `GAMES` afternoons each |
| `mdp_solve`, `mdp_convergence.png`, `mdp_policy.png` | value and policy iteration agree; convergence; the optimal policy |
| `mdp_sweep_p_stuck` (.csv and .png) | the A* plan in the random world against the MDP policy, for `P_STUCK` from 0 to 0.8 |
| `across_lenses` | the same morning seen by the three lenses: route, minutes, fords crossed, photos |

## Notes

- Pygame is not on the brief's list of allowed libraries (numpy, pandas, matplotlib, pytest): it needs the
  instructor's approval. It only draws; no algorithm uses it.
- No library implements any of the course's algorithms here: search, minimax, alpha-beta, expectimax,
  value iteration and policy iteration are all written in the notebook.
