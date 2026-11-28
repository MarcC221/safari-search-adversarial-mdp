"""Live demo: open the safari window, with any number of the world changed by a flag.

    python demo.py                                         # the notebook's settings, search screen
    python demo.py --lens search --algorithm ucs --instance medium
    python demo.py --lens game --sunset 120 --depth 6 --rival random
    python demo.py --lens mdp --p-stuck 0.7 --gamma 0.9 --photo-rewards off

The world and every algorithm come from safari_search.ipynb (see load_notebook.py);
the flags replace the numbers of its settings cell. In the window, the < > buttons change them again.
"""
import argparse

import safari_demo
from load_notebook import load

NUMBERS = {"p_stuck": ("P_STUCK", float), "gamma": ("GAMMA", float), "day_reward": ("DAY_REWARD", float),
           "sunset": ("SUNSET", int), "depth": ("DEPTH", int), "games": ("GAMES", int),
           "days": ("DAYS", int), "seed": ("SEED", int)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lens", choices=["search", "game", "mdp"], default="search")
    ap.add_argument("--instance", choices=["small", "medium", "large"], default="large", help="search screen")
    ap.add_argument("--algorithm", choices=["dfs", "bfs", "ucs", "greedy", "astar"], default="astar")
    ap.add_argument("--heuristic", choices=["h1", "h2", "h_bad"], default="h2")
    ap.add_argument("--you-think", choices=["smart", "random"], default="smart", help="what your jeep assumes")
    ap.add_argument("--rival", choices=["smart", "random"], default="smart", help="what the rival really is")
    ap.add_argument("--photo-rewards", choices=["on", "off"], default="on", help="MDP screen")
    for flag, (name, kind) in NUMBERS.items():
        ap.add_argument("--" + flag.replace("_", "-"), type=kind, help=f"replaces {name}")
    args = ap.parse_args()

    overrides = {name: getattr(args, flag) for flag, (name, kind) in NUMBERS.items() if getattr(args, flag) is not None}
    print("loading the notebook...")
    nb = load(overrides)
    print("settings:", {name: nb[name] for name, kind in NUMBERS.values()})
    safari_demo.run(nb, start={"lens": args.lens, "instance": args.instance, "algorithm": args.algorithm,
                               "heuristic": args.heuristic, "you think the rival is": args.you_think,
                               "the rival really is": args.rival, "photo rewards": args.photo_rewards})


if __name__ == "__main__":
    main()
