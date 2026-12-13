"""Regenerate every table and figure of the report into results/, with fixed seeds.

Every number comes from the notebook's own functions (see load_notebook.py).

    python experiments.py              # the notebook's settings and SEED
    python experiments.py --seed 7     # the same experiments with another seed
"""
import argparse
import json
import math
import os
import random
import statistics
import time
from itertools import permutations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from load_notebook import load

SETTINGS = ["PLACES", "ROADS", "FORDS", "ANIMALS", "PHOTO_TIME", "PHOTO_REWARD", "LODGE", "KM_TIME",
            "SMALL", "MEDIUM", "LARGE", "P_STUCK", "GAMMA", "DAY_REWARD", "SUNSET", "DEPTH", "GAMES", "DAYS", "SEED"]


def save(table, name):
    table.to_csv(os.path.join(OUT, name + ".csv"), index=False)
    print(f"\n== {name}\n{table.to_string(index=False)}")


def save_figure(name):
    plt.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", dpi=120)
    plt.close("all")


def trimmed(path):
    """Read a saved figure without its white margins (so panels can sit side by side at a readable size)."""
    from PIL import Image, ImageChops
    im = Image.open(path).convert("RGB")
    box = ImageChops.difference(im, Image.new("RGB", im.size, "white")).getbbox()
    return plt.imread(path)[box[1]:box[3], box[0]:box[2]] if box else plt.imread(path)


def brute_force(nb, animals):
    """Exhaustive solver: try every order of the animals (fine for a few animals)."""
    best = math.inf
    for order in permutations(animals):
        total, here = 0, nb["LODGE"]
        for animal in order:
            total += nb["walk"](here, nb["ANIMALS"][animal])
            here = nb["ANIMALS"][animal]
        best = min(best, total + nb["walk"](here, nb["LODGE"]))
    return best + sum(nb["PHOTO_TIME"][a] for a in animals)


def check_heuristic(nb, h, animals, exact):
    """Consistent on every edge? 0 at the goal? Admissible (compared with UCS from every state, if exact)?"""
    states = nb["all_states"](animals)
    consistent = all(h(s, animals) <= nb["cost"](s, p, animals) + h(nb["result"](s, p, animals), animals) + 1e-9
                     for s in states for p in nb["actions"](s, animals))
    zero_at_goal = all(h(s, animals) == 0 for s in states if nb["is_goal"](s, animals))
    if not exact:
        return consistent, zero_at_goal, "implied (consistent + 0 at goal)"
    admissible = all(h(s, animals) <= nb["search"](animals, "ucs", start=s)[0] + 1e-9 for s in states)
    return consistent, zero_at_goal, admissible


def search_experiments(nb):
    nb["draw"]("The reserve (green = lodge, gold = animals of the large list, dashed = fords, blue band = river)")
    save_figure("reserve_map")

    instances = {"small": nb["SMALL"], "medium": nb["MEDIUM"], "large": nb["LARGE"]}
    rows = []
    for name, animals in instances.items():
        states = nb["all_states"](animals)
        branching = [len(nb["actions"](s, animals)) for s in states]
        rows.append((name, len(animals), len(nb["PLACES"]) * 2 ** len(animals), len(states),
                     round(sum(branching) / len(branching), 2), max(branching)))
    save(pd.DataFrame(rows, columns=["instance", "animals", "upper bound (places x 2^animals)", "reachable states",
                                     "mean branching factor", "max branching factor"]), "search_states")

    rows = []
    for method, hname in [("dfs", None), ("bfs", None), ("ucs", None), ("greedy", "h2"),
                          ("astar", "h1"), ("astar", "h2"), ("astar", "h_bad")]:
        for name, animals in instances.items():
            h = nb[hname] if hname else None
            g, route, expanded = nb["search"](animals, method, h)
            times = []
            for _ in range(5):  # median of 5 runs; machine-dependent, unlike every other number
                t0 = time.perf_counter()
                nb["search"](animals, method, h)
                times.append((time.perf_counter() - t0) * 1000)
            rows.append((method + (" " + hname if hname else ""), name, g, len(route) - 1, expanded,
                         round(statistics.median(times), 2)))
    save(pd.DataFrame(rows, columns=["algorithm", "instance", "minutes", "drives", "expanded", "time (ms)"]),
         "search_algorithms")

    rows = []
    for name, animals in instances.items():
        for hname in ["h1", "h2", "h_bad"]:
            rows.append((name, hname, *check_heuristic(nb, nb[hname], animals, exact=(name != "large"))))
    save(pd.DataFrame(rows, columns=["instance", "heuristic", "consistent", "0 at goal", "admissible"]),
         "search_heuristic_checks")

    small = nb["SMALL"]
    for s in sorted(nb["all_states"](small)):
        true_cost = nb["search"](small, "ucs", start=s)[0]
        if nb["h_bad"](s, small) > true_cost:
            save(pd.DataFrame([(s[0], ", ".join(s[1]) or "none", nb["h_bad"](s, small), true_cost)],
                              columns=["place", "photos taken", "h_bad", "true cost"]), "search_h_bad_counterexample")
            break

    rows = [(name, brute_force(nb, animals), nb["search"](animals, "ucs")[0], nb["search"](animals, "astar", nb["h2"])[0])
            for name, animals in instances.items() if name != "large"]
    save(pd.DataFrame(rows, columns=["instance", "exhaustive solver", "UCS", "A* h2"]), "search_optimal_check")

    g, route, expanded = nb["search"](nb["LARGE"], "astar", nb["h2"])
    nb["draw"](f"A* route, large instance: {g} minutes", route=route)
    save_figure("search_route_large")

    panels = []
    for method, hname, label in [("astar", "h2", "A* (h2)"), ("greedy", "h2", "greedy (h2)"),
                                 ("astar", "h_bad", "A* (h_bad)")]:
        g, route, expanded = nb["search"](nb["LARGE"], method, nb[hname])
        nb["draw"](f"{label}: {g} minutes, {expanded} expanded", route=route)
        save_figure(f"_panel_{method}_{hname}")
        panels.append(os.path.join(OUT, f"_panel_{method}_{hname}.png"))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.2), gridspec_kw={"wspace": 0.02})
    for ax, path in zip(axes, panels):
        ax.imshow(trimmed(path))
        ax.axis("off")
        os.remove(path)
    plt.tight_layout()
    save_figure("search_plans_large")


def game_experiments(nb):
    rows = []
    methods = ["minimax", "alphabeta"]
    for depth in [1, 2, 3, 4, 5, 6]:
        counts, same, roots = {m: 0 for m in methods}, True, []
        for start_you, start_rival in nb["starts"][:5]:
            state = (start_you, 0, start_rival, 0, (), ())
            moves = {}
            for method in methods:
                nb["nodes"] = 0
                moves[method] = nb["best_move"](state, method, depth)
                counts[method] += nb["nodes"]
            roots.append(moves["minimax"][1])
            same = same and all(moves[m][0] == moves["minimax"][0] and abs(moves[m][1] - moves["minimax"][1]) < 1e-9
                                for m in methods)
        rows.append((depth, round(sum(roots) / len(roots), 2), counts["minimax"], counts["alphabeta"], same))
    table = pd.DataFrame(rows, columns=["depth", "root value (mean of 5 starts)", "minimax nodes",
                                        "alpha-beta + ordering nodes", "same move and value"])
    save(table, "game_node_counts")
    plt.figure(figsize=(6, 3.5))
    for col, label in [("minimax nodes", "minimax"), ("alpha-beta + ordering nodes", "alpha-beta (with move ordering)")]:
        plt.semilogy(table["depth"], table[col], marker="o", label=label)
    plt.xlabel("depth limit")
    plt.ylabel("nodes visited (5 starts, log scale)")
    plt.legend()
    plt.grid(alpha=0.3)
    save_figure("game_nodes_vs_depth")

    rows = []
    for you in ["minimax", "expectimax"]:
        for rival in ["optimal", "random"]:
            scores = [nb["play_game"](a, b, you, rival, nb["SEED"] + i)[0] for i, (a, b) in enumerate(nb["starts"])]
            rows.append((you, rival, sum(scores) / len(scores), sum(s > 0 for s in scores), sum(s == 0 for s in scores),
                         sum(s < 0 for s in scores)))
    save(pd.DataFrame(rows, columns=["you assume", "rival really is", "mean score (you - rival)", "won", "tied", "lost"]),
         "game_two_by_two")


def fh_mdp_experiments(nb):
    start = (nb["LODGE"], ())
    rows, V_fh_default = [], None
    for p_stuck in [0.0, 0.2, 0.4, 0.6, 0.8]:
        V_fh_p = nb["fh_value_iteration"](p_stuck)
        V_inf_p = nb["value_iteration"](p_stuck)[0]
        rows.append((p_stuck, V_fh_p[start][nb["SUNSET"]], V_inf_p[start]))
        if p_stuck == nb["P_STUCK"]:
            V_fh_default = V_fh_p
    save(pd.DataFrame(rows, columns=["P_STUCK", "FH-MDP V(start)", "Inf-MDP V(start)"]),
         "fh_mdp_vs_inf")

    for t, label in [(nb["SUNSET"], "full_day"), (30, "30min")]:
        policy = nb["fh_best_actions"](V_fh_default, nb["P_STUCK"], t)
        nb["draw"](f"FH-MDP policy at t={t} remaining (P_STUCK={nb['P_STUCK']})",
                   arrows={s[0]: a for s, a in policy.items() if s[1] == ()},
                   animals=nb["MDP_ANIMALS"])
        save_figure(f"fh_mdp_policy_{label}")


def mdp_experiments(nb):
    start = (nb["LODGE"], ())
    V, changes = nb["value_iteration"](nb["P_STUCK"])
    V2, _, rounds = nb["policy_iteration"](nb["P_STUCK"])
    gap = max(abs(V[s] - V2[s]) for s in nb["STATES"])
    save(pd.DataFrame([(len(nb["STATES"]), len(changes), rounds, gap, V[start])],
                      columns=["states", "value iteration sweeps", "policy iteration rounds", "largest gap", "V(start)"]),
         "mdp_solve")

    plt.figure(figsize=(6, 3))
    plt.semilogy(changes)
    plt.xlabel("iteration")
    plt.ylabel("biggest change in V")
    plt.title("Value iteration converges")
    save_figure("mdp_convergence")

    policy = nb["best_actions"](V, nb["P_STUCK"])
    nb["draw"](f"Best road from each place, no photos yet (P_STUCK = {nb['P_STUCK']})",
               arrows={s[0]: a for s, a in policy.items() if s[1] == ()}, animals=nb["MDP_ANIMALS"])
    save_figure("mdp_policy")

    s_ford = ("spring", ())
    save(pd.DataFrame([(f"{s_ford}", "meadow", p, f"{nxt}", round(reward, 2), t)
                       for p, nxt, reward, t in nb["transitions"](s_ford, "meadow", nb["P_STUCK"])],
                      columns=["state", "action", "probability", "next state", "reward", "minutes"]),
         "mdp_transition_example")

    fig_paths = []
    for p_stuck in [0.0, nb["P_STUCK"]]:
        pol = nb["best_actions"](nb["value_iteration"](p_stuck)[0], p_stuck)
        nb["draw"](f"MDP policy, no photos yet (P_STUCK = {p_stuck})",
                   arrows={s[0]: a for s, a in pol.items() if s[1] == ()}, animals=nb["MDP_ANIMALS"])
        save_figure(f"_policy_{p_stuck}")
        fig_paths.append(os.path.join(OUT, f"_policy_{p_stuck}.png"))
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"wspace": 0.02})
    for ax, path in zip(axes, fig_paths):
        ax.imshow(trimmed(path))
        ax.axis("off")
        os.remove(path)
    plt.tight_layout()
    save_figure("mdp_policy_two_values")

    def days_as_planned(policy, p_stuck):
        """Share of DAYS simulated days that never get stuck at a ford (the day goes as planned)."""
        rng, good = random.Random(nb["SEED"]), 0
        for _ in range(nb["DAYS"]):
            s, stuck = start, False
            while s != "home":
                outcomes = nb["transitions"](s, policy[s], p_stuck)
                k = rng.choices(range(len(outcomes)), weights=[o[0] for o in outcomes])[0]
                stuck = stuck or k == 1
                s = outcomes[k][1]
            good += not stuck
        return good / nb["DAYS"]

    def fords_on_policy(policy):
        s, count = start, 0
        while s != "home":
            count += nb["is_ford"](s[0], policy[s])
            s = nb["transitions"](s, policy[s], 0.0)[0][1]
        return count

    rows = []
    for p_stuck in [0.0, 0.2, 0.4, 0.6, 0.8]:
        mdp_policy = nb["best_actions"](nb["value_iteration"](p_stuck)[0], p_stuck)
        rows.append((p_stuck, days_as_planned(mdp_policy, p_stuck), days_as_planned(nb["astar_plan"], p_stuck),
                     fords_on_policy(mdp_policy)))
    save(pd.DataFrame(rows, columns=["P_STUCK", "MDP days as planned", "A* days as planned", "fords on MDP route"]),
         "mdp_success_rates")

    rows = []
    for p_stuck in [0.0, 0.2, 0.4, 0.6, 0.8]:
        mdp_policy = nb["best_actions"](nb["value_iteration"](p_stuck)[0], p_stuck)
        rows.append((p_stuck, nb["evaluate_policy"](nb["astar_plan"], p_stuck)[start],
                     nb["evaluate_policy"](mdp_policy, p_stuck)[start],
                     nb["average_minutes"](nb["astar_plan"], p_stuck), nb["average_minutes"](mdp_policy, p_stuck)))
    sweep = pd.DataFrame(rows, columns=["P_STUCK", "A* return", "MDP return", "A* minutes", "MDP minutes"])
    save(sweep, "mdp_sweep_p_stuck")
    sweep.plot(x="P_STUCK", y=["A* return", "MDP return"], marker="o", figsize=(6, 3), title="Expected return")
    save_figure("mdp_sweep_p_stuck")


def across_lenses(nb):
    def fords(route):
        count = 0
        for i in range(len(route) - 1):
            if nb["is_ford"](route[i], route[i + 1]):
                count += 1
        return count

    g, search_route, _ = nb["search"](nb["MEDIUM"], "astar", nb["h2"])

    policy = nb["best_actions"](nb["value_iteration"](nb["P_STUCK"])[0], nb["P_STUCK"])
    s, mdp_route, mdp_minutes = (nb["LODGE"], ()), [nb["LODGE"]], 0
    while s != "home":
        _, s, _, t = nb["transitions"](s, policy[s], nb["P_STUCK"])[0]
        mdp_route.append(nb["LODGE"] if s == "home" else s[0])
        mdp_minutes += t

    score, history = nb["play_game"](nb["LODGE"], nb["LODGE"], "minimax", "optimal", nb["SEED"])
    game_route = [history[0][0]]
    for state in history[1:]:
        if state[0] != game_route[-1]:
            game_route.append(state[0])
    end = history[-1]
    counted = len(end[4]) if nb["home_in_time"](end[0], end[1]) else 0

    save(pd.DataFrame([
        ("Search (A*)", "no rival, fords never fail", " > ".join(search_route), g, fords(search_route),
         f"{len(nb['MEDIUM'])} of {len(nb['MEDIUM'])}"),
        (f"MDP (P_STUCK {nb['P_STUCK']})", "no rival, fords can fail", " > ".join(mdp_route), mdp_minutes,
         fords(mdp_route), f"{len(nb['MDP_ANIMALS'])} of {len(nb['MDP_ANIMALS'])}"),
        ("Game (minimax vs smart rival)", f"a rival, sunset at {nb['SUNSET']}, fords never fail",
         " > ".join(game_route), end[1], fords(game_route), f"{counted} of {len(nb['GAME_ANIMALS'])} (score {score:+d})"),
    ], columns=["lens", "assumes", "route from the lodge", "minutes", "fords crossed", "photos"]), "across_lenses")


def main():
    global OUT
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, help="random seed (default: the notebook's SEED)")
    ap.add_argument("--out", default="results", help="folder for the tables and figures")
    args = ap.parse_args()

    nb = load({"SEED": args.seed} if args.seed is not None else None)
    plt.show = lambda *_: None
    OUT = args.out
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "settings_used.json"), "w", encoding="utf-8") as f:
        json.dump({name: nb[name] for name in SETTINGS}, f, indent=1)

    search_experiments(nb)
    game_experiments(nb)
    mdp_experiments(nb)
    fh_mdp_experiments(nb)
    across_lenses(nb)
    print(f"\nall tables (.csv) and figures (.png) written to {OUT}/")


if __name__ == "__main__":
    main()
