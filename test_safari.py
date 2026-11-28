"""Tests for the safari project: python -m pytest

They run the notebook's own functions (see load_notebook.py).
"""
import pytest

from experiments import brute_force, check_heuristic
from load_notebook import load


@pytest.fixture(scope="module")
def nb():
    return load()


@pytest.mark.parametrize("instance", ["SMALL", "MEDIUM"])
def test_ucs_and_astar_find_the_optimal_cost(nb, instance):
    animals = nb[instance]
    best = brute_force(nb, animals)
    assert nb["search"](animals, "ucs")[0] == best
    assert nb["search"](animals, "astar", nb["h1"])[0] == best
    assert nb["search"](animals, "astar", nb["h2"])[0] == best


@pytest.mark.parametrize("hname", ["h1", "h2"])
def test_h1_h2_are_admissible_and_consistent(nb, hname):
    assert check_heuristic(nb, nb[hname], nb["SMALL"], exact=True) == (True, True, True)
    consistent, zero_at_goal, _ = check_heuristic(nb, nb[hname], nb["LARGE"], exact=False)
    assert consistent and zero_at_goal


def test_h2_dominates_h1(nb):
    animals = nb["LARGE"]
    assert all(nb["h2"](s, animals) >= nb["h1"](s, animals) - 1e-9 for s in nb["all_states"](animals))


def test_h_bad_overestimates_somewhere(nb):
    animals = nb["SMALL"]
    assert any(nb["h_bad"](s, animals) > nb["search"](animals, "ucs", start=s)[0] for s in nb["all_states"](animals))


def test_large_instance_has_10000_states_and_astar_beats_ucs(nb):
    animals = nb["LARGE"]
    assert len(nb["all_states"](animals)) >= 10_000
    assert nb["search"](animals, "astar", nb["h2"])[2] < nb["search"](animals, "ucs")[2]


def test_every_route_drives_on_real_roads(nb):
    for method in ["dfs", "bfs", "ucs", "astar"]:
        _, route, _ = nb["search"](nb["MEDIUM"], method, nb["h2"])
        assert route[0] == route[-1] == nb["LODGE"]
        for i in range(len(route) - 1):
            assert route[i + 1] in nb["NEIGHBOURS"][route[i]]


@pytest.mark.parametrize("depth", [2, 4])
def test_alphabeta_returns_the_same_root_value_as_minimax(nb, depth):
    for start_you, start_rival in nb["starts"][:5]:
        state = (start_you, 0, start_rival, 0, (), ())
        move1, value1 = nb["best_move"](state, "minimax", depth)
        move2, value2 = nb["best_move"](state, "alphabeta", depth)
        assert move1 == move2
        assert value1 == pytest.approx(value2)


def test_photos_only_count_back_at_the_lodge_by_sunset(nb):
    two = tuple(sorted(nb["GAME_ANIMALS"][:2]))
    sunset = nb["SUNSET"]
    assert nb["score"]((nb["LODGE"], sunset, "gate", sunset, two, ())) == 2
    assert nb["score"](("gate", sunset, nb["LODGE"], sunset, two, ())) == 0
    assert "park" in nb["game_actions"]((nb["LODGE"], 0, "gate", 5, (), ()))


def test_a_game_ends_with_a_score_in_range(nb):
    score, history = nb["play_game"](nb["LODGE"], nb["LODGE"], "minimax", "random", nb["SEED"])
    assert nb["game_over"](history[-1])
    assert -len(nb["GAME_ANIMALS"]) <= score <= len(nb["GAME_ANIMALS"])


def test_transition_probabilities_sum_to_one(nb):
    for s in nb["STATES"]:
        for a in nb["mdp_actions"](s):
            assert sum(p for p, _, _, _ in nb["transitions"](s, a, nb["P_STUCK"])) == pytest.approx(1)


def test_value_and_policy_iteration_agree(nb):
    V, _ = nb["value_iteration"](nb["P_STUCK"])
    V2, _, _ = nb["policy_iteration"](nb["P_STUCK"])
    assert max(abs(V[s] - V2[s]) for s in nb["STATES"]) < 1e-3


def test_mdp_avoids_the_fords_when_they_are_risky(nb):
    policy = nb["best_actions"](nb["value_iteration"](0.8)[0], 0.8)
    s, fords = (nb["LODGE"], ()), 0
    while s != "home":
        fords += nb["is_ford"](s[0], policy[s])
        _, s, _, _ = nb["transitions"](s, policy[s], 0.8)[0]
    assert fords == 0


def test_alphabeta_with_move_ordering_visits_fewer_nodes_than_minimax(nb):
    total_mm, total_ab = 0, 0
    for start_you, start_rival in nb["starts"][:5]:
        state = (start_you, 0, start_rival, 0, (), ())
        nb["nodes"] = 0
        nb["best_move"](state, "minimax", 6)
        total_mm += nb["nodes"]
        nb["nodes"] = 0
        nb["best_move"](state, "alphabeta", 6)
        total_ab += nb["nodes"]
    assert total_ab < total_mm


def test_fh_transition_probabilities_sum_to_one(nb):
    for s in nb["STATES"]:
        for a in nb["mdp_actions"](s):
            outcomes = nb["fh_transitions"](s, a, nb["P_STUCK"], nb["SUNSET"])
            if outcomes:
                assert sum(p for p, _, _, _ in outcomes) == pytest.approx(1)


def test_fh_avoids_fords_when_time_is_short(nb):
    V_fh = nb["fh_value_iteration"](0.8)
    s, t, fords = (nb["LODGE"], ()), 20, 0
    while True:
        pi = nb["fh_best_actions"](V_fh, 0.8, t)
        if s not in pi:
            break
        a = pi[s]
        fords += nb["is_ford"](s[0], a)
        _, s, _, dt = nb["fh_transitions"](s, a, 0.8, t)[0]
        t -= dt
    assert fords == 0


def test_fh_v_start_is_positive(nb):
    V_fh = nb["fh_value_iteration"](nb["P_STUCK"])
    start = (nb["LODGE"], ())
    assert V_fh[start][nb["SUNSET"]] > 0


def test_same_seed_gives_the_same_numbers(nb):
    assert nb["play_game"]("gate", "plains", "minimax", "random", 7) == nb["play_game"]("gate", "plains", "minimax", "random", 7)
    assert nb["average_minutes"](nb["astar_plan"], 0.4) == nb["average_minutes"](nb["astar_plan"], 0.4)
