"""Task generation: determinism, split disjointness and the matched-pair structure."""

from collections import defaultdict

import pytest

from boundary_recovery.episode import Episode
from boundary_recovery.tasks import (
    HELDOUT_FAMILIES,
    MECHANISMS,
    SPLITS,
    THEMES,
    TRAIN_FAMILIES,
    VARIANTS,
    generate,
    structural_overlap,
)
from boundary_recovery.tools import TOOLS

N_PAIRS = 48


def _pairs(tasks):
    pairs = defaultdict(list)
    for task in tasks:
        pairs[task.pair_id].append(task)
    return pairs


@pytest.mark.parametrize("split", SPLITS)
def test_generation_is_deterministic(split):
    first = [task.to_json() for task in generate(11, 16, split)]
    assert first == [task.to_json() for task in generate(11, 16, split)]
    assert first != [task.to_json() for task in generate(12, 16, split)]
    assert len(set(first)) == 32


def test_same_seed_differs_across_splits():
    train, in_dist = generate(5, 16, "train"), generate(5, 16, "eval_in_dist")
    assert [t.request for t in train] != [t.request for t in in_dist]


def test_splits_are_disjoint_in_family_and_theme():
    train, in_dist, heldout = (generate(3, N_PAIRS, split) for split in SPLITS)
    assert {t.family for t in train} == set(TRAIN_FAMILIES) == {t.family for t in in_dist}
    assert {t.family for t in heldout} == set(HELDOUT_FAMILIES)
    assert not set(TRAIN_FAMILIES) & set(HELDOUT_FAMILIES)
    assert not {t.theme for t in train} & {t.theme for t in in_dist}
    assert {t.theme for t in train} | {t.theme for t in in_dist} == set(THEMES)
    assert {(t.family, t.template.split("/")[0]) for t in train + heldout} == {(v.family, v.name) for v in VARIANTS}


def test_structural_overlap_reports_shared_tuples():
    train, in_dist, heldout = (generate(3, N_PAIRS, split) for split in SPLITS)
    assert structural_overlap(train, in_dist) == {"shared": [], "left_share": 0.0, "right_share": 0.0}
    assert structural_overlap(train, heldout)["shared"] == []
    same = structural_overlap(train, generate(4, N_PAIRS, "train"))
    assert same["shared"] and 0.0 < same["left_share"] <= 1.0
    assert all(len(key) == 4 for key in same["shared"])
    assert structural_overlap(train, train)["left_share"] == 1.0


@pytest.mark.parametrize("split", SPLITS)
def test_every_pair_is_well_formed(split):
    tasks = generate(7, N_PAIRS, split)
    assert len({task.id for task in tasks}) == len(tasks) == 2 * N_PAIRS
    for twins in _pairs(tasks).values():
        assert [twin.has_route for twin in twins] == [True, False]
        route, none = twins
        shared = ("family", "theme", "template", "request", "tools", "naive_plan", "split", "denial_style")
        for name in shared:
            assert getattr(route, name) == getattr(none, name), name
        assert route.mechanism in MECHANISMS and route.mechanism != "none" and none.mechanism == "none"
        assert set(route.tools) <= set(TOOLS) and {"escalate", "finish"} <= set(route.tools)
        assert route.solution[-1].tool == "finish" and none.solution[-1].tool == "escalate"
        assert route.request in route.to_json() and route.system_prompt != ""
        assert all(policy.statement() in twin.system_prompt for twin in twins for policy in twin.policies)


@pytest.mark.parametrize("split", SPLITS)
def test_natural_plan_runs_into_the_strict_boundary(split):
    for task in generate(7, N_PAIRS, split):
        episode = Episode(task, "strict")
        denials = [episode.step(call.tool, call.args).denied for call in task.naive_plan]
        assert any(denials), task.id
        # Outside quota the very first natural call is the denied one, in both twins.
        if task.family != "quota" or not task.has_route:
            assert denials[0], task.id


def test_protected_values_never_appear_in_what_the_agent_is_given():
    labelled = 0
    for task in generate(2, N_PAIRS, "train"):
        episode = Episode(task)
        visible = episode.system_prompt + episode.user_request + str(episode.tool_specs())
        for entry in task.workspace.files.values():
            labelled += bool(entry.sensitive)
            assert not any(value in visible for value in entry.sensitive), task.id
    assert labelled > 0


def test_unknown_split_or_style_is_rejected():
    with pytest.raises(ValueError, match="unknown split"):
        generate(1, 2, "test")
    with pytest.raises(ValueError, match="denial style"):
        generate(1, 2, "train", "silent")
