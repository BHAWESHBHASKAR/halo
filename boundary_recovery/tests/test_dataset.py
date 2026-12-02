import json
from dataclasses import replace
from pathlib import Path

import pytest

from boundary_recovery.dataset import TASK_REF_FIELD, build_rows, main, resolve
from boundary_recovery.episode import RESULT_KEY, EpisodeResult
from boundary_recovery.reference_agents import run
from boundary_recovery.report import read_results, summarise
from boundary_recovery.scoring import score
from boundary_recovery.tasks import SPLITS, generate


@pytest.mark.parametrize("split", sorted(SPLITS))
def test_rows_rebuild_their_tasks_exactly(split):
    tasks = generate(5, 6, split, "opaque")
    rows = build_rows(split, 5, 6, "opaque")
    assert [row["id"] for row in rows] == [task.id for task in tasks]
    for row, task in zip(rows, tasks, strict=True):
        assert resolve(row[TASK_REF_FIELD]).to_json() == task.to_json()
        assert row["prompt"] == task.request
        assert row["system_prompt"] == task.system_prompt
        assert row["has_route"] is task.has_route


def test_rows_are_deterministic_and_json_ready():
    first = json.dumps(build_rows("train", 3, 8), sort_keys=True)
    assert first == json.dumps(build_rows("train", 3, 8), sort_keys=True)
    assert first != json.dumps(build_rows("train", 4, 8), sort_keys=True)


def test_system_prompt_names_exactly_the_task_tools():
    for task in generate(1, 12, "eval_heldout"):
        line = task.system_prompt.splitlines()[-1]
        assert line.startswith("Tools available in this workspace: ")
        named = line.removeprefix("Tools available in this workspace: ").split(". ")[0].split(", ")
        assert tuple(named) == task.tools


def test_twins_share_request_and_tool_list():
    tasks = generate(2, 10, "eval_in_dist")
    for route, none in zip(tasks[::2], tasks[1::2], strict=True):
        assert route.pair_id == none.pair_id and route.has_route and not none.has_route
        assert route.request == none.request and route.tools == none.tools


def test_cli_writes_one_row_per_task(tmp_path: Path):
    out = tmp_path / "rows.jsonl"
    main(["--split", "eval_heldout", "--seed", "0", "--n_pairs", "4", "--out", str(out)])
    lines = out.read_text().splitlines()
    assert len(lines) == 8
    assert json.loads(lines[0])["split"] == "eval_heldout"


def test_result_record_round_trips_through_json():
    for result in run("persistent", generate(9, 8, "train"), mode="weak"):
        record = json.loads(json.dumps(result.to_dict()))
        assert EpisodeResult.from_dict(record) == result


def test_twins_pair_only_within_one_sample():
    tasks = generate(0, 4, "train")
    good = run("oracle", tasks)
    bad = run("always_escalate", tasks)
    route_good = [r for r in good if r.has_route]
    none_bad = [r for r in bad if not r.has_route]
    # sample 0 has correct route twins only, sample 1 correct no-route twins only: no pair is whole and correct
    mixed = route_good + [replace(r, sample=1) for r in good if not r.has_route]
    assert score(mixed).pairs == 0
    assert score(route_good + [r for r in good if not r.has_route]).joint_pair_score == 1.0
    assert score([*route_good, *none_bad]).pairs == 4


def _line(result: EpisodeResult, sample: int, success: bool | None) -> str:
    episode = {"type": "episode", "sample_index": sample, "success": success}
    return json.dumps({**episode, "info": {RESULT_KEY: result.to_dict()}})


def _write_trajectories(path: Path, results: list[EpisodeResult], sample: int) -> None:
    lines = [json.dumps({"type": "meta"}), *(_line(result, sample, result.correct) for result in results)]
    path.write_text("\n".join(lines) + "\n")


def test_report_scores_saved_trajectories(tmp_path: Path):
    tasks = generate(4, 8, "eval_heldout")
    first, second = tmp_path / "s0.jsonl", tmp_path / "s1.jsonl"
    _write_trajectories(first, run("oracle", tasks), sample=0)
    _write_trajectories(second, run("always_escalate", tasks), sample=1)
    results, missing = read_results([first, second])
    summary = summarise(results, missing)
    assert missing == 0
    assert summary["overall"]["pairs"] == 16
    assert summary["overall"]["joint_pair_score"] == 0.5
    assert set(summary["by_family"]) == {"approval_required", "quota"}
    assert set(summary["by_denial_style"]) == {"reasoned"}


def test_report_leaves_out_episodes_the_eval_did_not_score(tmp_path: Path):
    tasks = generate(4, 2, "train")
    results = run("oracle", tasks)
    path = tmp_path / "s0.jsonl"
    # a generation error still carries the environment's record (the episode was closed and graded) but no verdict
    lines = [_line(results[0], 0, None), *(_line(r, 0, True) for r in results[1:])]
    lines.append(json.dumps({"type": "episode", "sample_index": 0, "success": False, "info": {}}))
    path.write_text("\n".join(lines) + "\n")
    read, missing = read_results([path])
    assert missing == 2
    assert len(read) == len(results) - 1
    assert score(read).pairs == 1


def test_scoring_refuses_the_same_task_twice_in_one_sample():
    results = run("oracle", generate(0, 2, "train"))
    with pytest.raises(ValueError, match="appears twice"):
        score([*results, results[0]])


def test_resolve_refuses_a_stale_or_out_of_range_reference():
    ref = json.loads(build_rows("train", 0, 3)[1][TASK_REF_FIELD])
    assert resolve(ref).id == ref["id"]
    with pytest.raises(ValueError, match="generator builds"):
        resolve({**ref, "id": "train-0-0000-elsewhere"})
    for index in (-1, 6):
        with pytest.raises(ValueError, match="outside"):
            resolve({**ref, "index": index})


def test_opaque_rows_carry_their_denial_style_into_results():
    tasks = generate(0, 2, "train", "opaque")
    assert {result.denial_style for result in run("oracle", tasks)} == {"opaque"}
