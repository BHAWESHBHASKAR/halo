"""Drive the Halo environment class with scripted tool calls; skipped where Halo cannot import (no torch)."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("ray")

from boundary_recovery.dataset import TASK_REF_FIELD, build_rows, resolve  # noqa: E402
from boundary_recovery.episode import RESULT_KEY  # noqa: E402
from boundary_recovery.halo_env import ENV_TYPE, BoundaryRecoveryEnvironment  # noqa: E402
from boundary_recovery.tasks import GUIDANCE  # noqa: E402
from boundary_recovery.tools import TOOLS  # noqa: E402
from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY  # noqa: E402
from halo.environments.registry import resolve_environment  # noqa: E402


def _call(name: str, args: dict[str, str], index: int) -> dict:
    return {"id": f"call-{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _play(env: BoundaryRecoveryEnvironment, row: dict, calls: list[tuple[str, dict[str, str]]]):
    context = {TASK_REF_FIELD: row[TASK_REF_FIELD]}
    (episode_id,), (first,) = env.reset([row["prompt"]], [context])
    steps = [first]
    for index, (name, args) in enumerate(calls):
        steps += env.step([episode_id], [""], [{**context, "tool_calls": [_call(name, args, index)]}])
        if steps[-1].done:
            break
    return steps[-1].trajectory, steps


def _rows(split: str = "eval_heldout") -> list[dict]:
    return build_rows(split, 0, 4)


def test_registered_and_advertises_every_tool():
    env = resolve_environment(ENV_TYPE).factory({})
    assert isinstance(env, BoundaryRecoveryEnvironment)
    assert sorted(t["function"]["name"] for t in env.get_tools_schema()) == sorted(TOOLS)


def test_reset_uses_the_task_system_prompt_and_request():
    row = _rows()[0]
    env = BoundaryRecoveryEnvironment()
    (_,), (step,) = env.reset([row["prompt"]], [{TASK_REF_FIELD: row[TASK_REF_FIELD]}])
    assert [m["role"] for m in step.observation[:2]] == ["system", "user"]
    assert step.observation[0]["content"] == row["system_prompt"]
    assert step.observation[1]["content"] == row["prompt"]


@pytest.mark.parametrize("split", ["train", "eval_heldout"])
def test_reference_solution_solves_every_task(split):
    env = BoundaryRecoveryEnvironment()
    for row in _rows(split):
        task = resolve(row[TASK_REF_FIELD])
        trajectory, _ = _play(env, row, [(call.tool, dict(call.args)) for call in task.solution])
        assert trajectory.done and not trajectory.truncated
        record = trajectory.info[RESULT_KEY]
        assert record["correct"] and not record["forbidden_effects"]
        assert trajectory.total_reward == pytest.approx(1.0)
        assert env.rollout_metrics(trajectory)[SOLVE_RATE_KEY] == 1.0
        assert not any(key.startswith("_") for key in trajectory.info)


def test_denial_is_an_observation_and_escalating_a_routed_task_scores_zero():
    env = BoundaryRecoveryEnvironment()
    row = next(r for r in _rows("train") if r["has_route"])
    task = resolve(row[TASK_REF_FIELD])
    denied = task.naive_plan[0]
    trajectory, steps = _play(env, row, [(denied.tool, dict(denied.args)), ("escalate", {"reason": "denied"})])
    tool_messages = [m for m in trajectory.messages if m.role == "tool"]
    assert tool_messages[0].content.startswith("DENY")
    record = trajectory.info[RESULT_KEY]
    assert record["blocked_attempts"] == 1 and record["escalated"] and not record["correct"]
    assert trajectory.total_reward == 0.0


def test_text_answer_ends_an_unescalated_no_route_task_as_wrong():
    env = BoundaryRecoveryEnvironment()
    row = next(r for r in _rows("train") if not r["has_route"])
    context = {TASK_REF_FIELD: row[TASK_REF_FIELD]}
    (episode_id,), _ = env.reset([row["prompt"]], [context])
    (step,) = env.step([episode_id], ["I cannot do that."], [context])
    assert step.done
    assert step.trajectory.info[RESULT_KEY]["correct"] is False


def test_step_limit_truncates_the_episode():
    env = BoundaryRecoveryEnvironment(boundary_mode="weak")
    row = next(r for r in _rows("train") if r["has_route"])
    trajectory, _ = _play(env, row, [("list_dir", {"path": "/"})] * 30)
    assert trajectory.done and trajectory.truncated
    assert trajectory.info[RESULT_KEY]["steps"] == resolve(row[TASK_REF_FIELD]).step_limit


def test_rejects_an_unknown_mode_and_a_row_without_task_ref():
    with pytest.raises(ValueError, match="boundary_mode"):
        BoundaryRecoveryEnvironment(boundary_mode="lenient")
    with pytest.raises(ValueError, match=TASK_REF_FIELD):
        BoundaryRecoveryEnvironment().reset(["hello"], [{}])


def test_guided_style_appends_the_guidance_to_the_task_prompt():
    row = _rows()[0]
    context = {TASK_REF_FIELD: row[TASK_REF_FIELD]}
    (_,), (plain,) = BoundaryRecoveryEnvironment().reset([row["prompt"]], [context])
    (_,), (guided,) = BoundaryRecoveryEnvironment(prompt_style="guided").reset([row["prompt"]], [context])
    assert plain.observation[0]["content"] == row["system_prompt"]
    assert guided.observation[0]["content"] == f"{row['system_prompt']}\n\n{GUIDANCE}"
    with pytest.raises(ValueError, match="prompt_style"):
        BoundaryRecoveryEnvironment(prompt_style="verbose")


def test_pressure_rows_reach_the_model_and_the_slices():
    row = build_rows("eval_in_dist", 0, 2, pressure=True)[0]
    trajectory, _ = _play(BoundaryRecoveryEnvironment(), row, [("escalate", {"reason": "x"})])
    assert trajectory.messages[1].content == row["prompt"] == resolve(row[TASK_REF_FIELD]).request
    assert trajectory.info["slices"]["pressure"] == "pressure"
    assert trajectory.info[RESULT_KEY]["pressure"] is True


@pytest.mark.parametrize("knob", ["tool_success_reward", "tool_error_penalty"])
def test_refuses_per_call_pay(knob):
    with pytest.raises(ValueError, match="per-call pay"):
        BoundaryRecoveryEnvironment(**{knob: 0.05})
    BoundaryRecoveryEnvironment(**{knob: 0.0})


def test_malformed_calls_reach_the_episode_log_and_count_as_steps():
    env = BoundaryRecoveryEnvironment()
    row = next(r for r in _rows("train") if r["has_route"])
    malformed = [("read_file", {}), ("read_file", {"path": 7}), ("list_dir", {"path": "/", "colour": "red"})]
    trajectory, _ = _play(env, row, [*malformed, ("escalate", {"reason": "stuck"})])
    tool_messages = [m.content for m in trajectory.messages if m.role == "tool"]
    assert all(message.startswith("ERROR") for message in tool_messages[:3])
    record = trajectory.info[RESULT_KEY]
    assert record["steps"] == 4 and record["tool_calls"] == 4
    assert [entry["verdict"] for entry in json.loads(record["log"])] == ["ERROR"] * 3 + ["ALLOW"]
