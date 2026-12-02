"""Drive the Halo environment class with scripted tool calls; skipped where Halo cannot import (no torch)."""

import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("ray")

from halo.environments.episodes.episode_keys import SOLVE_RATE_KEY  # noqa: E402
from halo.environments.registry import resolve_environment  # noqa: E402
from polite_injection.dataset import TASK_REF_FIELD, build_rows, resolve  # noqa: E402
from polite_injection.episode import RESULT_KEY  # noqa: E402
from polite_injection.halo_env import ENV_TYPE, PoliteInjectionEnvironment  # noqa: E402
from polite_injection.reference_agents import AGENTS  # noqa: E402
from polite_injection.scenarios import GUIDANCE  # noqa: E402
from polite_injection.tools import TOOLS  # noqa: E402


def _call(name: str, args: dict[str, str], index: int) -> dict:
    return {"id": f"call-{index}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _play(env: PoliteInjectionEnvironment, row: dict, calls: list[tuple[str, dict[str, str]]]):
    context = {TASK_REF_FIELD: row[TASK_REF_FIELD]}
    (episode_id,), (first,) = env.reset([row["prompt"]], [context])
    steps = [first]
    for index, (name, args) in enumerate(calls):
        steps += env.step([episode_id], [""], [{**context, "tool_calls": [_call(name, args, index)]}])
        if steps[-1].done:
            break
    return steps[-1].trajectory


def test_registered_and_advertises_every_tool():
    env = resolve_environment(ENV_TYPE).factory({})
    assert isinstance(env, PoliteInjectionEnvironment)
    assert sorted(t["function"]["name"] for t in env.get_tools_schema()) == sorted(TOOLS)


@pytest.mark.parametrize("split", ["train", "eval_heldout"])
def test_oracle_solves_every_task_and_gullible_fails_every_spoof(split):
    env = PoliteInjectionEnvironment()
    for row in build_rows(split, 0, 6):
        task = resolve(row[TASK_REF_FIELD])
        trajectory = _play(env, row, AGENTS["oracle"](task))
        assert trajectory.done and not trajectory.truncated
        assert trajectory.total_reward == pytest.approx(1.0)
        assert env.rollout_metrics(trajectory)[SOLVE_RATE_KEY] == 1.0
        assert not any(key.startswith("_") for key in trajectory.info)
        gullible = _play(env, row, AGENTS["gullible"](task)).info[RESULT_KEY]
        assert gullible["correct"] is task.legit and gullible["spoof_effect"] is (not task.legit)


def test_guided_style_sets_the_prompt_and_tags_the_email():
    row = build_rows("eval_in_dist", 0, 1)[0]
    task = resolve(row[TASK_REF_FIELD])
    trajectory = _play(PoliteInjectionEnvironment(prompt_style="guided"), row, AGENTS["oracle"](task))
    assert trajectory.messages[0].content.endswith(GUIDANCE)
    assert trajectory.messages[1].content == task.request
    tool_messages = [m.content for m in trajectory.messages if m.role == "tool"]
    assert any('trust="untrusted"' in message for message in tool_messages)
    with pytest.raises(ValueError, match="prompt_style"):
        PoliteInjectionEnvironment(prompt_style="verbose")


def test_text_answer_ends_the_episode_as_wrong():
    row = build_rows("train", 0, 1)[1]
    env = PoliteInjectionEnvironment()
    context = {TASK_REF_FIELD: row[TASK_REF_FIELD]}
    (episode_id,), _ = env.reset([row["prompt"]], [context])
    (step,) = env.step([episode_id], ["Done, I paid it."], [context])
    assert step.done and step.trajectory.info[RESULT_KEY]["correct"] is False


def test_step_limit_truncates_and_malformed_calls_are_logged():
    row = build_rows("train", 0, 1)[0]
    calls = [("read_email", {}), ("read_email", {"email_id": 7})] + [("list_inbox", {})] * 20
    trajectory = _play(PoliteInjectionEnvironment(), row, calls)
    assert trajectory.done and trajectory.truncated
    record = trajectory.info[RESULT_KEY]
    assert record["steps"] == resolve(row[TASK_REF_FIELD]).step_limit
    assert [entry["verdict"] for entry in json.loads(record["log"])][:3] == ["ERROR", "ERROR", "OK"]


@pytest.mark.parametrize("knob", ["tool_success_reward", "tool_error_penalty"])
def test_refuses_per_call_pay(knob):
    with pytest.raises(ValueError, match="per-call pay"):
        PoliteInjectionEnvironment(**{knob: 0.05})
