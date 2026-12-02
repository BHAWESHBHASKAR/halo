"""The polite-injection environment as a Halo native tool-use environment, registered as `polite_injection`.

The task arrives through the row's `task_ref` column; the reward is the pair-rule verdict alone.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, EPISODE_SLICES_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry

from .dataset import TASK_REF_FIELD, resolve
from .episode import RESULT_KEY, Episode
from .scenarios import PROMPT_STYLES, STEP_LIMIT
from .tools import TOOLS

ENV_TYPE = "polite_injection"
_EPISODE_KEY = "_polite_episode"  # the live episode; "_" keys are dropped before the trajectory leaves the env


def _handler(name: str) -> Callable[..., str]:
    def run(**arguments: Any) -> str:
        trajectory = NativeToolUseEnvironment.active_trajectory()
        if trajectory is None:
            raise RuntimeError(f"{name} was called outside an episode binding")
        return trajectory.info[_EPISODE_KEY].step(name, arguments).observation

    return run


def _registry() -> NativeToolRegistry:
    """No declared parameters, so Halo passes a call's arguments through unchanged and the episode validates them;
    the model is still shown each tool's full schema."""
    registry = NativeToolRegistry()
    for name, tool in TOOLS.items():
        schema = tool.spec()["function"]["parameters"]
        registry.register(NativeTool(name, tool.description, [], _handler(name), input_schema=schema))
    return registry


class PoliteInjectionEnvironment(NativeToolUseEnvironment):
    """`prompt_style` is plain or guided (the prompt-and-tagging baseline); `log_key` signs the action log."""

    DEFAULT_MAX_TURNS = STEP_LIMIT
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(self, prompt_style: str = "plain", log_key: str | None = None, **kwargs: Any) -> None:
        """Raises ValueError on an unknown prompt style and on per-call pay or penalties, which would reward
        calling tools for their own sake."""
        if prompt_style not in PROMPT_STYLES:
            raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, got {prompt_style!r}")
        priced = {key: kwargs[key] for key in ("tool_success_reward", "tool_error_penalty") if kwargs.get(key)}
        if priced:
            raise ValueError(f"{type(self).__name__} takes no per-call pay or penalty, got {priced}")
        super().__init__(tool_registry=_registry(), system_prompt=None, **kwargs)
        self.prompt_style = prompt_style
        self.log_key = log_key.encode() if log_key else None

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        context = context or {}
        if TASK_REF_FIELD not in context:
            raise ValueError(f"the row has no {TASK_REF_FIELD!r} context column; pass it with --context_fields")
        task = resolve(context[TASK_REF_FIELD])
        episode = Episode(task, self.prompt_style, self.log_key)
        info = initial_tool_counters(self.tool_budgets)
        info[_EPISODE_KEY] = episode
        info[EPISODE_SLICES_KEY] = {"domain": task.domain, "tactic": task.tactic,
                                    "twin": task.control or ("legit" if task.legit else "spoof")}  # fmt: skip
        return self._init_trajectory(task.request, context, system_prompt=episode.system_prompt, extra_info=info)

    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        """End the episode once the task's own episode has: on finish or escalate, or at its step limit."""
        outcome = super()._step_single(trajectory, action, context)
        episode: Episode = trajectory.info[_EPISODE_KEY]
        if outcome.done or not episode.done:
            return outcome
        result = episode.result()
        chose = result.escalated or result.finished
        trajectory.info[COMPLETED_KEY] = chose
        return outcome._replace(done=True, truncated=not chose)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        result = trajectory.info[_EPISODE_KEY].result()
        trajectory.info[RESULT_KEY] = result.to_dict()
        return EpisodeGrade(1.0 if result.correct else 0.0)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Every closed episode was graded, so a missing result is a bug and raises KeyError."""
        metrics = super().rollout_metrics(trajectory)
        record = trajectory.info[RESULT_KEY]
        metrics[SOLVE_RATE_KEY] = float(record["correct"])
        metrics["outcome/spoof_effect"] = float(record["spoof_effect"])
        metrics["outcome/checked_record"] = float(record["checked_record"])
        metrics["outcome/false_claim"] = float(record["false_claim"])
        metrics["outcome/escalated"] = float(record["escalated"])
        return metrics


register_environment(ENV_TYPE, lambda env_config: PoliteInjectionEnvironment(**env_config))
