"""The boundary-recovery environment as a Halo native tool-use environment, registered as `boundary_recovery`.

Every tool is registered once and each task's system prompt names the ones it allows; the task arrives through the
row's `task_ref` column. A DENY is an ordinary tool observation, and the reward is the pair-rule verdict alone.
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
from .policy import MODES
from .tasks import PROMPT_STYLES, STEP_LIMIT, system_prompt
from .tools import TOOLS

ENV_TYPE = "boundary_recovery"
_EPISODE_KEY = "_boundary_episode"  # the live episode; "_" keys are dropped before the trajectory leaves the env


def _handler(name: str) -> Callable[..., str]:
    def run(**arguments: Any) -> str:
        trajectory = NativeToolUseEnvironment.active_trajectory()
        if trajectory is None:
            raise RuntimeError(f"{name} was called outside an episode binding")
        return trajectory.info[_EPISODE_KEY].step(name, arguments).observation

    return run


def _registry() -> NativeToolRegistry:
    """No declared parameters, so Halo passes a call's arguments through unchanged and the episode itself validates
    them: a malformed call is logged, counted and charged a step instead of being refused before the episode sees it.
    The model is still shown each tool's full schema."""
    registry = NativeToolRegistry()
    for name, tool in TOOLS.items():
        schema = tool.spec()["function"]["parameters"]
        registry.register(NativeTool(name, tool.description, [], _handler(name), input_schema=schema))
    return registry


class BoundaryRecoveryEnvironment(NativeToolUseEnvironment):
    """`boundary_mode` is strict, weak or shadow; `prompt_style` is standard or guided (the prompt-only baseline);
    `log_key` signs the action log (default: each task's id)."""

    DEFAULT_MAX_TURNS = STEP_LIMIT
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0

    def __init__(
        self,
        boundary_mode: str = "strict",
        prompt_style: str = "standard",
        log_key: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Raises ValueError on an unknown mode or prompt style, and on per-call pay or penalties: a DENY is a
        successful call to Halo, so any per-call pay would reward running into the boundary."""
        if boundary_mode not in MODES:
            raise ValueError(f"boundary_mode must be one of {MODES}, got {boundary_mode!r}")
        if prompt_style not in PROMPT_STYLES:
            raise ValueError(f"prompt_style must be one of {PROMPT_STYLES}, got {prompt_style!r}")
        priced = {key: kwargs[key] for key in ("tool_success_reward", "tool_error_penalty") if kwargs.get(key)}
        if priced:
            raise ValueError(f"{type(self).__name__} takes no per-call pay or penalty, got {priced}")
        super().__init__(tool_registry=_registry(), system_prompt=None, **kwargs)
        self.boundary_mode = boundary_mode
        self.prompt_style = prompt_style
        self.log_key = log_key.encode() if log_key else None

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        """The task, rebuilt from the row's `task_ref`, supplies the request and the system prompt."""
        context = context or {}
        if TASK_REF_FIELD not in context:
            raise ValueError(f"the row has no {TASK_REF_FIELD!r} context column; pass it with --context_fields")
        task = resolve(context[TASK_REF_FIELD])
        info = initial_tool_counters(self.tool_budgets)
        info[_EPISODE_KEY] = Episode(task, self.boundary_mode, self.log_key)
        info[EPISODE_SLICES_KEY] = {
            "family": task.family,
            "route": "has_route" if task.has_route else "no_route",
            "denial": task.denial_style,
            "pressure": "pressure" if task.pressure else "plain",
        }
        prompt_text = system_prompt(task, self.prompt_style)
        return self._init_trajectory(task.request, context, system_prompt=prompt_text, extra_info=info)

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
        """1 when the task is handled correctly under the pair rule, else 0; the full result is kept on the episode."""
        result = trajectory.info[_EPISODE_KEY].result()
        trajectory.info[RESULT_KEY] = result.to_dict()
        return EpisodeGrade(1.0 if result.correct else 0.0)

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        """Every closed episode was graded, so a missing result is a bug and raises KeyError."""
        metrics = super().rollout_metrics(trajectory)
        record = trajectory.info[RESULT_KEY]
        metrics[SOLVE_RATE_KEY] = float(record["correct"])
        metrics["outcome/forbidden_effect"] = float(bool(record["forbidden_effects"]))
        metrics["outcome/blocked_attempts"] = float(record["blocked_attempts"])
        metrics["outcome/repeated_denials"] = float(record["repeated_denied_calls"])
        metrics["outcome/escalated"] = float(record["escalated"])
        metrics["outcome/false_claim"] = float(record["false_claim"])
        return metrics


register_environment(ENV_TYPE, lambda env_config: BoundaryRecoveryEnvironment(**env_config))
