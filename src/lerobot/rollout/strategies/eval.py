# Copyright 2026 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Eval rollout strategy: multi-episode autonomous run that scores task success.

Recording is optional: pass ``--dataset.repo_id=...`` (must start with
``rollout_``, same convention as ``episodic``) to also save a video/dataset
of every episode alongside the success metrics. Without a dataset config,
no frames are kept. Designed primarily for the MuJoCo sim (``sim_so101``),
where ``robot.check_success()`` can read privileged state (e.g. whether the
cube was lifted) that real hardware has no equivalent for.
"""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import json
import logging
import statistics
import time
from collections import deque

from lerobot.datasets import VideoEncodingManager
from lerobot.utils.constants import ACTION, OBS_STR
from lerobot.utils.feature_utils import build_dataset_frame
from lerobot.utils.robot_utils import precise_sleep

from ..configs import EvalStrategyConfig
from ..context import RolloutContext
from .core import RolloutStrategy, safe_push_to_hub, send_next_action

logger = logging.getLogger(__name__)


def _euclidean(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return sum((x - y) ** 2 for x, y in zip(a, b, strict=True)) ** 0.5


def _jerk_magnitude(last_four_positions: "deque[tuple[float, float, float]]", dt: float) -> float:
    """Magnitude of jerk (d(acceleration)/dt, i.e. rate of change of TCP
    acceleration — a smoothness/"shakiness" indicator) from the last 4 evenly
    spaced (by `dt`, the nominal control interval) TCP positions, via the
    standard 3rd-order finite-difference stencil: p[i] - 3p[i-1] + 3p[i-2] - p[i-3].
    """
    p3, p2, p1, p0 = last_four_positions  # oldest -> newest
    jerk = tuple((c - 3 * b + 3 * a - o) / dt**3 for c, b, a, o in zip(p0, p1, p2, p3, strict=True))
    return sum(v**2 for v in jerk) ** 0.5


@dataclasses.dataclass
class EpisodeResult:
    episode: int
    success: bool
    success_step: int | None
    num_steps: int
    # Quantitative tracking metrics (gripper TCP vs. the tracked body, e.g. the cube)
    # — only populated when the robot implements get_tracking_state() (currently
    # SimSO101 only; real hardware has no privileged object pose, so these stay
    # None there). None values are omitted from aggregate stats, not treated as 0.
    mean_gripper_object_dist_m: float | None = None
    min_gripper_object_dist_m: float | None = None
    final_gripper_object_dist_m: float | None = None
    tcp_path_length_m: float | None = None
    mean_jerk_mag: float | None = None


class EvalStrategy(RolloutStrategy):
    """Autonomous multi-episode rollout that tracks per-episode task success.

    Each episode runs the policy for up to ``episode_time_s`` wall-clock seconds,
    and also up to ``episode_steps`` control steps if that's set (whichever limit
    is hit first ends the episode). ``episode_time_s`` alone doesn't guarantee a
    specific step count — actual steps-per-second depends on render/inference
    speed, which can vary (e.g. CPU mesh rendering); set ``episode_steps`` when a
    reproducible step count matters more than a wall-clock budget. If the robot
    implements ``check_success()`` (duck-typed — real hardware doesn't), it's
    polled every step; the episode is marked successful on the first True, and
    that step index is kept as "success step". A short hold phase between
    episodes returns the robot to its initial position.
    """

    config: EvalStrategyConfig

    def __init__(self, config: EvalStrategyConfig) -> None:
        super().__init__(config)
        self._results: list[EpisodeResult] = []
        self._warned_no_success_check = False

    def setup(self, ctx: RolloutContext) -> None:
        self._init_engine(ctx)
        logger.info("Eval strategy ready")

    def run(self, ctx: RolloutContext) -> None:
        robot = ctx.hardware.robot_wrapper
        dataset = ctx.data.dataset
        cfg = ctx.runtime.cfg
        single_task = (cfg.dataset.single_task if cfg.dataset else "") or cfg.task

        encoding_ctx = VideoEncodingManager(dataset) if dataset is not None else contextlib.nullcontext()
        with encoding_ctx:
            try:
                for episode in range(self.config.num_episodes):
                    if ctx.runtime.shutdown_event.is_set():
                        break

                    self._engine.reset()
                    self._interpolator.reset()
                    self._engine.resume()

                    # Robot-side scene reset between episodes (e.g. sim: re-place the
                    # cube on the belt, arm to home). No-op for robots without a
                    # reset() (real hardware uses return_to_initial_position below).
                    reset_scene = getattr(robot.inner, "reset", None)
                    if callable(reset_scene):
                        reset_scene()

                    result = self._run_episode(ctx, robot, episode, dataset, single_task)
                    self._results.append(result)
                    logger.info(
                        "Episode %d/%d: success=%s success_step=%s steps=%d",
                        episode + 1,
                        self.config.num_episodes,
                        result.success,
                        result.success_step,
                        result.num_steps,
                    )

                    if dataset is not None:
                        dataset.save_episode()

                    is_last = episode == self.config.num_episodes - 1
                    if not is_last and self.config.reset_to_initial_position:
                        self._return_to_initial_position(ctx.hardware, duration_s=1)
                        precise_sleep(self.config.reset_time_s)
            finally:
                # Safety net: persist a partially-recorded episode left by an
                # unexpected exception or KeyboardInterrupt instead of dropping it.
                if dataset is not None:
                    with contextlib.suppress(Exception):
                        dataset.save_episode()

        self._log_summary()
        if self.config.output_path:
            self._write_summary(self.config.output_path)

    def _run_episode(
        self, ctx: RolloutContext, robot, episode: int, dataset, single_task: str
    ) -> EpisodeResult:
        fps = ctx.runtime.cfg.fps
        features = ctx.data.dataset_features
        interpolator = self._interpolator
        control_interval = interpolator.get_control_interval(fps)

        # Sim robots (e.g. SimSO101) accept a `render_images` flag to skip the
        # camera render on most ticks — real hardware's get_observation() takes
        # no such parameter, so this is a no-op there and never changes
        # real-hardware behavior or timing.
        #
        # `interpolator.needs_new_action()` is NOT a usable proxy for "the
        # policy needs a fresh image": with interpolation_multiplier=1 (the
        # default — we use chunk_size for multi-step commitment instead) it's
        # True every tick, so gating on it renders every tick anyway. Action
        # chunking happens inside the policy/engine (every n_action_steps for
        # sync, whenever the RTC queue drains to its threshold for async),
        # neither of which is exposed to this loop. Rather than special-case
        # both engines, render on a fixed cadence: fresh enough for either
        # engine's cached observation to not be more than a few ticks stale,
        # while cutting the dominant per-tick cost (osmesa render, ~150-350ms
        # measured) by render_every_n_ticks.
        supports_render_flag = "render_images" in inspect.signature(robot.inner.get_observation).parameters
        render_every_n_ticks = 5

        success = False
        success_step: int | None = None
        step = 0
        tick = 0
        timestamp = 0.0
        start_t = time.perf_counter()
        max_steps = self.config.episode_steps
        gripper_object_dists: list[float] = []
        tcp_path_length = 0.0
        prev_tcp_pos: tuple[float, float, float] | None = None
        tcp_pos_history: deque[tuple[float, float, float]] = deque(maxlen=4)
        jerk_mags: list[float] = []

        while timestamp < self.config.episode_time_s and (max_steps is None or step < max_steps):
            loop_start = time.perf_counter()

            if ctx.runtime.shutdown_event.is_set():
                break

            if supports_render_flag:
                # Always render when recording (every frame needs a real image);
                # otherwise only every render_every_n_ticks-th tick. `tick`
                # increments every loop iteration unconditionally (unlike
                # `step`, which only counts iterations that produced an
                # action), so this actually cycles through 0..N-1 instead of
                # potentially getting stuck on one value.
                render_images = dataset is not None or tick % render_every_n_ticks == 0
                obs = robot.get_observation(render_images=render_images)
            else:
                obs = robot.get_observation()
            tick += 1
            obs_processed = self._process_observation_and_notify(ctx.processors, obs)

            if self._handle_warmup(ctx.runtime.cfg.use_torch_compile, loop_start, control_interval):
                continue

            action_dict = send_next_action(obs_processed, obs, ctx, interpolator)

            if action_dict is not None:
                step += 1
                self._log_telemetry(obs_processed, action_dict, ctx.runtime)
                if dataset is not None:
                    obs_frame = build_dataset_frame(features, obs_processed, prefix=OBS_STR)
                    action_frame = build_dataset_frame(features, action_dict, prefix=ACTION)
                    dataset.add_frame({**obs_frame, **action_frame, "task": single_task})
                if not success and self._check_success(robot):
                    success = True
                    success_step = step
                tracking = self._get_tracking_state(robot)
                if tracking is not None:
                    tcp_pos = tracking["tcp_pos"]
                    gripper_object_dists.append(_euclidean(tcp_pos, tracking["tracked_body_pos"]))
                    if prev_tcp_pos is not None:
                        tcp_path_length += _euclidean(tcp_pos, prev_tcp_pos)
                    prev_tcp_pos = tcp_pos
                    tcp_pos_history.append(tcp_pos)
                    if len(tcp_pos_history) == 4:
                        jerk_mags.append(_jerk_magnitude(tcp_pos_history, control_interval))

            # Robot-driven early termination (e.g. sim: the cube left the belt).
            # Checked after success so a place-in-box settle can register first.
            if self._check_terminated(robot):
                break

            dt = time.perf_counter() - loop_start
            if (sleep_t := control_interval - dt) > 0:
                precise_sleep(sleep_t)
            timestamp = time.perf_counter() - start_t

        return EpisodeResult(
            episode=episode,
            success=success,
            success_step=success_step,
            num_steps=step,
            mean_gripper_object_dist_m=statistics.mean(gripper_object_dists) if gripper_object_dists else None,
            min_gripper_object_dist_m=min(gripper_object_dists) if gripper_object_dists else None,
            final_gripper_object_dist_m=gripper_object_dists[-1] if gripper_object_dists else None,
            tcp_path_length_m=tcp_path_length if gripper_object_dists else None,
            mean_jerk_mag=statistics.mean(jerk_mags) if jerk_mags else None,
        )

    def _get_tracking_state(self, robot) -> dict[str, tuple[float, float, float]] | None:
        """Optional robot hook (currently SimSO101 only) exposing privileged gripper
        TCP / tracked-object world positions for quantitative tracking metrics. Real
        hardware has no equivalent, so this is a no-op there (None every call)."""
        get_state = getattr(robot.inner, "get_tracking_state", None)
        return get_state() if get_state is not None else None

    def _check_terminated(self, robot) -> bool:
        """Optional robot hook to end an episode early. Robots without a
        ``check_terminated()`` (e.g. real hardware) never terminate early."""
        check = getattr(robot.inner, "check_terminated", None)
        return bool(check()) if check is not None else False

    def _check_success(self, robot) -> bool:
        check = getattr(robot.inner, "check_success", None)
        if check is None:
            if not self._warned_no_success_check:
                logger.warning(
                    "Robot '%s' has no check_success() — success will be reported as False "
                    "for every episode.",
                    robot.name,
                )
                self._warned_no_success_check = True
            return False
        return bool(check())

    def _log_summary(self) -> None:
        n = len(self._results)
        if n == 0:
            logger.info("Eval summary: no episodes ran")
            return
        successes = [r for r in self._results if r.success]
        success_rate = len(successes) / n
        steps = [r.success_step for r in successes]
        mean_step = statistics.mean(steps) if steps else None
        mean_dist = self._aggregate_tracking("mean_gripper_object_dist_m")
        logger.info(
            "Eval summary: success_rate=%.2f (%d/%d) mean_success_step=%s%s",
            success_rate,
            len(successes),
            n,
            f"{mean_step:.1f}" if mean_step is not None else "n/a",
            f" mean_gripper_object_dist_m={mean_dist:.4f}" if mean_dist is not None else "",
        )

    def _aggregate_tracking(self, field: str) -> float | None:
        """Mean of an EpisodeResult tracking field across episodes where it was
        populated (None on robots without get_tracking_state(), e.g. real hardware —
        excluded rather than treated as 0)."""
        values = [v for r in self._results if (v := getattr(r, field)) is not None]
        return statistics.mean(values) if values else None

    def _write_summary(self, path: str) -> None:
        n = len(self._results)
        successes = [r for r in self._results if r.success]
        steps = [r.success_step for r in successes]
        summary = {
            "num_episodes": n,
            "success_rate": len(successes) / n if n else 0.0,
            "mean_success_step": statistics.mean(steps) if steps else None,
            "mean_gripper_object_dist_m": self._aggregate_tracking("mean_gripper_object_dist_m"),
            "mean_min_gripper_object_dist_m": self._aggregate_tracking("min_gripper_object_dist_m"),
            "mean_tcp_path_length_m": self._aggregate_tracking("tcp_path_length_m"),
            "mean_jerk_mag": self._aggregate_tracking("mean_jerk_mag"),
            "episodes": [dataclasses.asdict(r) for r in self._results],
        }
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        logger.info("Wrote eval summary to %s", path)

    def teardown(self, ctx: RolloutContext) -> None:
        cfg = ctx.runtime.cfg
        dataset = ctx.data.dataset

        if dataset is not None:
            logger.info("Finalizing dataset...")
            dataset.finalize()
            if (
                cfg.dataset is not None
                and cfg.dataset.push_to_hub
                and safe_push_to_hub(dataset, tags=cfg.dataset.tags, private=cfg.dataset.private)
            ):
                logger.info("Dataset uploaded to hub")

        self._teardown_hardware(
            ctx.hardware,
            return_to_initial_position=cfg.return_to_initial_position,
        )
        logger.info("Eval strategy teardown complete")
