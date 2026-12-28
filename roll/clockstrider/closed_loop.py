"""Online tail-slack closed-loop controller for ClockStrider.

The open-loop arms (``L2``, ``L1+L2``) pick per-phase SM clocks from the
calibrated cost model once, before the run. That is safe only as long as the
rollout's tail behaves like the calibration. The closed loop watches the actual
per-step *tail slack* and adjusts:

* **step-down** -- when the observed tail finishes comfortably inside its
  deadline for ``patience`` consecutive evaluations, drop the phase clock by one
  ladder rung. Decode is stepped first because its latency elasticity is the
  lowest (see :mod:`roll.clockstrider.cost_model`).
* **safety veto** -- when the observed slack falls below ``veto_slack`` (or goes
  negative, i.e. the tail missed its deadline), immediately restore the phase to
  default Boost (``0`` = unlocked) and refuse further step-downs for
  ``veto_cooldown_steps`` steps.

Two properties the benchmark relies on:

**Warmup isolation.** Observations with ``step < warmup_steps`` are recorded for
provenance but are *not* fed back: no ``feedback_evals`` increment, no
step-down, no veto, no target change. Cold caches, CUDA-graph capture and
allocator growth therefore cannot move a clock target.

**Determinism.** The controller holds no randomness, no wall-clock reads, and no
floating-point accumulation whose order depends on threading. The same
observation sequence always yields the same decision sequence and the same
counters.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence

from roll.clockstrider.cost_model import DEVICES, PHASES, DeviceSpec

__all__ = [
    "TailObservation",
    "ControlDecision",
    "ClosedLoopConfig",
    "TailSlackController",
]


@dataclass(frozen=True)
class TailObservation:
    """One measured rollout step handed to the controller."""

    step: int
    phase: str
    tail_latency_s: float
    deadline_s: float
    tokens: int = 0
    energy_j: float = 0.0

    def __post_init__(self) -> None:
        if self.phase not in PHASES:
            raise ValueError(f"unknown phase {self.phase!r}")
        if self.deadline_s <= 0:
            raise ValueError("deadline_s must be positive")
        if self.tail_latency_s < 0:
            raise ValueError("tail_latency_s must be non-negative")

    @property
    def slack(self) -> float:
        """Fractional headroom: ``1 - tail/deadline``. Negative means a miss."""
        return 1.0 - self.tail_latency_s / self.deadline_s


@dataclass(frozen=True)
class ControlDecision:
    """What the controller did with one observation."""

    step: int
    phase: str
    action: str  # "warmup_isolated" | "hold" | "step_down" | "veto" | "cooldown_hold"
    slack: float
    mhz_before: int
    mhz_after: int
    counted_as_feedback: bool
    reason: str

    @property
    def changed(self) -> bool:
        return self.mhz_before != self.mhz_after


@dataclass(frozen=True)
class ClosedLoopConfig:
    """Controller gains. All thresholds are fractions of the tail deadline."""

    device_family: str = "h100"
    warmup_steps: int = 5
    #: Step down only when slack stays above this for ``patience`` evaluations.
    step_down_slack: float = 0.12
    #: Restore Boost when slack drops below this (0.0 == exactly on deadline).
    veto_slack: float = 0.02
    patience: int = 2
    veto_cooldown_steps: int = 3
    #: Phases the loop is allowed to touch, lowest-elasticity first.
    controlled_phases: Sequence[str] = ("decode", "prefill", "update")
    #: Never step below this fraction of the family's boost clock. The floor is
    #: additionally relaxed to any lower *initial* target the cost model picked,
    #: so an aggressive open-loop lock is never silently clamped upward.
    min_mhz_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.device_family not in DEVICES:
            raise ValueError(f"unknown device family {self.device_family!r}")
        if self.warmup_steps < 0 or self.patience < 1 or self.veto_cooldown_steps < 0:
            raise ValueError("warmup_steps/patience/veto_cooldown_steps out of range")
        if not 0.0 <= self.veto_slack < self.step_down_slack <= 1.0:
            raise ValueError("require 0 <= veto_slack < step_down_slack <= 1")
        for phase in self.controlled_phases:
            if phase not in PHASES:
                raise ValueError(f"unknown controlled phase {phase!r}")


@dataclass
class _PhaseState:
    mhz: int
    consecutive_ok: int = 0
    cooldown_until_step: int = -1
    vetoed: bool = False


class TailSlackController:
    """Deterministic, warmup-isolated tail-slack controller.

    Parameters
    ----------
    config:
        Gains and warmup isolation window.
    initial_targets:
        Starting per-phase MHz. ``0`` means unlocked / default Boost; the
        controller resolves it to the family's boost clock before stepping.
    """

    def __init__(self, config: ClosedLoopConfig, initial_targets: Optional[Dict[str, int]] = None) -> None:
        self.config = config
        self.device: DeviceSpec = DEVICES[config.device_family]
        self._ladder: List[int] = self.device.clock_ladder()
        targets = dict(initial_targets or {})
        configured_floor = self.device.clamp_mhz(
            int(round(self.device.sm_mhz_boost * config.min_mhz_fraction)))
        lowest_initial = min(
            [self.device.clamp_mhz(int(targets[p])) for p in config.controlled_phases
             if int(targets.get(p, 0)) > 0] or [configured_floor])
        self._floor = min(configured_floor, lowest_initial)
        self._state: Dict[str, _PhaseState] = {}
        for phase in config.controlled_phases:
            requested = int(targets.get(phase, 0))
            self._state[phase] = _PhaseState(mhz=self.device.clamp_mhz(requested or self.device.sm_mhz_boost))
        self._unlocked: Dict[str, bool] = {p: not int(targets.get(p, 0)) for p in config.controlled_phases}

        self.feedback_evals = 0
        self.applied_step_downs = 0
        self.applied_vetoes = 0
        self.targets_changed = 0
        self.warmup_observations = 0
        self.decisions: List[ControlDecision] = []

    # ---- targets -------------------------------------------------------

    def targets(self) -> Dict[str, int]:
        """Current per-phase MHz locks (``0`` == unlocked / default Boost)."""
        return {p: (0 if self._unlocked[p] else s.mhz) for p, s in self._state.items()}

    def nonzero_mhz_locks(self) -> int:
        return sum(1 for v in self.targets().values() if v > 0)

    def _next_rung_down(self, mhz: int) -> int:
        lower = [m for m in self._ladder if m < mhz and m >= self._floor]
        return max(lower) if lower else mhz

    # ---- feedback ------------------------------------------------------

    def observe(self, obs: TailObservation) -> ControlDecision:
        """Feed one measured step. Returns the decision taken."""
        cfg = self.config
        state = self._state.get(obs.phase)
        current = 0 if state is None else (0 if self._unlocked[obs.phase] else state.mhz)

        if obs.step < cfg.warmup_steps:
            self.warmup_observations += 1
            decision = ControlDecision(
                step=obs.step, phase=obs.phase, action="warmup_isolated", slack=obs.slack,
                mhz_before=current, mhz_after=current, counted_as_feedback=False,
                reason=f"step {obs.step} < warmup_steps {cfg.warmup_steps}; feedback suppressed",
            )
            self.decisions.append(decision)
            return decision

        if state is None:
            decision = ControlDecision(
                step=obs.step, phase=obs.phase, action="hold", slack=obs.slack,
                mhz_before=current, mhz_after=current, counted_as_feedback=False,
                reason=f"phase {obs.phase!r} is not under closed-loop control",
            )
            self.decisions.append(decision)
            return decision

        self.feedback_evals += 1
        before = current

        if obs.slack < cfg.veto_slack:
            # Safety veto: give the phase its full clock back immediately.
            state.consecutive_ok = 0
            state.cooldown_until_step = obs.step + cfg.veto_cooldown_steps
            state.vetoed = True
            state.mhz = self.device.sm_mhz_boost
            self._unlocked[obs.phase] = True
            self.applied_vetoes += 1
            after = 0
            if after != before:
                self.targets_changed += 1
            decision = ControlDecision(
                step=obs.step, phase=obs.phase, action="veto", slack=obs.slack,
                mhz_before=before, mhz_after=after, counted_as_feedback=True,
                reason=(f"slack {obs.slack:.4f} < veto_slack {cfg.veto_slack}; "
                        f"unlocked to default Boost, cooldown through step {state.cooldown_until_step}"),
            )
            self.decisions.append(decision)
            return decision

        if obs.step <= state.cooldown_until_step:
            state.consecutive_ok = 0
            decision = ControlDecision(
                step=obs.step, phase=obs.phase, action="cooldown_hold", slack=obs.slack,
                mhz_before=before, mhz_after=before, counted_as_feedback=True,
                reason=f"post-veto cooldown through step {state.cooldown_until_step}",
            )
            self.decisions.append(decision)
            return decision

        if obs.slack > cfg.step_down_slack:
            state.consecutive_ok += 1
            if state.consecutive_ok >= cfg.patience:
                state.consecutive_ok = 0
                resolved = state.mhz if not self._unlocked[obs.phase] else self.device.sm_mhz_boost
                nxt = self._next_rung_down(resolved)
                if nxt != resolved:
                    state.mhz = nxt
                    self._unlocked[obs.phase] = False
                    self.applied_step_downs += 1
                    self.targets_changed += 1
                    decision = ControlDecision(
                        step=obs.step, phase=obs.phase, action="step_down", slack=obs.slack,
                        mhz_before=before, mhz_after=nxt, counted_as_feedback=True,
                        reason=(f"slack {obs.slack:.4f} > step_down_slack {cfg.step_down_slack} for "
                                f"{cfg.patience} evals; {resolved} -> {nxt} MHz"),
                    )
                    self.decisions.append(decision)
                    return decision
                reason = f"already at floor {self._floor} MHz"
            else:
                reason = f"slack ok, {state.consecutive_ok}/{cfg.patience} toward step-down"
        else:
            state.consecutive_ok = 0
            reason = f"slack {obs.slack:.4f} within [{cfg.veto_slack}, {cfg.step_down_slack}]"

        decision = ControlDecision(
            step=obs.step, phase=obs.phase, action="hold", slack=obs.slack,
            mhz_before=before, mhz_after=before, counted_as_feedback=True, reason=reason,
        )
        self.decisions.append(decision)
        return decision

    def observe_all(self, observations: Sequence[TailObservation]) -> List[ControlDecision]:
        return [self.observe(o) for o in observations]

    # ---- reporting -----------------------------------------------------

    def report(self) -> Dict[str, object]:
        """Counters the benchmark serialises into ``result.json``."""
        return {
            "feedback_evals": self.feedback_evals,
            "applied_step_downs": self.applied_step_downs,
            "applied_vetoes": self.applied_vetoes,
            "targets_changed": self.targets_changed,
            "warmup_observations": self.warmup_observations,
            "warmup_steps_isolated": self.config.warmup_steps,
            "final_targets_mhz": self.targets(),
            "nonzero_mhz_locks": self.nonzero_mhz_locks(),
            "clock_floor_mhz": self._floor,
        }

    def decision_log(self) -> List[Dict[str, object]]:
        return [asdict(d) for d in self.decisions]
