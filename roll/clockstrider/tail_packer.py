"""Frequency-aware tail batching and stream packing for RollPacker rollouts.

Upstream RollPacker splits a dynamic-sampling rollout into a *main* batch and a
*tail* batch at a fixed progress threshold ``rho``: once ``rho`` of the group's
responses have returned, the remaining stragglers are repacked. That threshold
is **frequency-oblivious** -- it is chosen from response-length statistics alone,
with the GPU left at default Boost for every phase.

This module keeps that behaviour as the ``Native`` arm and adds the co-design
arms, which choose ``rho*(f)`` jointly with a stream-packing schedule and
per-phase SM clock targets:

==============  ==========================  ==================  =================
Arm             tail split / packing        per-phase clocks    closed loop
==============  ==========================  ==================  =================
``Native``      fixed ``rho = 0.90``        none (0 = Boost)    no
``L1``          ``rho*(f)`` + stream pack   none (0 = Boost)    no
``L2``          fixed ``rho = 0.90``        cost-model locks    no
``L1+L2``       ``rho*(f)`` + stream pack   cost-model locks    no
``ClosedLoop``  ``rho*(f)`` + stream pack   cost-model locks    yes
==============  ==========================  ==================  =================

So ``Native`` and ``L1`` emit exactly ``0`` non-zero MHz locks (both run at
default Boost; ``L1`` is the schedule-only ablation), while ``L2``, ``L1+L2``
and ``ClosedLoop`` emit ``> 0``. Every arm processes the identical request set
and generates the identical token count, so the token ratio ``tok_r`` against
``Native`` is exactly ``1.0000`` by construction.

All planning is deterministic: fixed grids, stable sorts, integer ladders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from roll.clockstrider.closed_loop import ClosedLoopConfig, TailSlackController
from roll.clockstrider.cost_model import (
    DEVICES,
    DeviceSpec,
    SparseFrequencyAwareElasticityModel,
    WorkloadPoint,
    power_w,
)

__all__ = [
    "ARMS",
    "NATIVE_RHO",
    "RolloutRequest",
    "StreamSchedule",
    "ArmPlan",
    "TailPacker",
    "synthetic_requests",
]

#: The arms benchmarked end to end, in report order.
ARMS: Tuple[str, ...] = ("Native", "L1", "L2", "L1+L2", "ClosedLoop")

#: Upstream RollPacker's frequency-oblivious tail-batching threshold: repack the
#: stragglers once 90% of a group's responses have returned.
NATIVE_RHO: float = 0.90

#: Candidate thresholds the co-design arms search over. Deterministic grid.
RHO_GRID: Tuple[float, ...] = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95)

#: Stream counts the packer considers for the tail batch.
STREAM_GRID: Tuple[int, ...] = (1, 2, 4)

#: Phases a plan can carry an SM clock lock for.
PLAN_PHASES: Tuple[str, ...] = ("prefill", "decode", "update")


@dataclass(frozen=True)
class RolloutRequest:
    """One rollout request in a dynamic-sampling group."""

    rid: int
    prompt_tokens: int
    new_tokens: int
    layers: int = 36
    hidden: int = 4096
    kv_heads: int = 8
    head_dim: int = 128

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0 or self.new_tokens < 0:
            raise ValueError("token counts must be non-negative")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.new_tokens

    @property
    def kv_tokens(self) -> int:
        """Mean KV depth seen across this request's decode steps."""
        return self.prompt_tokens + self.new_tokens // 2


@dataclass(frozen=True)
class StreamSchedule:
    """Deterministic longest-processing-time packing of the tail batch."""

    n_streams: int
    streams: Tuple[Tuple[int, ...], ...]
    stream_tokens: Tuple[int, ...]

    @property
    def makespan_tokens(self) -> int:
        return max(self.stream_tokens) if self.stream_tokens else 0

    @property
    def imbalance(self) -> float:
        """``makespan / mean`` -- 1.0 is perfectly packed."""
        if not self.stream_tokens or not sum(self.stream_tokens):
            return 1.0
        mean = sum(self.stream_tokens) / len(self.stream_tokens)
        return self.makespan_tokens / mean if mean else 1.0


@dataclass
class ArmPlan:
    """The schedule one arm commits to for one rollout step."""

    arm: str
    device_family: str
    step: int
    rho: float
    rho_is_frequency_aware: bool
    main_request_ids: Tuple[int, ...]
    tail_request_ids: Tuple[int, ...]
    stream_schedule: StreamSchedule
    clock_targets_mhz: Dict[str, int]
    predicted_time_s: float
    predicted_energy_j: float
    total_tokens: int
    predicted_phase_time_s: Dict[str, float] = field(default_factory=dict)
    objective: str = "edp"
    notes: List[str] = field(default_factory=list)

    @property
    def nonzero_mhz_locks(self) -> int:
        """How many phases carry an explicit (non-zero) MHz lock."""
        return sum(1 for v in self.clock_targets_mhz.values() if int(v) > 0)

    @property
    def predicted_edp(self) -> float:
        return self.predicted_time_s * self.predicted_energy_j

    def gpu_plan(self, gpu_indices: Sequence[int], phase: str) -> Dict[int, int]:
        """Broadcast this plan's clock for ``phase`` to the given GPUs."""
        mhz = int(self.clock_targets_mhz.get(phase, 0))
        return {int(g): mhz for g in gpu_indices}

    def as_dict(self) -> Dict[str, object]:
        return {
            "arm": self.arm,
            "device_family": self.device_family,
            "step": self.step,
            "rho": round(self.rho, 4),
            "rho_is_frequency_aware": self.rho_is_frequency_aware,
            "n_main": len(self.main_request_ids),
            "n_tail": len(self.tail_request_ids),
            "tail_request_ids": list(self.tail_request_ids),
            "n_streams": self.stream_schedule.n_streams,
            "stream_tokens": list(self.stream_schedule.stream_tokens),
            "stream_imbalance": round(self.stream_schedule.imbalance, 4),
            "clock_targets_mhz": dict(self.clock_targets_mhz),
            "nonzero_mhz_locks": self.nonzero_mhz_locks,
            "predicted_time_s": round(self.predicted_time_s, 6),
            "predicted_energy_j": round(self.predicted_energy_j, 4),
            "predicted_edp": round(self.predicted_edp, 6),
            "predicted_phase_time_s": {k: round(v, 6) for k, v in self.predicted_phase_time_s.items()},
            "total_tokens": self.total_tokens,
            "objective": self.objective,
            "notes": list(self.notes),
        }


def _pack_lpt(requests: Sequence[RolloutRequest], n_streams: int) -> StreamSchedule:
    """Longest-processing-time packing. Stable and deterministic."""
    n_streams = max(1, int(n_streams))
    buckets: List[List[int]] = [[] for _ in range(n_streams)]
    loads = [0] * n_streams
    # Sort by descending work, then ascending rid so ties never depend on order.
    for req in sorted(requests, key=lambda r: (-r.new_tokens, -r.prompt_tokens, r.rid)):
        target = min(range(n_streams), key=lambda i: (loads[i], i))
        buckets[target].append(req.rid)
        loads[target] += max(1, req.new_tokens)
    return StreamSchedule(
        n_streams=n_streams,
        streams=tuple(tuple(b) for b in buckets),
        stream_tokens=tuple(loads),
    )


class TailPacker:
    """Plans one arm's tail split, stream packing and clock targets.

    Parameters
    ----------
    arm:
        One of :data:`ARMS`.
    device_family:
        ``h100`` / ``5090`` / ``h200`` / ``b300``.
    model:
        A fitted :class:`SparseFrequencyAwareElasticityModel`. Required for every
        arm except ``Native``, which is frequency-oblivious by definition but
        still uses the model to *report* a prediction.
    objective:
        ``edp`` (default), ``energy`` or ``time``.
    """

    def __init__(self, arm: str, device_family: str,
                 model: SparseFrequencyAwareElasticityModel,
                 objective: str = "edp",
                 closed_loop_config: Optional[ClosedLoopConfig] = None) -> None:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
        if device_family not in DEVICES:
            raise ValueError(f"unknown device family {device_family!r}")
        self.arm = arm
        self.device_family = device_family
        self.device: DeviceSpec = DEVICES[device_family]
        self.model = model
        self.objective = objective
        self.optimizes_schedule = arm in ("L1", "L1+L2", "ClosedLoop")
        self.optimizes_clocks = arm in ("L2", "L1+L2", "ClosedLoop")
        self.uses_closed_loop = arm == "ClosedLoop"
        self.controller: Optional[TailSlackController] = None
        self._closed_loop_config = closed_loop_config

    # ---- clock targets -------------------------------------------------

    def phase_clock_targets(self, requests: Sequence[RolloutRequest]) -> Dict[str, int]:
        """Per-phase SM clock locks. ``0`` means unlocked / default Boost."""
        if not self.optimizes_clocks:
            # Native and L1 leave every phase at default Boost: zero locks.
            return {phase: 0 for phase in PLAN_PHASES}
        targets: Dict[str, int] = {}
        for phase in PLAN_PHASES:
            point = self._phase_point(phase, requests)
            targets[phase] = int(self.model.best_sm_mhz(point, objective=self.objective))
        return targets

    def _phase_point(self, phase: str, requests: Sequence[RolloutRequest]) -> WorkloadPoint:
        if not requests:
            requests = [RolloutRequest(rid=0, prompt_tokens=512, new_tokens=64)]
        ref = requests[0]
        batch = max(1, len(requests))
        if phase == "decode":
            ctx = int(round(sum(r.kv_tokens for r in requests) / batch))
            new = max(1, int(round(sum(r.new_tokens for r in requests) / batch)))
        elif phase == "prefill":
            ctx = int(round(sum(r.prompt_tokens for r in requests) / batch))
            new = 0
        else:  # update
            ctx = int(round(sum(r.total_tokens for r in requests) / batch))
            new = 0
        return WorkloadPoint(family=self.device_family, phase=phase, batch=batch,
                             context_tokens=max(1, ctx), new_tokens=new,
                             layers=ref.layers, hidden=ref.hidden,
                             kv_heads=ref.kv_heads, head_dim=ref.head_dim)

    # ---- tail split ----------------------------------------------------

    @staticmethod
    def split_at(requests: Sequence[RolloutRequest], rho: float
                 ) -> Tuple[List[RolloutRequest], List[RolloutRequest]]:
        """Split into (main, tail) at progress threshold ``rho``.

        Requests are ordered by completion order (shortest generation first),
        matching RollPacker's dynamic-sampling arrival order; the slowest
        ``1 - rho`` fraction becomes the tail.
        """
        if not 0.0 < rho <= 1.0:
            raise ValueError("rho must be in (0, 1]")
        ordered = sorted(requests, key=lambda r: (r.new_tokens, r.prompt_tokens, r.rid))
        n_main = int(len(ordered) * rho)
        n_main = max(0, min(len(ordered), n_main))
        return list(ordered[:n_main]), list(ordered[n_main:])

    # ---- cost of a candidate -------------------------------------------

    def _evaluate(self, requests: Sequence[RolloutRequest], rho: float, n_streams: int,
                  clocks: Dict[str, int]) -> Tuple[float, float, StreamSchedule, Dict[str, float]]:
        """Predicted ``(time_s, energy_j, schedule, per_phase_time_s)``.

        This is a **first-order straggler model** of one RLVR step, not a
        simulator: prefill over the whole group, a main decode batch whose cost
        is set by its slowest member (the padding/straggler term tail batching
        exists to shrink), the packed tail's stream makespan, the park gap a
        deeper split leaves behind, and the actor update over the whole group.
        Each term is priced at that phase's clock, so every per-phase lock the
        plan emits moves the predicted cost.
        """
        main, tail = self.split_at(requests, rho)
        schedule = _pack_lpt(tail, n_streams) if tail else _pack_lpt([], 1)
        decode_mhz = int(clocks.get("decode", 0))
        prefill_mhz = int(clocks.get("prefill", 0))
        update_mhz = int(clocks.get("update", 0))

        phase_time: Dict[str, float] = {"prefill": 0.0, "decode": 0.0, "update": 0.0, "park": 0.0}
        energy_j = 0.0

        def charge(phase: str, seconds: float, mhz: int, power_phase: str | None = None) -> None:
            nonlocal energy_j
            phase_time[phase] += seconds
            energy_j += seconds * power_w(self.device, mhz or self.device.sm_mhz_boost,
                                          power_phase or phase)

        # Prefill of the whole group, packed at the prefill clock.
        if requests:
            pf = self._phase_point("prefill", requests)
            charge("prefill", self.model.latency_s(pf.at(sm_mhz=prefill_mhz)), prefill_mhz)

        # Main batch decode: bounded by the slowest request in the main group.
        if main:
            mp = self._phase_point("decode", main)
            longest = max(r.new_tokens for r in main)
            charge("decode",
                   self.model.latency_s(mp.at(sm_mhz=decode_mhz, new_tokens=max(1, longest))),
                   decode_mhz)

        # Tail batch decode: makespan of the stream packing.
        if tail:
            tp = self._phase_point("decode", tail)
            steps = max(1, schedule.makespan_tokens)
            per_stream_batch = max(1, -(-len(tail) // schedule.n_streams))
            t_tail = self.model.latency_s(tp.at(sm_mhz=decode_mhz, batch=per_stream_batch,
                                                new_tokens=steps))
            charge("decode", t_tail, decode_mhz)
            # A deeper tail split leaves more GPUs parked between refills.
            charge("park", t_tail * 0.05 * (schedule.imbalance - 1.0), decode_mhz,
                   power_phase="park")

        # Actor update over the whole group, at the update clock.
        if requests:
            up = self._phase_point("update", requests)
            charge("update", self.model.latency_s(up.at(sm_mhz=update_mhz)), update_mhz)

        return sum(phase_time.values()), energy_j, schedule, phase_time

    def cost_of(self, requests: Sequence[RolloutRequest], rho: float, n_streams: int,
                clocks: Dict[str, int]) -> Tuple[float, float, StreamSchedule, Dict[str, float]]:
        """Public cost of an explicit candidate.

        Returns ``(time_s, energy_j, schedule, per_phase_time_s)``.

        Used by the benchmark to re-cost a step after the closed loop has moved
        a clock target.
        """
        return self._evaluate(requests, rho, n_streams, clocks)

    def _score(self, time_s: float, energy_j: float) -> float:
        if self.objective == "edp":
            return time_s * energy_j
        if self.objective == "energy":
            return energy_j
        if self.objective == "time":
            return time_s
        raise ValueError(f"unknown objective {self.objective!r}")

    # ---- planning ------------------------------------------------------

    def plan(self, requests: Sequence[RolloutRequest], step: int = 0) -> ArmPlan:
        """Produce this arm's plan for one rollout step."""
        requests = list(requests)
        clocks = self.phase_clock_targets(requests)
        notes: List[str] = []

        if self.optimizes_schedule:
            # Joint search over (rho, n_streams) at this arm's clock targets:
            # rho*(f) genuinely depends on the clocks because the tail's decode
            # elasticity differs from the packed main batch's.
            best: Optional[Tuple[float, float, int, float, float, StreamSchedule, Dict[str, float]]] = None
            for rho in RHO_GRID:
                for n_streams in STREAM_GRID:
                    t, e, sched, phase_time = self._evaluate(requests, rho, n_streams, clocks)
                    key = (self._score(t, e), -rho, n_streams)
                    if best is None or key < (best[0], -best[1], best[2]):
                        best = (key[0], rho, n_streams, t, e, sched, phase_time)
            assert best is not None
            _, rho, n_streams, time_s, energy_j, schedule, phase_time = best
            notes.append(f"rho*({self.device_family}) = {rho:.2f} over grid {RHO_GRID} "
                         f"with {n_streams} tail stream(s)")
            rho_aware = True
        else:
            rho = NATIVE_RHO
            n_streams = 1
            time_s, energy_j, schedule, phase_time = self._evaluate(requests, rho, n_streams, clocks)
            notes.append(f"frequency-oblivious upstream threshold rho = {NATIVE_RHO:.2f}, "
                         f"single tail stream")
            rho_aware = False

        if self.optimizes_clocks:
            notes.append("per-phase SM clock locks from the frequency-aware elasticity model: "
                         + ", ".join(f"{p}={clocks[p]}MHz" for p in PLAN_PHASES))
        else:
            notes.append("no MHz locks emitted; every phase runs at default Boost")

        main, tail = self.split_at(requests, rho)
        if self.uses_closed_loop and self.controller is None:
            cfg = self._closed_loop_config or ClosedLoopConfig(device_family=self.device_family)
            self.controller = TailSlackController(cfg, initial_targets=dict(clocks))
        if self.controller is not None:
            # The live controller owns the targets once it exists.
            live = self.controller.targets()
            for phase in PLAN_PHASES:
                if phase in live:
                    clocks[phase] = int(live[phase])
            notes.append("closed-loop tail-slack controller active (warmup-isolated)")

        return ArmPlan(
            arm=self.arm, device_family=self.device_family, step=step, rho=rho,
            rho_is_frequency_aware=rho_aware,
            main_request_ids=tuple(r.rid for r in main),
            tail_request_ids=tuple(r.rid for r in tail),
            stream_schedule=schedule, clock_targets_mhz=clocks,
            predicted_time_s=time_s, predicted_energy_j=energy_j,
            total_tokens=sum(r.total_tokens for r in requests),
            predicted_phase_time_s=dict(phase_time),
            objective=self.objective, notes=notes,
        )


def synthetic_requests(n: int = 16, seed: int = 2027) -> List[RolloutRequest]:
    """Deterministic heavy-tail rollout group (no RNG, no hardware).

    Mirrors the RLVR length distribution RollPacker's tail batching targets: a
    few very long generations alongside many short ones.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    requests: List[RolloutRequest] = []
    for i in range(n):
        # Deterministic heavy tail: the last eighth generates ~6x the median.
        rank = (i * 7 + seed) % n
        if rank >= n - max(1, n // 8):
            prompt, new = 2048, 384
        elif rank >= n - max(2, n // 4):
            prompt, new = 1024, 192
        else:
            prompt, new = 512, 64
        requests.append(RolloutRequest(rid=i, prompt_tokens=prompt, new_tokens=new))
    return requests
