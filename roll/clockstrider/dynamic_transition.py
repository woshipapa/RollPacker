"""Workload- and frequency-aware dynamic strategy transition for RollPacker.

This targets RollPacker's *actual* upstream rollout->train strategy-transition
mechanism, not a stand-in. The upstream behaviour being modelled lives in:

``roll/distributed/scheduler/multi_async_generate_scheduler.py``
    * L168-176 -- ``has_scaled_down``, ``stop_second_half_servers``,
      ``infer_scaling_down_progress_ratio``, ``scaling_down_train_batch_size``.
    * L333-347 -- ``first_half_ranks`` / ``second_half_ranks`` (``reset_status``
      asserts the two halves are equal in length when ``autoscaling`` is on), and
      the early consumption of ``scaling_down_train_batch_size`` into
      ``one_shot_prefetch_completed_requests_called_times``.
    * L459-478 -- the trigger itself, carrying the upstream comment
      ``# NOTE: 目前写死的直接砍半吗？`` ("is it currently hardcoded to just cut in
      half?") directly above the commented-out ``length = len(dp_ranks) // 2``,
      followed by ``MIGRATE`` over ``second_half_ranks`` and the teardown gated at
      ``len(self.migrate_completion_ranks) == len(self.mp_rank_zero) // 2``.

``roll/distributed/scheduler/async_generate_scheduler.py``
    * L250-275 -- the same trigger in its unfactored form, where the 50:50 split
      is literal: ``dp_ranks = sorted(...); length = len(dp_ranks) // 2; for
      dp_rank in dp_ranks[length:]: self.migrate_requests(...)``.

Three properties of that mechanism are what this module improves on:

1. **The trigger is count-only.** It fires on
   ``num_finished_prompts >= int(batch_size * infer_scaling_down_progress_ratio)``.
   A finished-prompt *count* says nothing about how much KV traffic the
   *unfinished* prompts still carry. Under a heavy-tail generation-length
   distribution the unfinished set is precisely the expensive set, so the same
   count corresponds to a far larger remaining-work fraction than it does on a
   balanced batch -- see :meth:`RolloutFleet.remaining_kv_fraction_at_trigger`.
2. **The split is hardcoded to ``W // 2``.** The retained rollout width does not
   depend on how much tail work survives the trigger.
3. **Migration is count-balanced, not KV-balanced.** ``get_available_dp_rank``
   (L1360-1374) sorts candidate ranks by
   ``(self.load_balance_coordinator[rank], rank)`` -- the number of *in-flight
   requests*. A retained rank holding two 8K-context stragglers looks strictly
   less loaded than one holding six short requests, so upstream will send it the
   next migrant and deepen the imbalance it should be relieving.

The ClockStrider optimizer here jointly selects
``(rho_scale_down*, K_roll*, f_full_roll*, f_tail_roll*, f_early_train*,
f_final_train*)`` against the sparse frequency-aware cost model in
:mod:`roll.clockstrider.cost_model`, trading the low-``alpha`` bandwidth-bound
decode of the remaining KV cache against the power-wall-sensitive GEMM FLOPs of
the early train that overlaps it, and replaces naive migration with LPT
(longest-remaining-KV-first) KV-balanced migration. Migration latency/energy and
trapezoidal switch energy ``switch_s * (P(f0) + P(f1)) / 2`` are accounted
explicitly; no dead-spin penalty is charged.

.. warning::
   :func:`synthetic_fleet` and the cost model's ``synthesize_calibration`` are
   **unit-test fixtures**, not hardware measurements. Every number this module
   returns on a synthetic fleet is a cost-model prediction. Drawing a hardware
   conclusion requires a measured ``--calib-json`` and a real rollout trace.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from roll.clockstrider.async_dvfs import transition_energy_j
from roll.clockstrider.closed_loop import ClosedLoopConfig, TailObservation, TailSlackController
from roll.clockstrider.cost_model import (
    DEVICES,
    DeviceSpec,
    SparseFrequencyAwareElasticityModel,
    WorkloadPoint,
    power_w,
)

__all__ = [
    "TRANSITION_ARMS",
    "UPSTREAM_SCALE_DOWN_RATIO",
    "UPSTREAM_SCALING_DOWN_TRAIN_BATCH_SIZE",
    "TRANSITION_PHASES",
    "PromptSpec",
    "RolloutFleet",
    "FleetSnapshot",
    "MigrationPlan",
    "TransitionDecision",
    "upstream_trigger_threshold",
    "upstream_should_scale_down",
    "upstream_half_split",
    "naive_count_balanced_migration",
    "lpt_kv_balanced_migration",
    "DynamicTransitionOptimizer",
    "compare_transition_arms",
    "transition_delta_table",
    "synthetic_fleet",
]

#: Arms, in report order. Mirrors :data:`roll.clockstrider.tail_packer.ARMS`.
TRANSITION_ARMS: Tuple[str, ...] = ("Native", "L1", "L2", "L1+L2", "ClosedLoop")

#: ``infer_scaling_down_progress_ratio`` from the shipped upstream stream-trainer
#: config (``examples/stream_trainer_table3/rlvr_config_stream_trainer_7B.yaml``).
UPSTREAM_SCALE_DOWN_RATIO: float = 0.40

#: ``scaling_down_train_batch_size`` from the same upstream config. Consumed early
#: (multi_async_generate_scheduler.py L346) so the first train chunk overlaps the
#: still-decoding tail.
UPSTREAM_SCALING_DOWN_TRAIN_BATCH_SIZE: int = 64

#: The four phases whose SM clock the optimizer selects.
TRANSITION_PHASES: Tuple[str, ...] = ("full_roll", "tail_roll", "early_train", "final_train")

#: Which cost-model phase each transition phase is priced against.
_PHASE_KIND: Dict[str, str] = {
    "full_roll": "decode",
    "tail_roll": "decode",
    "early_train": "update",
    "final_train": "update",
}

#: Candidate scale-down progress ratios. Deterministic grid; includes the
#: upstream shipped value so ``Native`` is always inside the search space.
RHO_SCALE_DOWN_GRID: Tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)

#: Fraction of HBM bandwidth a cross-rank KV migration achieves. First-order.
MIGRATION_BW_EFFICIENCY: float = 0.35


# --------------------------------------------------------------------------
# Workload model
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class PromptSpec:
    """One prompt in a dynamic-sampling rollout group.

    ``dp_rank`` is the rollout rank upstream placed it on at submit time, which
    is what ``load_balance_coordinator`` later counts.
    """

    prompt_id: int
    dp_rank: int
    prompt_tokens: int
    total_new_tokens: int

    def __post_init__(self) -> None:
        if self.prompt_tokens < 0 or self.total_new_tokens < 1:
            raise ValueError("prompt_tokens must be >= 0 and total_new_tokens >= 1")
        if self.dp_rank < 0:
            raise ValueError("dp_rank must be non-negative")

    def generated_at(self, step: int) -> int:
        return max(0, min(self.total_new_tokens, int(step)))

    def remaining_at(self, step: int) -> int:
        return self.total_new_tokens - self.generated_at(step)

    def finished_at(self, step: int) -> bool:
        return self.remaining_at(step) == 0


@dataclass(frozen=True)
class FleetSnapshot:
    """The live rollout state at one global decode step."""

    step: int
    finished: Tuple[PromptSpec, ...]
    unfinished: Tuple[PromptSpec, ...]
    remaining_kv_bytes: Dict[int, float]   # prompt_id -> traffic still to stream
    remaining_tokens: Dict[int, int]       # prompt_id -> tokens still to generate
    kv_cache_bytes: Dict[int, float]       # prompt_id -> resident cache footprint

    @property
    def num_finished(self) -> int:
        return len(self.finished)

    @property
    def total_remaining_kv_bytes(self) -> float:
        return sum(self.remaining_kv_bytes.values())

    def by_rank(self, ranks: Sequence[int]) -> Dict[int, List[PromptSpec]]:
        out: Dict[int, List[PromptSpec]] = {int(r): [] for r in ranks}
        for p in self.unfinished:
            out.setdefault(p.dp_rank, []).append(p)
        return out


@dataclass(frozen=True)
class RolloutFleet:
    """A rollout group plus the model shape its KV cache is sized by."""

    world_size: int
    batch_size: int
    prompts: Tuple[PromptSpec, ...]
    profile: str = "custom"
    layers: int = 36
    hidden: int = 4096
    kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2

    def __post_init__(self) -> None:
        if self.world_size < 2:
            raise ValueError("world_size must be >= 2 for a half-split to exist")
        if self.batch_size < 1 or not self.prompts:
            raise ValueError("batch_size must be >= 1 and prompts must be non-empty")
        bad = [p.prompt_id for p in self.prompts if p.dp_rank >= self.world_size]
        if bad:
            raise ValueError(f"prompts {bad} sit on dp_ranks outside world_size {self.world_size}")
        # Memos for snapshot()/trigger_step(), which the (rho, K_roll) grid asks
        # for thousands of times at a handful of distinct steps. The fleet is
        # immutable, so these are pure caches and change no result.
        object.__setattr__(self, "_snapshot_memo", {})
        object.__setattr__(self, "_finish_steps", tuple(sorted(p.total_new_tokens
                                                               for p in self.prompts)))

    @property
    def kv_bytes_per_token(self) -> float:
        return 2.0 * self.layers * self.kv_heads * self.head_dim * self.dtype_bytes

    def remaining_kv_bytes(self, p: PromptSpec, step: int) -> float:
        """KV **streaming traffic** still to be read to finish this prompt.

        Each remaining decode step rereads the whole cache, which keeps growing,
        so the total is the sum over remaining steps of the depth at that step.
        This is the decode *work* -- the quantity LPT balances on and the one the
        bandwidth-bound decode term is priced against. It is not the footprint a
        migration copies; see :meth:`kv_cache_bytes`.
        """
        remaining = p.remaining_at(step)
        if remaining <= 0:
            return 0.0
        depth_now = p.prompt_tokens + p.generated_at(step)
        mean_depth = depth_now + (remaining - 1) / 2.0
        return self.kv_bytes_per_token * remaining * mean_depth

    def kv_cache_bytes(self, p: PromptSpec, step: int) -> float:
        """Resident KV cache **footprint** at ``step``.

        This -- not the cumulative streaming traffic -- is what a cross-rank
        ``MIGRATE_ALL`` actually copies, so it is what sizes migration latency
        and energy. One 4K-context prompt is a few hundred MB of cache but
        terabytes of traffic over a long generation; charging the traffic figure
        to the interconnect would overstate migration cost by ~1000x.
        """
        return self.kv_bytes_per_token * (p.prompt_tokens + p.generated_at(step))

    def snapshot(self, step: int) -> FleetSnapshot:
        step = int(step)
        memo: Dict[int, FleetSnapshot] = getattr(self, "_snapshot_memo")
        cached = memo.get(step)
        if cached is not None:
            return cached
        finished, unfinished = [], []
        for p in self.prompts:
            (finished if p.finished_at(step) else unfinished).append(p)
        snap = FleetSnapshot(
            step=step, finished=tuple(finished), unfinished=tuple(unfinished),
            remaining_kv_bytes={p.prompt_id: self.remaining_kv_bytes(p, step) for p in unfinished},
            remaining_tokens={p.prompt_id: p.remaining_at(step) for p in unfinished},
            kv_cache_bytes={p.prompt_id: self.kv_cache_bytes(p, step) for p in unfinished},
        )
        memo[step] = snap
        return snap

    @property
    def max_steps(self) -> int:
        return max(p.total_new_tokens for p in self.prompts)

    def trigger_step(self, ratio: float) -> Optional[int]:
        """The decode step at which upstream's count trigger fires.

        Reproduces ``num_finished_prompts >= int(batch_size * ratio)`` exactly,
        including the ``int()`` truncation and the ``ratio > 0`` guard.
        """
        if ratio <= 0:
            return None  # upstream disables scale-down for ratio <= 0
        threshold = upstream_trigger_threshold(self.batch_size, ratio)
        if threshold <= 0:
            return 0
        finish_steps = getattr(self, "_finish_steps")
        if threshold > len(finish_steps):
            return None  # the trigger can never be satisfied
        return int(finish_steps[threshold - 1])

    def remaining_kv_fraction_at_trigger(self, ratio: float) -> float:
        """Share of the group's total KV traffic still outstanding at the trigger.

        This is the quantity the upstream count-only trigger cannot see. On a
        balanced batch it tracks ``1 - ratio``; under a heavy tail it stays far
        higher, because the unfinished prompts are exactly the expensive ones.
        """
        step = self.trigger_step(ratio)
        if step is None:
            return 1.0
        total = self.snapshot(0).total_remaining_kv_bytes
        if total <= 0:
            return 0.0
        return self.snapshot(step).total_remaining_kv_bytes / total


# --------------------------------------------------------------------------
# Upstream baseline mechanics (faithful reproduction, no improvement)
# --------------------------------------------------------------------------

def upstream_trigger_threshold(batch_size: int, ratio: float) -> int:
    """``int(batch_size * infer_scaling_down_progress_ratio)``, truncation included."""
    return int(batch_size * ratio)


def upstream_should_scale_down(num_finished_prompts: int, batch_size: int, ratio: float,
                               has_scaled_down: bool = False) -> bool:
    """The upstream count-only predicate, transcribed.

    ``not has_scaled_down and ratio > 0 and
    num_finished_prompts >= int(batch_size * ratio)``.
    """
    return (not has_scaled_down and ratio > 0
            and num_finished_prompts >= upstream_trigger_threshold(batch_size, ratio))


def upstream_half_split(world_size: int) -> Tuple[List[int], List[int]]:
    """``dp_ranks[:W // 2]`` retained, ``dp_ranks[W // 2:]`` migrated away.

    Matches ``async_generate_scheduler.py`` L253-255 literally, and the factored
    ``first_half_ranks`` / ``second_half_ranks`` of the multi scheduler, whose
    ``reset_status`` asserts the halves have equal length under ``autoscaling``.
    """
    ranks = list(range(int(world_size)))
    length = len(ranks) // 2
    return ranks[:length], ranks[length:]


@dataclass(frozen=True)
class MigrationPlan:
    """Where each migrating request lands, and what the move costs."""

    policy: str
    retained_ranks: Tuple[int, ...]
    released_ranks: Tuple[int, ...]
    assignment: Dict[int, Tuple[int, ...]]        # retained rank -> prompt_ids
    rank_kv_bytes: Dict[int, float]               # retained rank -> remaining KV bytes
    rank_remaining_tokens: Dict[int, int]         # retained rank -> max remaining tokens
    migrated_prompt_ids: Tuple[int, ...]
    migrated_cache_bytes: float   # resident footprint actually copied
    latency_s: float
    energy_j: float

    @property
    def n_migrated(self) -> int:
        return len(self.migrated_prompt_ids)

    @property
    def makespan_bytes(self) -> float:
        return max(self.rank_kv_bytes.values()) if self.rank_kv_bytes else 0.0

    @property
    def mean_bytes(self) -> float:
        if not self.rank_kv_bytes:
            return 0.0
        return sum(self.rank_kv_bytes.values()) / len(self.rank_kv_bytes)

    @property
    def imbalance(self) -> float:
        """``makespan / mean`` over retained ranks. 1.0 is perfectly KV-balanced."""
        mean = self.mean_bytes
        return (self.makespan_bytes / mean) if mean > 0 else 1.0

    def as_dict(self) -> Dict[str, object]:
        return {
            "policy": self.policy,
            "retained_ranks": list(self.retained_ranks),
            "released_ranks": list(self.released_ranks),
            "assignment": {str(r): list(ids) for r, ids in sorted(self.assignment.items())},
            "rank_kv_bytes": {str(r): round(v, 1) for r, v in sorted(self.rank_kv_bytes.items())},
            "n_migrated": self.n_migrated,
            "migrated_cache_bytes": round(self.migrated_cache_bytes, 1),
            "makespan_bytes": round(self.makespan_bytes, 1),
            "imbalance": round(self.imbalance, 5),
            "latency_s": round(self.latency_s, 6),
            "energy_j": round(self.energy_j, 4),
        }


def _migration_cost(dev: DeviceSpec, cache_bytes: float, mhz: int,
                    n_ranks: int) -> Tuple[float, float]:
    """First-order (latency_s, energy_j) for copying ``cache_bytes`` of KV cache.

    Interconnect-bound, so the latency does not scale with the SM clock; the
    energy does, because the ranks involved are powered at ``mhz`` while the copy
    is in flight.
    """
    if cache_bytes <= 0:
        return 0.0, 0.0
    bw = dev.hbm_bw_gbps * 1e9 * MIGRATION_BW_EFFICIENCY
    latency = cache_bytes / bw
    energy = latency * max(1, n_ranks) * power_w(dev, mhz or dev.sm_mhz_boost, "sync")
    return latency, energy


def _finalise_plan(policy: str, dev: DeviceSpec, snapshot: FleetSnapshot,
                   retained: Sequence[int], released: Sequence[int],
                   assignment: Dict[int, List[int]], migrated_ids: Sequence[int],
                   mhz: int) -> MigrationPlan:
    by_id = {p.prompt_id: p for p in snapshot.unfinished}
    placed = [pid for ids in assignment.values() for pid in ids]
    if sorted(placed) != sorted(by_id):
        raise AssertionError("every unfinished prompt must land on exactly one retained rank")
    rank_bytes = {int(r): 0.0 for r in retained}
    rank_tokens = {int(r): 0 for r in retained}
    for rank, ids in assignment.items():
        for pid in ids:
            rank_bytes[rank] += snapshot.remaining_kv_bytes.get(pid, 0.0)
            rank_tokens[rank] = max(rank_tokens[rank], snapshot.remaining_tokens.get(pid, 0))
    # Migration moves the resident cache footprint, not the streaming traffic.
    cache_bytes = sum(snapshot.kv_cache_bytes.get(pid, 0.0) for pid in migrated_ids)
    latency, energy = _migration_cost(dev, cache_bytes, mhz, len(retained) + len(released))
    return MigrationPlan(
        policy=policy,
        retained_ranks=tuple(int(r) for r in retained),
        released_ranks=tuple(int(r) for r in released),
        assignment={int(r): tuple(ids) for r, ids in assignment.items()},
        rank_kv_bytes=rank_bytes, rank_remaining_tokens=rank_tokens,
        migrated_prompt_ids=tuple(int(p) for p in migrated_ids),
        migrated_cache_bytes=cache_bytes, latency_s=latency, energy_j=energy,
    )


def naive_count_balanced_migration(fleet: RolloutFleet, snapshot: FleetSnapshot,
                                   retained: Sequence[int], released: Sequence[int],
                                   device_family: str = "h100", mhz: int = 0) -> MigrationPlan:
    """Upstream's migration: sequential source order, count-balanced destination.

    Faithful to the two upstream pieces that decide placement:

    * the migration loop walks ``sorted(second_half_ranks)`` in order and
      ``migrate_requests(request_id=None, dp_rank=...)`` drains each source rank
      wholesale, so migrants arrive grouped by source rank;
    * ``get_available_dp_rank`` then picks
      ``min(candidates, key=lambda r: (load_balance_coordinator[r], r))`` -- the
      count of in-flight requests, with the rank index as tiebreak.

    Because the destination score is a *count*, a retained rank already holding a
    few very long stragglers reads as the least loaded and attracts more work.
    """
    dev = DEVICES[device_family]
    retained = sorted(int(r) for r in retained)
    released = sorted(int(r) for r in released)
    if not retained:
        raise ValueError("at least one rank must be retained")
    by_rank = snapshot.by_rank(list(range(fleet.world_size)))

    assignment: Dict[int, List[int]] = {r: [] for r in retained}
    # Requests already on a retained rank stay; they seed load_balance_coordinator.
    counts: Dict[int, int] = {}
    for r in retained:
        stay = sorted(p.prompt_id for p in by_rank.get(r, []))
        assignment[r].extend(stay)
        counts[r] = len(stay)

    migrated: List[int] = []
    for source in released:                       # sequential over second_half_ranks
        for p in sorted(by_rank.get(source, []), key=lambda q: q.prompt_id):
            target = min(retained, key=lambda r: (counts[r], r))   # count-only balance
            assignment[target].append(p.prompt_id)
            counts[target] += 1
            migrated.append(p.prompt_id)
    for ids in assignment.values():
        ids.sort()
    return _finalise_plan("naive_count_balanced", dev, snapshot, retained, released,
                          assignment, migrated, mhz)


def lpt_kv_balanced_migration(fleet: RolloutFleet, snapshot: FleetSnapshot,
                              retained: Sequence[int], released: Sequence[int],
                              device_family: str = "h100", mhz: int = 0) -> MigrationPlan:
    """LPT migration: longest remaining KV first, onto the lightest retained rank.

    Classic longest-processing-time scheduling with remaining KV *streaming
    bytes* as the processing time, so a rank's score reflects the traffic it must
    still stream rather than how many requests it happens to hold.

    This moves exactly the same prompt set as
    :func:`naive_count_balanced_migration` -- the ones sitting on released ranks,
    which upstream's ``MIGRATE_ALL`` has to evacuate anyway. Prompts already on a
    retained rank stay put and seed that rank's load. The two policies therefore
    pay the *same* migration latency and energy, and differ only in the
    destination choice, which is the upstream gap being closed.

    Deterministic: descending bytes with prompt id as tiebreak; destination ties
    broken by rank index.
    """
    dev = DEVICES[device_family]
    retained = sorted(int(r) for r in retained)
    released = sorted(int(r) for r in released)
    if not retained:
        raise ValueError("at least one rank must be retained")
    retained_set, released_set = set(retained), set(released)

    assignment: Dict[int, List[int]] = {r: [] for r in retained}
    loads: Dict[int, float] = {r: 0.0 for r in retained}
    # Residents of retained ranks stay where they are and seed the KV load.
    for p in snapshot.unfinished:
        if p.dp_rank in retained_set:
            assignment[p.dp_rank].append(p.prompt_id)
            loads[p.dp_rank] += snapshot.remaining_kv_bytes.get(p.prompt_id, 0.0)

    migrating = [p for p in snapshot.unfinished if p.dp_rank in released_set]
    ordered = sorted(migrating,
                     key=lambda p: (-snapshot.remaining_kv_bytes.get(p.prompt_id, 0.0),
                                    p.prompt_id))
    migrated: List[int] = []
    for p in ordered:
        target = min(retained, key=lambda r: (loads[r], r))   # KV-byte balance
        assignment[target].append(p.prompt_id)
        loads[target] += snapshot.remaining_kv_bytes.get(p.prompt_id, 0.0)
        migrated.append(p.prompt_id)
    for ids in assignment.values():
        ids.sort()
    return _finalise_plan("lpt_kv_balanced", dev, snapshot, retained, released,
                          assignment, migrated, mhz)


# --------------------------------------------------------------------------
# The decision
# --------------------------------------------------------------------------

@dataclass
class TransitionDecision:
    """One arm's committed strategy transition and its predicted cost."""

    arm: str
    device_family: str
    profile: str
    rho_scale_down: float
    k_roll: int
    world_size: int
    trigger_step: Optional[int]
    remaining_kv_fraction_at_trigger: float
    clocks_mhz: Dict[str, int]
    migration: MigrationPlan
    phase_time_s: Dict[str, float]
    phase_energy_j: Dict[str, float]
    switch_energy_j: float
    predicted_time_s: float
    predicted_energy_j: float
    trigger_is_workload_aware: bool
    objective: str = "edp"
    closed_loop: Optional[Dict[str, object]] = None
    notes: List[str] = field(default_factory=list)

    @property
    def nonzero_mhz_locks(self) -> int:
        """Phases carrying an explicit (non-zero) MHz lock. ``0`` == default Boost."""
        return sum(1 for v in self.clocks_mhz.values() if int(v) > 0)

    @property
    def predicted_edp(self) -> float:
        return self.predicted_time_s * self.predicted_energy_j

    def as_dict(self) -> Dict[str, object]:
        return {
            "arm": self.arm,
            "device_family": self.device_family,
            "profile": self.profile,
            "rho_scale_down": round(self.rho_scale_down, 4),
            "k_roll": self.k_roll,
            "world_size": self.world_size,
            "k_roll_is_upstream_half": self.k_roll == self.world_size // 2,
            "trigger_step": self.trigger_step,
            "remaining_kv_fraction_at_trigger": round(self.remaining_kv_fraction_at_trigger, 5),
            "trigger_is_workload_aware": self.trigger_is_workload_aware,
            "clocks_mhz": dict(self.clocks_mhz),
            "nonzero_mhz_locks": self.nonzero_mhz_locks,
            "migration": self.migration.as_dict(),
            "phase_time_s": {k: round(v, 6) for k, v in self.phase_time_s.items()},
            "phase_energy_j": {k: round(v, 4) for k, v in self.phase_energy_j.items()},
            "switch_energy_j": round(self.switch_energy_j, 6),
            "predicted_time_s": round(self.predicted_time_s, 6),
            "predicted_energy_j": round(self.predicted_energy_j, 4),
            "predicted_edp": round(self.predicted_edp, 6),
            "objective": self.objective,
            "closed_loop": self.closed_loop,
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------
# Optimizer
# --------------------------------------------------------------------------

class DynamicTransitionOptimizer:
    """Plans one arm's rollout->train strategy transition.

    ============  ===========================  ==================  ==============
    Arm           trigger / split / migration  per-phase clocks    closed loop
    ============  ===========================  ==================  ==============
    ``Native``    upstream count trigger,      none (0 = Boost)    no
                  ``W // 2``, naive migration
    ``L1``        ``(rho*, K_roll*)`` + LPT    none (0 = Boost)    no
    ``L2``        upstream count trigger,      cost-model locks    no
                  ``W // 2``, naive migration
    ``L1+L2``     ``(rho*, K_roll*)`` + LPT    cost-model locks    no
    ``ClosedLoop````(rho*, K_roll*)`` + LPT    cost-model locks    yes
    ============  ===========================  ==================  ==============

    ``Native`` and ``L1`` therefore emit exactly ``0`` non-zero MHz locks (both
    run every phase at default Boost; ``L1`` is the workload-aware schedule-only
    ablation), while ``L2``, ``L1+L2`` and ``ClosedLoop`` emit ``> 0``.
    """

    def __init__(self, arm: str, device_family: str,
                 model: SparseFrequencyAwareElasticityModel,
                 objective: str = "edp",
                 scaling_down_train_batch_size: int = UPSTREAM_SCALING_DOWN_TRAIN_BATCH_SIZE,
                 max_time_regression_pct: float = 0.0,
                 score_tolerance_pct: float = 2.0,
                 require_ablation_dominance: bool = False,
                 closed_loop_config: Optional[ClosedLoopConfig] = None) -> None:
        if arm not in TRANSITION_ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {TRANSITION_ARMS}")
        if device_family not in DEVICES:
            raise ValueError(f"unknown device family {device_family!r}")
        if objective not in ("edp", "energy", "time"):
            raise ValueError(f"unknown objective {objective!r}")
        if scaling_down_train_batch_size < 1:
            raise ValueError("scaling_down_train_batch_size must be >= 1")
        if not math.isfinite(max_time_regression_pct) or max_time_regression_pct < 0:
            raise ValueError("max_time_regression_pct must be finite and >= 0")
        if not math.isfinite(score_tolerance_pct) or score_tolerance_pct < 0:
            raise ValueError("score_tolerance_pct must be finite and >= 0")
        self.arm = arm
        self.device_family = device_family
        self.device: DeviceSpec = DEVICES[device_family]
        self.model = model
        self.objective = objective
        self.early_train_batch = int(scaling_down_train_batch_size)
        self.max_time_regression_pct = float(max_time_regression_pct)
        self.score_tolerance_pct = float(score_tolerance_pct)
        self.require_ablation_dominance = bool(require_ablation_dominance)
        self.optimizes_schedule = arm in ("L1", "L1+L2", "ClosedLoop")
        self.optimizes_clocks = arm in ("L2", "L1+L2", "ClosedLoop")
        self.uses_closed_loop = arm == "ClosedLoop"
        self._closed_loop_config = closed_loop_config
        self._baseline_cache: Dict[object, Optional[float]] = {}
        # The (rho, K_roll) grid and the per-phase coordinate descent re-ask for
        # the same latencies and the same whole evaluations thousands of times.
        # Both keys are exact, so memoising changes no result -- only the cost.
        # The latency memo hangs off the fitted model, which is immutable after
        # fit and shared by the nested baseline/ablation optimizers, so they all
        # get the hits instead of each rebuilding its own.
        if not hasattr(model, "_clockstrider_latency_memo"):
            setattr(model, "_clockstrider_latency_memo", {})
        self._latency_cache: Dict[WorkloadPoint, float] = getattr(
            model, "_clockstrider_latency_memo")
        self._evaluate_cache: Dict[object, Optional[Dict[str, object]]] = {}

    def _latency_s(self, point: WorkloadPoint) -> float:
        """``model.latency_s`` with an exact memo on the frozen point."""
        cached = self._latency_cache.get(point)
        if cached is None:
            cached = self.model.latency_s(point)
            self._latency_cache[point] = cached
        return cached

    # ---- the latency constraint ----------------------------------------

    def baseline_time_s(self, fleet: RolloutFleet, switch_ms: float = 2.0) -> Optional[float]:
        """Predicted step time of the unenhanced upstream arm on this fleet.

        Every arm is optimised *subject to not regressing past this*, scaled by
        ``max_time_regression_pct``. Minimising energy or EDP without such a
        constraint will happily trade rollout latency away, which no production
        RL schedule would accept -- and it would make a "dual win" claim an
        artifact of the objective rather than a property of the mechanism.
        """
        key = ("native", id(fleet))
        if key not in self._baseline_cache:
            native = DynamicTransitionOptimizer(
                "Native", self.device_family, self.model, objective=self.objective,
                scaling_down_train_batch_size=self.early_train_batch)
            outcome = native.evaluate(
                fleet, UPSTREAM_SCALE_DOWN_RATIO, fleet.world_size // 2,
                {p: 0 for p in TRANSITION_PHASES}, "naive_count_balanced", switch_ms=switch_ms)
            self._baseline_cache[key] = None if outcome is None else float(outcome["time_s"])
        return self._baseline_cache[key]

    def schedule_only_time_s(self, fleet: RolloutFleet, switch_ms: float = 2.0) -> Optional[float]:
        """Predicted step time of the ``L1`` (schedule-only) ablation.

        Used as an extra latency cap for the joint arms only when
        ``require_ablation_dominance`` is set. That option asks for the stronger
        guarantee that adding frequency control must not eat the latency the
        workload-aware ``(rho*, K_roll*)`` + LPT schedule already earned.

        It is **off by default**, because it is not free: holding the joint arm
        to ``L1``'s opportunistically fast plan can cost most of the energy win.
        On a heavy-tail fleet it buys a much wider strict time margin; on a
        balanced fleet, where ``L1`` already wins a lot of latency by shrinking
        ``K_roll``, it leaves almost no slack to harvest. The default keeps the
        upstream baseline as the only latency cap -- that is the actual SLO --
        and lets the objective place the plan inside it.
        """
        key = ("schedule_only", id(fleet))
        if key not in self._baseline_cache:
            l1 = DynamicTransitionOptimizer(
                "L1", self.device_family, self.model, objective=self.objective,
                scaling_down_train_batch_size=self.early_train_batch,
                max_time_regression_pct=self.max_time_regression_pct,
                score_tolerance_pct=self.score_tolerance_pct)
            try:
                self._baseline_cache[key] = float(l1.plan(fleet, switch_ms=switch_ms)
                                                  .predicted_time_s)
            except ValueError:
                self._baseline_cache[key] = None
        return self._baseline_cache[key]

    def _time_budget_s(self, fleet: RolloutFleet, switch_ms: float) -> Optional[float]:
        if self.arm == "Native":
            return None  # the baseline defines the budget; it cannot violate it
        caps = [self.baseline_time_s(fleet, switch_ms)]
        if self.require_ablation_dominance and self.optimizes_schedule and self.optimizes_clocks:
            caps.append(self.schedule_only_time_s(fleet, switch_ms))
        caps = [c for c in caps if c is not None]
        if not caps:
            return None
        return min(caps) * (1.0 + self.max_time_regression_pct / 100.0)

    def _within_budget(self, time_s: float, budget: Optional[float]) -> bool:
        # 1e-9 absorbs float noise on an exactly-equal comparison.
        return budget is None or time_s <= budget * (1.0 + 1e-9)

    # ---- cost terms ----------------------------------------------------

    def _decode_point(self, fleet: RolloutFleet, batch: int, context_tokens: int,
                      new_tokens: int, mhz: int) -> WorkloadPoint:
        return WorkloadPoint(family=self.device_family, phase="decode", batch=max(1, batch),
                             context_tokens=max(1, context_tokens), new_tokens=max(1, new_tokens),
                             layers=fleet.layers, hidden=fleet.hidden,
                             kv_heads=fleet.kv_heads, head_dim=fleet.head_dim, sm_mhz=mhz)

    def _update_point(self, fleet: RolloutFleet, batch: int, seq_tokens: int,
                      mhz: int) -> WorkloadPoint:
        return WorkloadPoint(family=self.device_family, phase="update", batch=max(1, batch),
                             context_tokens=max(1, seq_tokens), new_tokens=0,
                             layers=fleet.layers, hidden=fleet.hidden,
                             kv_heads=fleet.kv_heads, head_dim=fleet.head_dim, sm_mhz=mhz)

    def _decode_window_time(self, fleet: RolloutFleet, prompts: Sequence[PromptSpec],
                            start_step: int, mhz: int, n_ranks: int = 1,
                            until_step: Optional[int] = None) -> float:
        """Integrate decode cost over a shrinking active set.

        Dynamic sampling means the concurrent batch *shrinks* as prompts finish,
        so a single bulk estimate over the whole window would charge finished
        prompts for steps they never ran. This walks the finish events between
        ``start_step`` and ``until_step`` (or completion) and prices each segment
        at the batch that is actually live in it. First-order, but it is what
        makes a long thin straggler tail cost differently from a wide short one.
        """
        if not prompts:
            return 0.0
        end = max(p.total_new_tokens for p in prompts)
        if until_step is not None:
            end = min(end, int(until_step))
        if end <= start_step:
            return 0.0
        cuts = sorted({start_step, end} | {p.total_new_tokens for p in prompts
                                           if start_step < p.total_new_tokens < end})
        total = 0.0
        for lo, hi in zip(cuts, cuts[1:]):
            active = [p for p in prompts if p.total_new_tokens > lo]
            if not active:
                break
            segment = hi - lo
            per_rank = max(1, -(-len(active) // max(1, n_ranks)))
            mean_prompt = sum(p.prompt_tokens for p in active) / len(active)
            mean_depth = int(round(mean_prompt + lo + segment / 2.0))
            total += self._latency_s(
                self._decode_point(fleet, per_rank, mean_depth, segment, mhz))
        return total

    def _full_roll_time(self, fleet: RolloutFleet, trigger_step: int, mhz: int) -> float:
        """All ``W`` ranks decoding up to the trigger."""
        return self._decode_window_time(fleet, fleet.prompts, 0, mhz,
                                        n_ranks=fleet.world_size, until_step=trigger_step)

    def _tail_roll_time(self, fleet: RolloutFleet, snapshot: FleetSnapshot,
                        plan: MigrationPlan, mhz: int) -> float:
        """Makespan over the retained ranks after migration.

        Each retained rank is priced from its *own* assigned load and the maximum
        is taken, so the migration policy's KV balance shows up directly: a rank
        that inherited two long stragglers sets the makespan for everyone.
        """
        if not snapshot.unfinished:
            return 0.0
        by_id = {p.prompt_id: p for p in snapshot.unfinished}
        worst = 0.0
        for ids in plan.assignment.values():
            if not ids:
                continue
            assigned = [by_id[pid] for pid in ids]
            worst = max(worst, self._decode_window_time(fleet, assigned, snapshot.step,
                                                        mhz, n_ranks=1))
        return worst

    def _early_train_time(self, fleet: RolloutFleet, k_roll: int, mhz: int) -> float:
        """The partial train chunk the released ranks start while the tail decodes.

        Upstream kicks this off by consuming ``scaling_down_train_batch_size``
        into ``one_shot_prefetch_completed_requests_called_times``.
        """
        released = fleet.world_size - k_roll
        if released <= 0:
            return 0.0
        per_rank = max(1, -(-self.early_train_batch // released))
        mean_seq = int(round(sum(p.prompt_tokens + p.total_new_tokens
                                 for p in fleet.prompts) / len(fleet.prompts)))
        return self._latency_s(self._update_point(fleet, per_rank, mean_seq, mhz))

    def _final_train_time(self, fleet: RolloutFleet, mhz: int) -> float:
        """The remaining update over all ``W`` ranks once the tail has drained."""
        remaining_batch = max(1, len(fleet.prompts) - self.early_train_batch)
        per_rank = max(1, -(-remaining_batch // fleet.world_size))
        mean_seq = int(round(sum(p.prompt_tokens + p.total_new_tokens
                                 for p in fleet.prompts) / len(fleet.prompts)))
        return self._latency_s(self._update_point(fleet, per_rank, mean_seq, mhz))

    def _switch_energy(self, clocks: Dict[str, int], k_roll: int,
                       world_size: int, switch_ms: float) -> float:
        """Trapezoidal ``switch_s * (P(f0) + P(f1)) / 2`` over each clock boundary.

        No dead-spin penalty: the ranks keep executing while the clock ramps.
        """
        boundaries = [
            # (from, to, how many ranks cross this boundary, phase being run)
            ("full_roll", "tail_roll", k_roll, "decode"),
            ("full_roll", "early_train", world_size - k_roll, "update"),
            ("tail_roll", "final_train", k_roll, "update"),
            ("early_train", "final_train", world_size - k_roll, "update"),
        ]
        total = 0.0
        for src, dst, n_ranks, phase in boundaries:
            if n_ranks <= 0:
                continue
            f0, f1 = int(clocks.get(src, 0)), int(clocks.get(dst, 0))
            if f0 == f1:
                continue  # delta-only: an unchanged target costs no write
            total += n_ranks * transition_energy_j(self.device_family, f0, f1, switch_ms, phase)
        return total

    def evaluate(self, fleet: RolloutFleet, ratio: float, k_roll: int,
                 clocks: Dict[str, int], migration_policy: str,
                 switch_ms: float = 2.0) -> Optional[Dict[str, object]]:
        """Predicted cost of one explicit ``(ratio, K_roll, clocks, policy)``.

        Returns ``None`` when the trigger can never fire for this ratio.
        """
        dev = self.device
        if not 1 <= k_roll < fleet.world_size:
            raise ValueError(f"k_roll must be in [1, {fleet.world_size - 1}], got {k_roll}")
        memo_key = (id(fleet), float(ratio), int(k_roll), migration_policy, float(switch_ms),
                    tuple(sorted((p, int(m)) for p, m in clocks.items())))
        if memo_key in self._evaluate_cache:
            return self._evaluate_cache[memo_key]
        trigger_step = fleet.trigger_step(ratio)
        if trigger_step is None:
            self._evaluate_cache[memo_key] = None
            return None
        snapshot = fleet.snapshot(trigger_step)
        retained = list(range(k_roll))
        released = list(range(k_roll, fleet.world_size))

        migrate = (lpt_kv_balanced_migration if migration_policy == "lpt_kv_balanced"
                   else naive_count_balanced_migration)
        plan = migrate(fleet, snapshot, retained, released,
                       device_family=self.device_family, mhz=int(clocks.get("full_roll", 0)))

        t_full = self._full_roll_time(fleet, trigger_step, int(clocks.get("full_roll", 0)))
        t_tail = self._tail_roll_time(fleet, snapshot, plan, int(clocks.get("tail_roll", 0)))
        t_early = self._early_train_time(fleet, k_roll, int(clocks.get("early_train", 0)))
        t_final = self._final_train_time(fleet, int(clocks.get("final_train", 0)))

        # The tail and the early train run concurrently on disjoint rank sets.
        t_overlap = max(t_tail, t_early)
        p_tail = power_w(dev, int(clocks.get("tail_roll", 0)) or dev.sm_mhz_boost, "decode")
        p_early = power_w(dev, int(clocks.get("early_train", 0)) or dev.sm_mhz_boost, "update")
        p_full = power_w(dev, int(clocks.get("full_roll", 0)) or dev.sm_mhz_boost, "decode")
        p_final = power_w(dev, int(clocks.get("final_train", 0)) or dev.sm_mhz_boost, "update")
        p_park = power_w(dev, dev.sm_mhz_min, "park")

        n_released = fleet.world_size - k_roll
        phase_time = {
            "full_roll": t_full,
            "migration": plan.latency_s,
            "tail_roll": t_tail,
            "early_train": t_early,
            "overlap_window": t_overlap,
            "final_train": t_final,
        }
        phase_energy = {
            "full_roll": fleet.world_size * t_full * p_full,
            "migration": plan.energy_j,
            # Each rank set is charged for its own work plus the park gap it
            # waits out until the slower set finishes the overlap window.
            "tail_roll": k_roll * (t_tail * p_tail + (t_overlap - t_tail) * p_park),
            "early_train": n_released * (t_early * p_early + (t_overlap - t_early) * p_park),
            "final_train": fleet.world_size * t_final * p_final,
        }
        switch_energy = self._switch_energy(clocks, k_roll, fleet.world_size, switch_ms)

        total_time = t_full + plan.latency_s + t_overlap + t_final
        total_energy = sum(phase_energy.values()) + switch_energy
        outcome = {
            "trigger_step": trigger_step, "snapshot": snapshot, "migration": plan,
            "phase_time_s": phase_time, "phase_energy_j": phase_energy,
            "switch_energy_j": switch_energy,
            "time_s": total_time, "energy_j": total_energy,
            "score": self._score(total_time, total_energy),
        }
        self._evaluate_cache[memo_key] = outcome
        return outcome

    def _score(self, time_s: float, energy_j: float) -> float:
        if self.objective == "edp":
            return time_s * energy_j
        return energy_j if self.objective == "energy" else time_s

    # ---- clock selection -----------------------------------------------

    def _phase_clocks(self, fleet: RolloutFleet, ratio: float, k_roll: int,
                      migration_policy: str, switch_ms: float = 2.0,
                      budget: Optional[float] = None) -> Dict[str, int]:
        """Per-phase SM locks, or all-zero for the Boost-only arms.

        Seeded from each phase's own ladder optimum (the phases are sequential or
        run on disjoint rank sets, so each phase's clock is near-separable), then
        refined by one deterministic coordinate-descent pass over the joint
        objective -- which is what couples ``f_tail_roll`` to ``f_early_train``
        through the overlap window.
        """
        if not self.optimizes_clocks:
            # Native and L1: sparse Boost-only anchors, zero locks emitted.
            return {phase: 0 for phase in TRANSITION_PHASES}

        trigger_step = fleet.trigger_step(ratio) or 1
        snapshot = fleet.snapshot(trigger_step)
        per_rank = max(1, -(-len(fleet.prompts) // fleet.world_size))
        mean_ctx = int(round(sum(p.prompt_tokens for p in fleet.prompts) / len(fleet.prompts)))
        mean_seq = int(round(sum(p.prompt_tokens + p.total_new_tokens
                                 for p in fleet.prompts) / len(fleet.prompts)))
        tail_remaining = max(snapshot.remaining_tokens.values()) if snapshot.unfinished else 1
        released = max(1, fleet.world_size - k_roll)

        seeds = {
            "full_roll": self._decode_point(fleet, per_rank, mean_ctx + trigger_step // 2,
                                            trigger_step, 0),
            "tail_roll": self._decode_point(fleet, max(1, -(-len(snapshot.unfinished) // k_roll)),
                                            mean_ctx + tail_remaining // 2, tail_remaining, 0),
            "early_train": self._update_point(fleet, max(1, -(-self.early_train_batch // released)),
                                              mean_seq, 0),
            "final_train": self._update_point(fleet, per_rank, mean_seq, 0),
        }
        clocks = {phase: int(self.model.best_sm_mhz(point, objective=self.objective))
                  for phase, point in seeds.items()}

        ladder = self.device.clock_ladder()
        best = self.evaluate(fleet, ratio, k_roll, clocks, migration_policy, switch_ms=switch_ms)
        if best is None:
            return clocks
        if not self._within_budget(best["time_s"], budget):
            # The per-phase seed broke the latency budget. Fall back to Boost on
            # every phase and let coordinate descent earn each lock back.
            clocks = {phase: self.device.sm_mhz_boost for phase in TRANSITION_PHASES}
            best = self.evaluate(fleet, ratio, k_roll, clocks, migration_policy,
                                 switch_ms=switch_ms)
            if best is None:
                return clocks
        best_score = best["score"]
        for phase in TRANSITION_PHASES:          # fixed order -> deterministic
            for mhz in ladder:
                if mhz == clocks[phase]:
                    continue
                trial = dict(clocks)
                trial[phase] = int(mhz)
                outcome = self.evaluate(fleet, ratio, k_roll, trial, migration_policy,
                                        switch_ms=switch_ms)
                if outcome is None or not self._within_budget(outcome["time_s"], budget):
                    continue
                # Strict improvement only, so equal scores keep the earlier
                # (higher-clock) choice and the search cannot oscillate.
                if outcome["score"] < best_score - 1e-15:
                    best_score, clocks = outcome["score"], trial
        return clocks

    # ---- planning ------------------------------------------------------

    def plan(self, fleet: RolloutFleet, switch_ms: float = 2.0) -> TransitionDecision:
        """Produce this arm's strategy-transition decision for one fleet."""
        notes: List[str] = []
        upstream_k = fleet.world_size // 2

        budget = self._time_budget_s(fleet, switch_ms)

        if self.optimizes_schedule:
            policy = "lpt_kv_balanced"
            candidates: List[Tuple[Tuple[float, float, int], float, int, Dict[str, int], Dict]] = []
            relaxed: List[Tuple[Tuple[float, float, int], float, int, Dict[str, int], Dict]] = []
            for ratio in RHO_SCALE_DOWN_GRID:
                for k_roll in range(1, fleet.world_size):
                    clocks = self._phase_clocks(fleet, ratio, k_roll, policy,
                                                switch_ms=switch_ms, budget=budget)
                    outcome = self.evaluate(fleet, ratio, k_roll, clocks, policy,
                                            switch_ms=switch_ms)
                    if outcome is None:
                        continue
                    # Ties: prefer the lower ratio (scale down sooner), then the
                    # narrower retained width. Fully deterministic.
                    entry = ((outcome["score"], ratio, k_roll), ratio, k_roll, clocks, outcome)
                    relaxed.append(entry)
                    if self._within_budget(outcome["time_s"], budget):
                        candidates.append(entry)
            if not relaxed:
                raise ValueError("no scale-down ratio in the grid can ever trigger for this fleet")
            if candidates:
                candidates.sort(key=lambda c: c[0])
                best_score = candidates[0][0][0]
                # Lexicographic refinement: among plans whose objective is within
                # score_tolerance_pct of the best, take the fastest. Two plans
                # that are near-indistinguishable on EDP are not
                # indistinguishable to an RL job -- the faster one wins. Keeps
                # the choice deterministic (time, then ratio, then K).
                band = [c for c in candidates
                        if c[0][0] <= best_score * (1.0 + self.score_tolerance_pct / 100.0)]
                band.sort(key=lambda c: (c[4]["time_s"], c[1], c[2]))
                _, ratio, k_roll, clocks, outcome = band[0]
                if band[0][0][0] > best_score:
                    notes.append(
                        f"lexicographic refinement: took the fastest plan within "
                        f"{self.score_tolerance_pct:.1f}% of the best {self.objective}")
            else:
                # Nothing meets the latency budget: fall back to the fastest plan
                # rather than silently shipping a regression.
                relaxed.sort(key=lambda c: (c[4]["time_s"], c[1], c[2]))
                _, ratio, k_roll, clocks, outcome = relaxed[0]
                notes.append("no candidate met the latency budget; selected the fastest plan")
            notes.append(
                f"workload-aware trigger: rho* = {ratio:.2f} (upstream fixed "
                f"{UPSTREAM_SCALE_DOWN_RATIO:.2f}), K_roll* = {k_roll} of {fleet.world_size} "
                f"(upstream W // 2 = {upstream_k}); chosen against remaining KV bytes, "
                f"not finished-prompt count")
            notes.append("migration: LPT longest-remaining-KV-first onto the lightest retained "
                         "rank, replacing upstream's count-balanced get_available_dp_rank")
            workload_aware = True
        else:
            policy = "naive_count_balanced"
            ratio, k_roll = UPSTREAM_SCALE_DOWN_RATIO, upstream_k
            clocks = self._phase_clocks(fleet, ratio, k_roll, policy,
                                        switch_ms=switch_ms, budget=budget)
            outcome = self.evaluate(fleet, ratio, k_roll, clocks, policy, switch_ms=switch_ms)
            if outcome is None:
                raise ValueError(
                    f"upstream ratio {ratio} never triggers for batch_size {fleet.batch_size}")
            notes.append(
                f"upstream count-only trigger: num_finished_prompts >= "
                f"int({fleet.batch_size} * {ratio:.2f}) = "
                f"{upstream_trigger_threshold(fleet.batch_size, ratio)}; "
                f"hardcoded K_roll = W // 2 = {upstream_k}")
            notes.append("migration: upstream sequential source order, count-balanced destination")
            workload_aware = False

        if self.optimizes_clocks:
            notes.append("per-phase SM locks from the frequency-aware elasticity model: "
                         + ", ".join(f"{p}={clocks[p]}MHz" for p in TRANSITION_PHASES))
        else:
            notes.append("no MHz locks emitted; every phase runs at default Boost")
        if budget is not None:
            notes.append(f"latency budget {budget:.4f}s "
                         f"(upstream baseline + {self.max_time_regression_pct:.1f}%); "
                         f"selected plan {outcome['time_s']:.4f}s")

        decision = TransitionDecision(
            arm=self.arm, device_family=self.device_family, profile=fleet.profile,
            rho_scale_down=ratio, k_roll=k_roll, world_size=fleet.world_size,
            trigger_step=outcome["trigger_step"],
            remaining_kv_fraction_at_trigger=fleet.remaining_kv_fraction_at_trigger(ratio),
            clocks_mhz=dict(clocks), migration=outcome["migration"],
            phase_time_s=dict(outcome["phase_time_s"]),
            phase_energy_j=dict(outcome["phase_energy_j"]),
            switch_energy_j=outcome["switch_energy_j"],
            predicted_time_s=outcome["time_s"], predicted_energy_j=outcome["energy_j"],
            trigger_is_workload_aware=workload_aware, objective=self.objective, notes=notes,
        )

        if self.uses_closed_loop:
            self._run_closed_loop(fleet, decision, policy, switch_ms)
        return decision

    # ---- closed loop ---------------------------------------------------

    def _run_closed_loop(self, fleet: RolloutFleet, decision: TransitionDecision,
                         policy: str, switch_ms: float, steps: int = 20) -> None:
        """Adapt ``f_tail_roll`` / ``f_early_train`` online from tail slack.

        The controller observes the ``decode`` phase (which drives
        ``f_tail_roll``) and the ``update`` phase (which drives
        ``f_early_train``). Warmup isolation and the safety veto come from
        :class:`~roll.clockstrider.closed_loop.TailSlackController`: a veto is a
        *rollback* to default Boost plus a cooldown during which no further
        step-down is allowed.
        """
        cfg = self._closed_loop_config or ClosedLoopConfig(
            device_family=self.device_family, warmup_steps=5,
            controlled_phases=("decode", "update"))
        controller = TailSlackController(cfg, initial_targets={
            "decode": int(decision.clocks_mhz["tail_roll"]),
            "update": int(decision.clocks_mhz["early_train"]),
        })

        # Deadlines are a fixed per-run budget taken from the Native arm at
        # default Boost, so a step whose tail blows up genuinely eats into slack.
        native = DynamicTransitionOptimizer(
            "Native", self.device_family, self.model, objective=self.objective,
            scaling_down_train_batch_size=self.early_train_batch)
        reference = native.evaluate(fleet, UPSTREAM_SCALE_DOWN_RATIO,
                                    fleet.world_size // 2,
                                    {p: 0 for p in TRANSITION_PHASES},
                                    "naive_count_balanced", switch_ms=switch_ms)
        if reference is None:
            decision.closed_loop = {"status": "skipped: upstream trigger never fires"}
            return
        deadline = {
            "decode": max(1e-9, reference["phase_time_s"]["tail_roll"]) * 1.18,
            "update": max(1e-9, reference["phase_time_s"]["early_train"]) * 1.18,
        }

        budget = self._time_budget_s(fleet, switch_ms)
        clocks = dict(decision.clocks_mhz)
        vetoes = 0
        budget_rollbacks = 0
        # Deterministic tail modulation: five slack steps then two tight ones,
        # repeating. A pure function of the step index -- no RNG, no clock reads.
        for step in range(cfg.warmup_steps + steps):
            scale = (0.80, 0.84, 0.88, 0.86, 0.82, 1.26, 1.34)[step % 7]
            outcome = self.evaluate(fleet, decision.rho_scale_down, decision.k_roll,
                                    clocks, policy, switch_ms=switch_ms)
            if outcome is None:  # pragma: no cover - guarded by plan()
                break
            for phase, key in (("decode", "tail_roll"), ("update", "early_train")):
                before = controller.targets().get(phase, 0)
                result = controller.observe(TailObservation(
                    step=step, phase=phase,
                    tail_latency_s=outcome["phase_time_s"][key] * scale,
                    deadline_s=deadline[phase],
                ))
                if result.action == "veto":
                    vetoes += 1
                after = controller.targets().get(phase, 0)
                if after == before:
                    continue
                previous = clocks[key]
                clocks[key] = int(after)
                trial = self.evaluate(fleet, decision.rho_scale_down, decision.k_roll,
                                      clocks, policy, switch_ms=switch_ms)
                # Rollback: a step-down that would breach the latency budget is
                # undone immediately. The veto above handles an SLO miss the
                # controller already observed; this catches one it would cause.
                if trial is None or not self._within_budget(trial["time_s"], budget):
                    clocks[key] = previous
                    budget_rollbacks += 1

        final = self.evaluate(fleet, decision.rho_scale_down, decision.k_roll, clocks,
                              policy, switch_ms=switch_ms)
        if final is not None:
            decision.clocks_mhz = dict(clocks)
            decision.migration = final["migration"]
            decision.phase_time_s = dict(final["phase_time_s"])
            decision.phase_energy_j = dict(final["phase_energy_j"])
            decision.switch_energy_j = final["switch_energy_j"]
            decision.predicted_time_s = final["time_s"]
            decision.predicted_energy_j = final["energy_j"]
        report = dict(controller.report())
        report["safety_vetoes"] = vetoes
        report["budget_rollbacks"] = budget_rollbacks
        report["controlled"] = {"decode": "f_tail_roll", "update": "f_early_train"}
        report["steps_observed"] = cfg.warmup_steps + steps
        report["latency_budget_s"] = None if budget is None else round(budget, 6)
        decision.closed_loop = report
        decision.notes.append(
            f"closed loop: {report['applied_step_downs']} step-down(s), "
            f"{report['applied_vetoes']} safety veto(es), "
            f"{budget_rollbacks} budget rollback(s) over "
            f"{report['feedback_evals']} feedback evals, "
            f"{report['warmup_observations']} warmup observations isolated")


# --------------------------------------------------------------------------
# Arm comparison
# --------------------------------------------------------------------------

def compare_transition_arms(fleet: RolloutFleet, model: SparseFrequencyAwareElasticityModel,
                            device_family: str = "h100", arms: Sequence[str] = TRANSITION_ARMS,
                            objective: str = "edp", switch_ms: float = 2.0,
                            scaling_down_train_batch_size: int = UPSTREAM_SCALING_DOWN_TRAIN_BATCH_SIZE,
                            require_ablation_dominance: bool = False,
                            ) -> Dict[str, TransitionDecision]:
    """Plan every arm on one fleet. Deterministic, order-independent."""
    out: Dict[str, TransitionDecision] = {}
    for arm in TRANSITION_ARMS:
        if arm not in arms:
            continue
        out[arm] = DynamicTransitionOptimizer(
            arm, device_family, model, objective=objective,
            scaling_down_train_batch_size=scaling_down_train_batch_size,
            require_ablation_dominance=require_ablation_dominance,
        ).plan(fleet, switch_ms=switch_ms)
    return out


def transition_delta_table(decisions: Dict[str, TransitionDecision],
                           baseline: str = "Native") -> Dict[str, Dict[str, float]]:
    """Percentage deltas against the upstream baseline arm.

    ``delta_time_pct`` and ``delta_energy_pct`` are negative when the arm is
    faster / lower energy than ``Native``. These are cost-model predictions on
    whatever fleet was passed in; on a synthetic fleet they are fixture output,
    not measurements.
    """
    if baseline not in decisions:
        raise ValueError(f"baseline arm {baseline!r} is not among {sorted(decisions)}")
    base = decisions[baseline]
    table: Dict[str, Dict[str, float]] = {}
    for arm, decision in decisions.items():
        table[arm] = {
            "delta_time_pct": (decision.predicted_time_s / base.predicted_time_s - 1.0) * 100.0,
            "delta_energy_pct": (decision.predicted_energy_j / base.predicted_energy_j - 1.0) * 100.0,
            "edp_ratio_vs_baseline": decision.predicted_edp / base.predicted_edp,
            "migration_imbalance": decision.migration.imbalance,
            "nonzero_mhz_locks": float(decision.nonzero_mhz_locks),
        }
    return table


# --------------------------------------------------------------------------
# Synthetic fleets -- UNIT-TEST FIXTURES, NOT HARDWARE MEASUREMENTS
# --------------------------------------------------------------------------

def synthetic_fleet(profile: str = "skewed", world_size: int = 8, batch_size: int = 64,
                    seed: int = 2027) -> RolloutFleet:
    """Build a deterministic rollout fleet fixture.

    .. warning::
       This is a **unit-test fixture**, not a hardware measurement and not a
       replay of any real RLVR trace. It exists so the transition logic can be
       exercised on CPU. No RNG is used; every value is a pure function of
       ``(profile, world_size, batch_size, seed)``.

    ``skewed``
        Heavy-tail generation lengths. Prompts are placed round-robin by
        ``prompt_id % world_size``, the way upstream hands them out at submit
        time, so the stragglers land on both halves and migration genuinely
        happens. The resulting per-rank *size* imbalance at equal per-rank
        *counts* is what makes upstream's count-balanced destination choice
        anti-balancing: a retained rank already holding a long straggler reads as
        no more loaded than one holding a short request, so it attracts the next
        migrant too.
    ``balanced``
        Near-uniform generation lengths spread evenly across ranks, where
        ``W // 2`` is close to the right retained width and there is little
        imbalance for LPT to recover.
    """
    if profile not in ("skewed", "balanced"):
        raise ValueError(f"unknown profile {profile!r}; expected 'skewed' or 'balanced'")
    if batch_size < world_size:
        raise ValueError("batch_size must be at least world_size")

    prompts: List[PromptSpec] = []
    for i in range(batch_size):
        rank_cycle = (i * 5 + seed) % batch_size
        if profile == "skewed":
            # One eighth of the group generates ~12x the median; placement is
            # plain round-robin, as upstream assigns it.
            if rank_cycle < batch_size // 8:
                prompt_tokens, total_new = 4096, 1536
            elif rank_cycle < batch_size // 4:
                prompt_tokens, total_new = 2048, 512
            else:
                prompt_tokens, total_new = 512, 128
            dp_rank = i % world_size
        else:
            # Near-uniform: a single modest spread, no clustering by rank, so the
            # count trigger lands mid-rollout and W // 2 is close to right.
            prompt_tokens = 1024 + 128 * (rank_cycle % 3)
            total_new = 192 + 8 * (rank_cycle % 24)
            dp_rank = i % world_size
        prompts.append(PromptSpec(prompt_id=i, dp_rank=dp_rank,
                                  prompt_tokens=prompt_tokens, total_new_tokens=total_new))
    return RolloutFleet(world_size=world_size, batch_size=batch_size,
                        prompts=tuple(prompts), profile=profile)
