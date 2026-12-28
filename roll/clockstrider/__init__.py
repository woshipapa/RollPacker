"""ClockStrider: frequency-aware co-design for RollPacker RLVR rollouts.

Upstream RollPacker schedules dynamic-sampling rollouts with a frequency-oblivious
tail-batching threshold and leaves every GPU at default Boost. This package adds
the frequency axis without changing what the pipeline computes:

* :mod:`~roll.clockstrider.cost_model` -- the unenhanced sparse frequency-oblivious
  linear predictor and the sparse frequency-aware KV-bandwidth vs GEMM-compute
  elasticity model, across the ``h100`` / ``5090`` / ``h200`` / ``b300`` families.
* :mod:`~roll.clockstrider.async_dvfs` -- ``DeltaLatestAsyncClock``, a per-rank
  background clock writer with delta-only dedup and Latest-Wins single-slot
  overwrite, costing ``0.0 ms`` of blocking wait on the critical path.
* :mod:`~roll.clockstrider.closed_loop` -- a deterministic, warmup-isolated
  tail-slack controller with step-down and safety-veto transitions.
* :mod:`~roll.clockstrider.tail_packer` -- the ``Native`` / ``L1`` / ``L2`` /
  ``L1+L2`` / ``ClosedLoop`` arms over ``rho*(f)``, stream packing and per-phase
  SM clock targets.
* :mod:`~roll.clockstrider.bench_e2e` -- the turnkey CLI runner.

Nothing here imports torch, CUDA or NVML at module scope, so the whole package
is importable on a CPU-only host.
"""

from roll.clockstrider.async_dvfs import (
    ClockBackend,
    DeltaLatestAsyncClock,
    DryRunBackend,
    NvmlBackend,
    UnixSocketDaemonBackend,
    transition_energy_j,
)
from roll.clockstrider.closed_loop import (
    ClosedLoopConfig,
    ControlDecision,
    TailObservation,
    TailSlackController,
)
from roll.clockstrider.cost_model import (
    DEVICE_FAMILIES,
    DEVICES,
    PHASES,
    DeviceSpec,
    SparseFrequencyAwareElasticityModel,
    SparseFrequencyObliviousLinear,
    WorkloadPoint,
    mape,
    synthesize_calibration,
)
from roll.clockstrider.tail_packer import (
    ARMS,
    NATIVE_RHO,
    ArmPlan,
    RolloutRequest,
    StreamSchedule,
    TailPacker,
    synthetic_requests,
)

__all__ = [
    "ARMS",
    "ArmPlan",
    "ClockBackend",
    "ClosedLoopConfig",
    "ControlDecision",
    "DEVICES",
    "DEVICE_FAMILIES",
    "DeltaLatestAsyncClock",
    "DeviceSpec",
    "DryRunBackend",
    "NATIVE_RHO",
    "NvmlBackend",
    "PHASES",
    "RolloutRequest",
    "SparseFrequencyAwareElasticityModel",
    "SparseFrequencyObliviousLinear",
    "StreamSchedule",
    "TailObservation",
    "TailPacker",
    "TailSlackController",
    "UnixSocketDaemonBackend",
    "WorkloadPoint",
    "mape",
    "synthesize_calibration",
    "synthetic_requests",
    "transition_energy_j",
]
