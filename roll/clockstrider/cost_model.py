"""ClockStrider cost models for frequency-aware RLVR rollout co-design.

Two predictors live here, fit on the *same* sparse workload features so that the
only structural difference between them is whether they can see the SM clock:

``SparseFrequencyObliviousLinear``
    The unenhanced baseline. A sparse linear predictor over
    ``(bias, flops, mem_bytes, batch, tokens)`` with **no frequency term**. This
    is what a frequency-oblivious scheduler (upstream RollPacker's tail batching
    included) implicitly assumes: latency is a function of shape alone.

``SparseFrequencyAwareElasticityModel``
    A KV-bandwidth vs GEMM-compute elasticity model. Latency is split into a
    clock-invariant KV/HBM streaming term and a clock-elastic GEMM term, with a
    power-wall knee that clips the useful clock for compute-heavy phases:

        t(f) = c_mem * (mem_bytes / BW) + c_cmp * (flops / (PEAK * f_eff/f_boost)) + c_0

    The two regimes this captures are the whole point of the co-design:

    * **Decode** is KV-bandwidth bound. Its latency elasticity ``alpha`` (defined
      as ``-d ln t / d ln f``) is small, while dynamic power still scales as
      ``f**gamma``. The ratio ``gamma/alpha`` is large, so down-clocking decode
      buys a large energy win for a tiny latency cost.
    * **Packed prefill / actor update** are GEMM-compute bound with high
      ``alpha``, but they run into the power cap: above the knee the effective
      clock only advances at ``knee_slope`` of nominal, so pushing the clock up
      is power-wall-sensitive and ``gamma/alpha`` collapses toward 1.

Device specifications are *nominal vendor numbers*, not measurements on this
machine. They serve as the shared physical prior for both models and for
``synthesize_calibration``; replace them with a measured ``--calib-json`` before
drawing any hardware conclusion.

``synthesize_calibration`` emits a deterministic **synthetic** ground truth from
an independent generator (including a memory-clock coupling term and structured
jitter that neither fitted model has access to). It is a fixture for CPU tests
and ``--dry-run``; it is never a hardware measurement.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

__all__ = [
    "DeviceSpec",
    "DEVICES",
    "DEVICE_FAMILIES",
    "PHASES",
    "PHASE_POWER_INTENSITY",
    "WorkloadPoint",
    "SparseFrequencyObliviousLinear",
    "SparseFrequencyAwareElasticityModel",
    "effective_sm_mhz",
    "power_w",
    "work_terms",
    "mape",
    "synthesize_calibration",
    "holdout_split",
]

#: RLVR pipeline phases the models are calibrated per.
PHASES: Tuple[str, ...] = ("prefill", "decode", "update", "sync", "park")

#: Fraction of the dynamic power envelope a phase draws at a given clock.
#: Decode is memory bound and leaves headroom; packed prefill saturates the cap.
PHASE_POWER_INTENSITY: Dict[str, float] = {
    "prefill": 1.00,
    "decode": 0.55,
    "update": 0.95,
    "sync": 0.30,
    "park": 0.05,
}


@dataclass(frozen=True)
class DeviceSpec:
    """Nominal vendor specification for one device family.

    ``power_knee_mhz`` / ``knee_slope`` encode the power wall: for a phase that
    saturates the power envelope, raising the requested SM clock above the knee
    only yields ``knee_slope`` of the nominal effective-clock gain.
    """

    family: str
    sm_mhz_boost: int
    sm_mhz_min: int
    sm_mhz_step: int
    tdp_w: float
    idle_w: float
    hbm_bw_gbps: float
    peak_bf16_tflops: float
    power_knee_mhz: int
    knee_slope: float
    power_gamma: float

    def clamp_mhz(self, mhz: int) -> int:
        return int(min(self.sm_mhz_boost, max(self.sm_mhz_min, int(mhz))))

    def clock_ladder(self) -> List[int]:
        """Descending ladder of lockable clocks, boost first."""
        lo, hi, step = self.sm_mhz_min, self.sm_mhz_boost, self.sm_mhz_step
        rungs = list(range(hi, lo - 1, -step))
        if rungs[-1] != lo:
            rungs.append(lo)
        return rungs


# Nominal public specifications. BF16 dense tensor-core peak, no sparsity.
DEVICES: Dict[str, DeviceSpec] = {
    "h100": DeviceSpec(
        family="h100", sm_mhz_boost=1980, sm_mhz_min=345, sm_mhz_step=135,
        tdp_w=700.0, idle_w=75.0, hbm_bw_gbps=3350.0, peak_bf16_tflops=989.0,
        power_knee_mhz=1600, knee_slope=0.45, power_gamma=2.40,
    ),
    "5090": DeviceSpec(
        family="5090", sm_mhz_boost=2910, sm_mhz_min=510, sm_mhz_step=150,
        tdp_w=575.0, idle_w=30.0, hbm_bw_gbps=1792.0, peak_bf16_tflops=209.5,
        power_knee_mhz=2250, knee_slope=0.32, power_gamma=2.65,
    ),
    "h200": DeviceSpec(
        family="h200", sm_mhz_boost=1980, sm_mhz_min=345, sm_mhz_step=135,
        tdp_w=700.0, idle_w=80.0, hbm_bw_gbps=4800.0, peak_bf16_tflops=989.0,
        power_knee_mhz=1500, knee_slope=0.40, power_gamma=2.40,
    ),
    "b300": DeviceSpec(
        family="b300", sm_mhz_boost=1965, sm_mhz_min=420, sm_mhz_step=135,
        tdp_w=1400.0, idle_w=150.0, hbm_bw_gbps=8000.0, peak_bf16_tflops=2250.0,
        power_knee_mhz=1485, knee_slope=0.30, power_gamma=2.20,
    ),
}

DEVICE_FAMILIES: Tuple[str, ...] = tuple(DEVICES)


@dataclass(frozen=True)
class WorkloadPoint:
    """One (shape, phase, device, clock) evaluation point."""

    family: str
    phase: str
    batch: int
    context_tokens: int
    new_tokens: int
    layers: int = 36
    hidden: int = 4096
    kv_heads: int = 8
    head_dim: int = 128
    dtype_bytes: int = 2
    sm_mhz: int = 0  # 0 == unlocked / default Boost

    def __post_init__(self) -> None:
        if self.family not in DEVICES:
            raise ValueError(f"unknown device family {self.family!r}; expected one of {DEVICE_FAMILIES}")
        if self.phase not in PHASES:
            raise ValueError(f"unknown phase {self.phase!r}; expected one of {PHASES}")
        if min(self.batch, self.layers, self.hidden) < 0:
            raise ValueError("batch/layers/hidden must be non-negative")

    @property
    def device(self) -> DeviceSpec:
        return DEVICES[self.family]

    @property
    def resolved_mhz(self) -> int:
        """Requested clock, resolving the ``0`` sentinel to default Boost."""
        dev = self.device
        return dev.sm_mhz_boost if not self.sm_mhz else dev.clamp_mhz(self.sm_mhz)

    def at(self, **kw) -> "WorkloadPoint":
        return replace(self, **kw)

    @property
    def group(self) -> Tuple[str, str]:
        return (self.family, self.phase)


def _param_count(p: WorkloadPoint) -> float:
    # Dense transformer block: 4h^2 attention projections + 8h^2 MLP.
    return 12.0 * p.layers * float(p.hidden) ** 2


def work_terms(p: WorkloadPoint) -> Tuple[float, float, int]:
    """Return ``(flops, mem_bytes, tokens)`` for a workload point.

    ``mem_bytes`` is the clock-invariant HBM traffic: streamed KV for decode,
    parameter/optimizer traffic for update and weight sync.
    """
    params = _param_count(p)
    kv_per_token = 2.0 * p.layers * p.kv_heads * p.head_dim * p.dtype_bytes
    if p.phase == "prefill":
        tokens = p.batch * p.context_tokens
        attn = 2.0 * p.layers * p.batch * float(p.context_tokens) ** 2 * p.hidden / max(1, p.layers)
        flops = 2.0 * params * tokens + 4.0 * attn
        mem = kv_per_token * tokens + params * p.dtype_bytes
    elif p.phase == "decode":
        tokens = p.batch * p.new_tokens
        flops = 2.0 * params * tokens
        # Every decode step rereads the whole KV cache of its request.
        mem = kv_per_token * p.context_tokens * tokens + params * p.dtype_bytes * p.new_tokens
    elif p.phase == "update":
        tokens = p.batch * p.context_tokens
        flops = 6.0 * params * tokens  # fwd + bwd
        mem = params * p.dtype_bytes * 6.0  # params + grads + BF16 AdamW moments
    elif p.phase == "sync":
        tokens = 0
        flops = 0.0
        mem = params * p.dtype_bytes * 2.0
    else:  # park
        tokens = 0
        flops = 0.0
        mem = 0.0
    return flops, mem, tokens


def effective_sm_mhz(dev: DeviceSpec, mhz: int, phase: str) -> float:
    """Effective SM clock after power-wall clipping for this phase.

    Below the knee the requested clock is delivered. Above it, a phase that
    saturates the power envelope only keeps ``knee_slope`` of each extra MHz;
    a memory-bound phase with headroom keeps all of it.
    """
    mhz = dev.clamp_mhz(mhz or dev.sm_mhz_boost)
    if mhz <= dev.power_knee_mhz:
        return float(mhz)
    intensity = PHASE_POWER_INTENSITY[phase]
    # Phases drawing <=0.6 of the envelope never hit the cap.
    clip = max(0.0, min(1.0, (intensity - 0.6) / 0.4))
    slope = 1.0 - (1.0 - dev.knee_slope) * clip
    return dev.power_knee_mhz + slope * (mhz - dev.power_knee_mhz)


def power_w(dev: DeviceSpec, mhz: int, phase: str) -> float:
    """Board power at a locked clock for a phase, capped at TDP."""
    f_eff = effective_sm_mhz(dev, mhz, phase)
    ratio = f_eff / dev.sm_mhz_boost
    dynamic = (dev.tdp_w - dev.idle_w) * PHASE_POWER_INTENSITY[phase] * ratio ** dev.power_gamma
    return float(min(dev.tdp_w, dev.idle_w + dynamic))


def mape(y_true: Sequence[float], y_pred: Sequence[float]) -> float:
    """Mean absolute percentage error in percent. Zero targets are excluded."""
    yt = np.asarray(list(y_true), dtype=float)
    yp = np.asarray(list(y_pred), dtype=float)
    if yt.shape != yp.shape:
        raise ValueError("y_true/y_pred shape mismatch")
    keep = np.abs(yt) > 0
    if not keep.any():
        raise ValueError("no non-zero targets to score")
    return float(np.mean(np.abs(yp[keep] - yt[keep]) / np.abs(yt[keep])) * 100.0)


class _GroupedLeastSquares:
    """Shared plumbing: one least-squares fit per ``(family, phase)`` group."""

    n_features: int = 0

    def __init__(self) -> None:
        self.coef_: Dict[Tuple[str, str], np.ndarray] = {}
        self.fallback_: np.ndarray | None = None
        self.n_train_: int = 0

    def _design(self, p: WorkloadPoint) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, points: Sequence[WorkloadPoint], y: Sequence[float]) -> "_GroupedLeastSquares":
        if len(points) != len(y):
            raise ValueError("points/y length mismatch")
        if not points:
            raise ValueError("cannot fit on an empty training set")
        buckets: Dict[Tuple[str, str], List[int]] = {}
        for i, p in enumerate(points):
            buckets.setdefault(p.group, []).append(i)
        self.coef_ = {}
        for group, idx in buckets.items():
            A = np.stack([self._design(points[i]) for i in idx])
            b = np.asarray([y[i] for i in idx], dtype=float)
            if A.shape[0] < A.shape[1]:
                # Under-determined group: ridge-stabilise instead of guessing.
                reg = 1e-9 * np.eye(A.shape[1])
                coef = np.linalg.solve(A.T @ A + reg, A.T @ b)
            else:
                coef, *_ = np.linalg.lstsq(A, b, rcond=None)
            self.coef_[group] = np.asarray(coef, dtype=float)
        all_A = np.stack([self._design(p) for p in points])
        all_b = np.asarray(list(y), dtype=float)
        self.fallback_, *_ = np.linalg.lstsq(all_A, all_b, rcond=None)
        self.n_train_ = len(points)
        return self

    def predict(self, p: WorkloadPoint) -> float:
        if not self.coef_:
            raise RuntimeError("model is not fit yet")
        coef = self.coef_.get(p.group)
        if coef is None:
            coef = self.fallback_
        return float(max(0.0, float(np.dot(coef, self._design(p)))))

    def predict_many(self, points: Iterable[WorkloadPoint]) -> List[float]:
        return [self.predict(p) for p in points]

    def holdout_mape(self, points: Sequence[WorkloadPoint], y: Sequence[float]) -> float:
        return mape(y, self.predict_many(points))


class SparseFrequencyObliviousLinear(_GroupedLeastSquares):
    """Unenhanced baseline: sparse linear in shape features, blind to the clock.

    This is the predictor an unenhanced RollPacker tail-batching heuristic is
    equivalent to. It can fit shape dependence exactly and still cannot express
    any frequency dependence, so all clock-induced variation lands in its
    residual.
    """

    FEATURES = ("bias", "flops", "mem_bytes", "batch", "tokens")
    n_features = 5

    def _design(self, p: WorkloadPoint) -> np.ndarray:
        flops, mem, tokens = work_terms(p)
        return np.array([1.0, flops / 1e12, mem / 1e9, float(p.batch), float(tokens) / 1e3])


class SparseFrequencyAwareElasticityModel(_GroupedLeastSquares):
    """KV-bandwidth vs GEMM-compute elasticity model with a power-wall knee.

    Same sparse shape information as the baseline, plus the clock: the GEMM term
    is divided by the *effective* (power-clipped) clock ratio while the KV
    streaming term is left clock-invariant.
    """

    FEATURES = ("t_mem_kv", "t_gemm", "bias")
    n_features = 3

    def _design(self, p: WorkloadPoint) -> np.ndarray:
        dev = p.device
        flops, mem, _ = work_terms(p)
        t_mem = mem / (dev.hbm_bw_gbps * 1e9)
        f_ratio = effective_sm_mhz(dev, p.resolved_mhz, p.phase) / dev.sm_mhz_boost
        t_cmp = flops / (dev.peak_bf16_tflops * 1e12 * max(f_ratio, 1e-6))
        return np.array([t_mem, t_cmp, 1.0])

    # ---- physical read-outs the schedulers use -------------------------

    def latency_s(self, p: WorkloadPoint) -> float:
        return self.predict(p)

    def power_w(self, p: WorkloadPoint) -> float:
        return power_w(p.device, p.resolved_mhz, p.phase)

    def energy_j(self, p: WorkloadPoint) -> float:
        return self.latency_s(p) * self.power_w(p)

    def _log_slope(self, p: WorkloadPoint, fn, rel: float = 0.02) -> float:
        """Central-difference ``d ln fn / d ln f`` at the point's clock."""
        dev = p.device
        f = float(p.resolved_mhz)
        lo = dev.clamp_mhz(int(round(f * (1.0 - rel))))
        hi = dev.clamp_mhz(int(round(f * (1.0 + rel))))
        if hi == lo:
            lo = dev.clamp_mhz(lo - dev.sm_mhz_step)
            hi = dev.clamp_mhz(hi)
        v_lo, v_hi = fn(p.at(sm_mhz=lo)), fn(p.at(sm_mhz=hi))
        if min(v_lo, v_hi) <= 0 or hi == lo:
            return 0.0
        return (math.log(v_hi) - math.log(v_lo)) / (math.log(hi) - math.log(lo))

    def latency_elasticity(self, p: WorkloadPoint) -> float:
        """``alpha = -d ln t / d ln f`` >= 0. Low for KV-bound decode."""
        return max(0.0, -self._log_slope(p, self.latency_s))

    def power_elasticity(self, p: WorkloadPoint) -> float:
        """``gamma = d ln P / d ln f`` >= 0, after power-cap clipping."""
        return max(0.0, self._log_slope(p, self.power_w))

    def energy_win_ratio(self, p: WorkloadPoint) -> float:
        """``gamma / alpha``: how much energy a unit of slowdown buys.

        ``>1`` means down-clocking reduces energy. Large for decode (low alpha,
        full gamma), near 1 for power-wall-bound packed prefill/update.
        """
        alpha = self.latency_elasticity(p)
        gamma = self.power_elasticity(p)
        if alpha <= 1e-9:
            return float("inf") if gamma > 1e-9 else 1.0
        return gamma / alpha

    def best_sm_mhz(self, p: WorkloadPoint, objective: str = "edp",
                    ladder: Sequence[int] | None = None) -> int:
        """Pick the ladder rung minimising ``objective`` for this point.

        ``edp`` minimises energy-delay product, ``energy`` minimises joules and
        ``time`` minimises latency. Deterministic: ties go to the higher clock.
        """
        dev = p.device
        rungs = list(ladder) if ladder is not None else dev.clock_ladder()
        scored: List[Tuple[float, int]] = []
        for mhz in rungs:
            q = p.at(sm_mhz=dev.clamp_mhz(mhz))
            t, e = self.latency_s(q), self.energy_j(q)
            if objective == "edp":
                score = t * e
            elif objective == "energy":
                score = e
            elif objective == "time":
                score = t
            else:
                raise ValueError(f"unknown objective {objective!r}")
            scored.append((score, -dev.clamp_mhz(mhz)))
        scored.sort()
        return -scored[0][1]


# --------------------------------------------------------------------------
# Synthetic ground truth (fixture only -- never a hardware measurement)
# --------------------------------------------------------------------------

_SHAPES: Dict[str, Tuple[Tuple[int, int, int], ...]] = {
    # (batch, context_tokens, new_tokens)
    "prefill": ((4, 128, 0), (4, 512, 0), (2, 1024, 0), (8, 2048, 0)),
    "decode": ((4, 512, 64), (8, 1024, 64), (2, 4096, 96), (16, 256, 32)),
    "update": ((2, 512, 0), (1, 2048, 0), (4, 1024, 0)),
    "sync": ((1, 0, 0),),
    "park": ((0, 0, 0),),
}


def _jitter(p: WorkloadPoint, seed: int) -> float:
    """Deterministic structured perturbation, reproducible across runs."""
    key = (p.family, p.phase, p.batch, p.context_tokens, p.new_tokens, p.resolved_mhz, seed)
    # PYTHONHASHSEED-independent: derive from the repr bytes, not builtin hash().
    digest = int.from_bytes(hashlib.blake2b(repr(key).encode(), digest_size=8).digest(), "little")
    return 1.0 + 0.025 * math.sin(float(digest % 1_000_003))


def _truth_latency(p: WorkloadPoint, seed: int) -> float:
    """Independent physical generator for the synthetic fixture.

    Deliberately misspecified relative to the fitted elasticity model: the KV
    term gains a few percent from a higher SM clock (L2 / queueing coupling)
    that the fitted model has no feature for, and structured jitter is applied
    on top.
    """
    dev = p.device
    flops, mem, _ = work_terms(p)
    f_eff = effective_sm_mhz(dev, p.resolved_mhz, p.phase)
    ratio = f_eff / dev.sm_mhz_boost
    t_mem = mem / (dev.hbm_bw_gbps * 1e9 * 0.82)
    t_mem *= 1.0 - 0.04 * (ratio - 1.0)  # mild clock coupling on the memory path
    t_cmp = flops / (dev.peak_bf16_tflops * 1e12 * 0.55 * max(ratio, 1e-6))
    t_fixed = 1.5e-4 * p.layers / 36.0
    if p.phase == "park":
        t_fixed = 2.0
    return max(1e-9, (t_mem + t_cmp + t_fixed) * _jitter(p, seed))


def synthesize_calibration(families: Sequence[str] = DEVICE_FAMILIES,
                           phases: Sequence[str] = PHASES,
                           seed: int = 2027) -> Tuple[List[WorkloadPoint], List[float]]:
    """Build a deterministic synthetic (points, latency_s) calibration set.

    Covers the full clock ladder of each family so that power-cap and
    bandwidth-bound regimes are both represented.
    """
    points: List[WorkloadPoint] = []
    for family in families:
        dev = DEVICES[family]
        for phase in phases:
            for batch, ctx, new in _SHAPES[phase]:
                for mhz in dev.clock_ladder():
                    points.append(WorkloadPoint(family=family, phase=phase, batch=batch,
                                                context_tokens=ctx, new_tokens=new, sm_mhz=mhz))
    latencies = [_truth_latency(p, seed) for p in points]
    return points, latencies


def holdout_split(points: Sequence[WorkloadPoint], y: Sequence[float], every: int = 3
                  ) -> Tuple[List[WorkloadPoint], List[float], List[WorkloadPoint], List[float]]:
    """Deterministic interleaved split: every ``every``-th point is held out."""
    if every < 2:
        raise ValueError("every must be >= 2")
    tr_p, tr_y, ho_p, ho_y = [], [], [], []
    for i, (p, v) in enumerate(zip(points, y)):
        if i % every == every - 1:
            ho_p.append(p)
            ho_y.append(v)
        else:
            tr_p.append(p)
            tr_y.append(v)
    return tr_p, tr_y, ho_p, ho_y
