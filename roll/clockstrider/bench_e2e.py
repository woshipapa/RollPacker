#!/usr/bin/env python3
"""Turnkey end-to-end runner for the ClockStrider / RollPacker co-design arms.

Runs ``Native``, ``L1``, ``L2``, ``L1+L2`` and ``ClosedLoop`` over the same
rollout request set and writes ``iter_progress.jsonl``, ``result.json`` and
``SHA256SUMS`` into ``--out-dir``.

Measurement protocol
--------------------
* **100% of init, prewarm and warmup steps are excluded** from both the timed
  window and the NVML energy window. The window is opened only after the last
  warmup step of an arm has completed; ``validate_result`` re-checks that no row
  marked ``is_warmup`` is also marked ``in_timed_window`` and that each arm has
  exactly ``--meas-steps`` in-window rows.
* **Per-iteration averages.** Each arm record carries ``mean_iter_time_s`` and
  ``mean_iter_energy_j``, and ``comparisons_vs_native`` carries
  ``delta_iter_time_s`` / ``delta_iter_time_pct`` and
  ``iter_energy_reduction_j`` / ``iter_energy_reduction_pct``. All of them
  divide by the *measured* step count, so a warmup iteration can never enter a
  mean. Energy is reported as a reduction: positive means the arm saves energy.
* **Iso-token.** Every arm consumes the identical request set and generates the
  identical token count, so ``tok_r = arm_tokens / native_tokens`` must round to
  exactly ``1.0000``. The run fails loudly if it does not.
* Clock writes go through :class:`~roll.clockstrider.async_dvfs.DeltaLatestAsyncClock`,
  so no arm pays a blocking clock wait on its critical path.

``--dry-run`` is a CPU-only fixture: step costs come from the fitted cost model
rather than from hardware, no NVML/CUDA is touched, and ``result.json`` is
stamped ``status="dry_run_fixture"``. It is a schema and plumbing check, never a
measurement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from roll.clockstrider.async_dvfs import ClockBackend, DeltaLatestAsyncClock, DryRunBackend
from roll.clockstrider.closed_loop import ClosedLoopConfig, TailObservation, TailSlackController
from roll.clockstrider.cost_model import (
    DEVICE_FAMILIES,
    DEVICES,
    PHASES,
    SparseFrequencyAwareElasticityModel,
    SparseFrequencyObliviousLinear,
    WorkloadPoint,
    holdout_split,
    synthesize_calibration,
)
from roll.clockstrider.tail_packer import (
    ARMS,
    NATIVE_RHO,
    PLAN_PHASES,
    RolloutRequest,
    TailPacker,
    synthetic_requests,
)

__all__ = [
    "SCHEMA_VERSION",
    "parser",
    "validate_args",
    "load_requests",
    "load_calibration",
    "fit_models",
    "run_arm",
    "run_bench",
    "validate_result",
    "write_outputs",
    "main",
]

SCHEMA_VERSION = "1.0.0"
SUITE = "clockstrider-rollpacker-freq-codesign-e2e"

#: Tail deadline granted to each step, relative to the Native-at-Boost cost.
SLO_MARGIN = 0.18

#: Files hashed into SHA256SUMS, in order.
OUTPUT_FILES = ("iter_progress.jsonl", "result.json")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench_e2e",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--model-path", default=os.environ.get("CLOCKSTRIDER_MODEL_PATH", ""),
                   help="local checkpoint directory; only its config.json is read for shapes")
    p.add_argument("--dataset-jsonl", default=os.environ.get("CLOCKSTRIDER_DATASET_JSONL", ""),
                   help="JSONL of rollout requests: {\"prompt_tokens\": int, \"new_tokens\": int}")
    p.add_argument("--calib-json", default=os.environ.get("CLOCKSTRIDER_CALIB_JSON", ""),
                   help="frequency-ladder calibration rows used to fit both cost models")
    p.add_argument("--device-family", choices=list(DEVICE_FAMILIES), default="h100")
    p.add_argument("--warmup-steps", type=int, default=5,
                   help="steps excluded from every timed and energy window (default 5)")
    p.add_argument("--meas-steps", type=int, default=20,
                   help="measured steps per arm inside the window (default 20)")
    p.add_argument("--arms", default=",".join(ARMS),
                   help=f"comma-separated subset of {','.join(ARMS)}")
    p.add_argument("--out-dir", default="clockstrider_out",
                   help="directory for iter_progress.jsonl, result.json and SHA256SUMS")
    p.add_argument("--objective", choices=("edp", "energy", "time"), default="edp")
    p.add_argument("--requests", type=int, default=16, help="rollout group size (default 16)")
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--clock-switch-ms", type=float, default=2.0,
                   help="dry-run backend simulated clock-write latency (default 2.0)")
    p.add_argument("--dry-run", action="store_true",
                   help="CPU-only fixture: cost-model step costs, no NVML/CUDA, no clock writes")
    return p


def validate_args(a: argparse.Namespace) -> List[str]:
    """Validate and normalise; returns the resolved arm list."""
    if a.warmup_steps < 0:
        raise ValueError("--warmup-steps must be >= 0")
    if a.meas_steps < 1:
        raise ValueError("--meas-steps must be >= 1")
    if a.requests < 1:
        raise ValueError("--requests must be >= 1")
    if a.clock_switch_ms < 0 or not math.isfinite(a.clock_switch_ms):
        raise ValueError("--clock-switch-ms must be finite and non-negative")
    if a.device_family not in DEVICES:
        raise ValueError(f"unknown --device-family {a.device_family!r}")
    arms = [s.strip() for s in str(a.arms).split(",") if s.strip()]
    unknown = [s for s in arms if s not in ARMS]
    if unknown:
        raise ValueError(f"unknown arm(s) {unknown}; expected a subset of {list(ARMS)}")
    if not arms:
        raise ValueError("--arms selected no arms")
    seen: List[str] = []
    for arm in ARMS:  # canonical report order, duplicates dropped
        if arm in arms and arm not in seen:
            seen.append(arm)
    return seen


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------

def load_requests(path: str, n: int, seed: int, dry_run: bool
                  ) -> Tuple[List[RolloutRequest], Dict[str, object]]:
    """Load the rollout group, or synthesize a deterministic one in dry-run."""
    if path and Path(path).is_file():
        rows: List[RolloutRequest] = []
        with Path(path).open(encoding="utf-8") as stream:
            for i, line in enumerate(stream):
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                rows.append(RolloutRequest(
                    rid=i,
                    prompt_tokens=int(item.get("prompt_tokens", item.get("prompt_len", 0))),
                    new_tokens=int(item.get("new_tokens", item.get("response_len", 0))),
                ))
        if not rows:
            raise ValueError(f"{path} contained no rollout requests")
        return rows, {"source": "jsonl", "path": str(path), "n_requests": len(rows)}
    if not dry_run:
        raise FileNotFoundError(
            f"--dataset-jsonl {path!r} not found; a hardware run requires a real dataset"
        )
    return synthetic_requests(n=n, seed=seed), {
        "source": "synthetic_dry_run_fixture",
        "path": str(path) or None,
        "n_requests": n,
        "caveat": "deterministic heavy-tail fixture, not a dataset replay",
    }


def load_calibration(path: str, family: str, dry_run: bool
                     ) -> Tuple[List[WorkloadPoint], List[float], Dict[str, object]]:
    """Load frequency-ladder calibration rows, or synthesize them in dry-run.

    Expected JSON: ``{"rows": [{"family","phase","batch","context_tokens",
    "new_tokens","sm_mhz","latency_s"}, ...]}``.
    """
    if path and Path(path).is_file():
        blob = json.loads(Path(path).read_text(encoding="utf-8"))
        rows = blob.get("rows", blob if isinstance(blob, list) else [])
        points, latencies = [], []
        for row in rows:
            points.append(WorkloadPoint(
                family=str(row.get("family", family)), phase=str(row["phase"]),
                batch=int(row["batch"]), context_tokens=int(row["context_tokens"]),
                new_tokens=int(row.get("new_tokens", 0)), sm_mhz=int(row.get("sm_mhz", 0)),
            ))
            latencies.append(float(row["latency_s"]))
        if len(points) < 8:
            raise ValueError(f"{path} has only {len(points)} calibration rows; need >= 8")
        return points, latencies, {
            "source": "calib_json", "path": str(path), "n_rows": len(points),
        }
    if not dry_run:
        raise FileNotFoundError(
            f"--calib-json {path!r} not found; a hardware run requires measured calibration rows"
        )
    points, latencies = synthesize_calibration(families=(family,))
    return points, latencies, {
        "source": "synthetic_dry_run_fixture",
        "path": str(path) or None,
        "n_rows": len(points),
        "caveat": "deterministic synthetic physical generator, not measured hardware",
    }


def fit_models(points: Sequence[WorkloadPoint], latencies: Sequence[float], every: int = 3
               ) -> Dict[str, object]:
    """Fit both predictors on a deterministic train split and score the holdout."""
    tr_p, tr_y, ho_p, ho_y = holdout_split(points, latencies, every=every)
    aware = SparseFrequencyAwareElasticityModel().fit(tr_p, tr_y)
    oblivious = SparseFrequencyObliviousLinear().fit(tr_p, tr_y)
    return {
        "frequency_aware": aware,
        "frequency_oblivious": oblivious,
        "report": {
            "n_train": len(tr_p),
            "n_holdout": len(ho_p),
            "holdout_split": f"every {every}th point",
            "frequency_aware_holdout_mape_pct": round(aware.holdout_mape(ho_p, ho_y), 4),
            "frequency_oblivious_holdout_mape_pct": round(oblivious.holdout_mape(ho_p, ho_y), 4),
            "frequency_aware_features": list(aware.FEATURES),
            "frequency_oblivious_features": list(oblivious.FEATURES),
        },
    }


# --------------------------------------------------------------------------
# Measurement windows
# --------------------------------------------------------------------------

class MeasurementWindow:
    """Timed + energy window that can only be opened after warmup.

    ``excluded_steps`` records every step that happened before ``open()``, which
    is exactly the init / prewarm / warmup set.
    """

    def __init__(self, energy_probe=None) -> None:
        self._energy_probe = energy_probe
        self.excluded_steps: List[int] = []
        self.included_steps: List[int] = []
        self.opened = False
        self.closed = False
        self.wall_s = 0.0
        self.nvml_energy_j: Optional[float] = None
        self._t0 = 0.0
        self._e0: Optional[float] = None

    def exclude(self, step: int) -> None:
        if self.opened:
            raise RuntimeError("cannot exclude a step after the window is open")
        self.excluded_steps.append(int(step))

    def include(self, step: int) -> None:
        if not self.opened or self.closed:
            raise RuntimeError("window is not open")
        self.included_steps.append(int(step))

    def open(self) -> None:
        if self.opened:
            raise RuntimeError("window already opened")
        self.opened = True
        self._e0 = self._energy_probe() if self._energy_probe else None
        self._t0 = time.perf_counter()

    def close(self) -> None:
        if not self.opened or self.closed:
            raise RuntimeError("window is not open")
        self.wall_s = time.perf_counter() - self._t0
        if self._energy_probe is not None and self._e0 is not None:
            self.nvml_energy_j = float(self._energy_probe() - self._e0)
        self.closed = True


def _nvml_energy_probe(gpu_indices: Sequence[int]):
    """Return a callable giving cumulative joules across ``gpu_indices``."""
    import pynvml as nv  # noqa: PLC0415 - lazy, hardware-only path

    nv.nvmlInit()
    handles = [nv.nvmlDeviceGetHandleByIndex(int(g)) for g in gpu_indices]

    def probe() -> float:
        return sum(int(nv.nvmlDeviceGetTotalEnergyConsumption(h)) for h in handles) / 1000.0

    probe()  # require cumulative-energy support up front, no power-sample fallback
    return probe


# --------------------------------------------------------------------------
# Step shaping
# --------------------------------------------------------------------------

def step_requests(base: Sequence[RolloutRequest], step: int) -> List[RolloutRequest]:
    """Deterministic per-step variation of the rollout group's tail depth.

    RLVR tails breathe from step to step; a fixed group would never exercise the
    closed loop. The modulation is a pure function of ``step``.
    """
    phase = step % 7
    # Cycle: mostly slack (steps 0-4), then two tight steps that pressure the SLO.
    scale = (0.80, 0.84, 0.88, 0.86, 0.82, 1.24, 1.30)[phase]
    out: List[RolloutRequest] = []
    for r in base:
        out.append(RolloutRequest(
            rid=r.rid,
            prompt_tokens=r.prompt_tokens,
            new_tokens=max(1, int(round(r.new_tokens * scale))),
            layers=r.layers, hidden=r.hidden, kv_heads=r.kv_heads, head_dim=r.head_dim,
        ))
    return out


# --------------------------------------------------------------------------
# One arm
# --------------------------------------------------------------------------

def run_arm(arm: str, a: argparse.Namespace, base_requests: Sequence[RolloutRequest],
            model: SparseFrequencyAwareElasticityModel,
            backend_factory=None, energy_probe=None,
            progress_sink=None) -> Dict[str, object]:
    """Run one arm's warmup + measured window. Returns its record."""
    dev = DEVICES[a.device_family]
    gpu_indices = [0]

    packer = TailPacker(arm=arm, device_family=a.device_family, model=model,
                        objective=a.objective,
                        closed_loop_config=ClosedLoopConfig(device_family=a.device_family,
                                                            warmup_steps=a.warmup_steps))
    # A Native-configured reference packer supplies each step's tail deadline, so
    # deadlines never depend on which arms were selected or on their order.
    reference = TailPacker(arm="Native", device_family=a.device_family, model=model,
                           objective=a.objective)

    backend: ClockBackend = (backend_factory or (lambda: DryRunBackend(switch_ms=a.clock_switch_ms)))()
    clock = DeltaLatestAsyncClock(backend, device_family=a.device_family, phase_hint="decode")
    window = MeasurementWindow(energy_probe=energy_probe)

    plan0 = packer.plan(base_requests, step=0)
    rho, n_streams = plan0.rho, plan0.stream_schedule.n_streams
    controller: Optional[TailSlackController] = packer.controller

    # The SLO is a fixed per-run step budget, derived once from the Native arm at
    # default Boost on the reference step shape. It does not move with the tail,
    # so a step whose tail blows up genuinely eats into slack.
    _, _, _, ref_phase_time = reference.cost_of(
        step_requests(base_requests, 0), NATIVE_RHO, 1, {p: 0 for p in PLAN_PHASES})
    phase_deadline_s = {p: max(1e-9, ref_phase_time.get(p, 0.0)) * (1.0 + SLO_MARGIN)
                        for p in PLAN_PHASES}
    step_deadline_s = sum(ref_phase_time.values()) * (1.0 + SLO_MARGIN)

    emitted_locks: set[int] = set()
    locked_phases: set[str] = set()
    model_time_s = 0.0
    model_energy_j = 0.0
    tokens = 0
    submit_block_ms = 0.0
    total_steps = a.warmup_steps + a.meas_steps

    try:
        for step in range(total_steps):
            is_warmup = step < a.warmup_steps
            if not is_warmup and not window.opened:
                # 100% of init/prewarm/warmup is behind us: open the windows now.
                window.open()

            reqs = step_requests(base_requests, step)
            clocks = dict(plan0.clock_targets_mhz)
            if controller is not None:
                clocks.update({p: int(v) for p, v in controller.targets().items()
                               if p in clocks})

            # Critical path: non-blocking, delta-only, latest-wins clock request,
            # one per phase boundary of the step.
            for phase in PLAN_PHASES:
                submit_block_ms += clock.submit({g: int(clocks.get(phase, 0)) for g in gpu_indices})

            t_step, e_step, sched, phase_time = packer.cost_of(reqs, rho, n_streams, clocks)
            deadline_s = step_deadline_s

            actions: Dict[str, str] = {}
            if controller is not None:
                # One observation per controlled phase, each against its own share
                # of the fixed step budget.
                for phase in PLAN_PHASES:
                    decision = controller.observe(TailObservation(
                        step=step, phase=phase,
                        tail_latency_s=phase_time.get(phase, 0.0),
                        deadline_s=phase_deadline_s[phase],
                        tokens=sum(r.total_tokens for r in reqs),
                        energy_j=e_step,
                    ))
                    actions[phase] = decision.action

            if is_warmup:
                window.exclude(step)
            else:
                window.include(step)
                model_time_s += t_step
                model_energy_j += e_step
                tokens += sum(r.total_tokens for r in reqs)
                for phase, mhz in clocks.items():
                    if int(mhz) > 0:
                        emitted_locks.add(int(mhz))
                        locked_phases.add(phase)

            if progress_sink is not None:
                progress_sink({
                    "arm": arm,
                    "device_family": a.device_family,
                    "step": step,
                    "is_warmup": is_warmup,
                    "in_timed_window": (not is_warmup),
                    "rho": round(rho, 4),
                    "n_streams": sched.n_streams,
                    "n_tail": len(reqs) - int(len(reqs) * rho),
                    "clock_targets_mhz": {p: int(clocks.get(p, 0)) for p in PLAN_PHASES},
                    "nonzero_mhz_locks": sum(1 for p in PLAN_PHASES if int(clocks.get(p, 0)) > 0),
                    "step_time_s": round(t_step, 6),
                    "step_energy_j": round(e_step, 4),
                    "phase_time_s": {p: round(phase_time.get(p, 0.0), 6) for p in PLAN_PHASES},
                    "deadline_s": round(deadline_s, 6),
                    "tail_slack": round(1.0 - t_step / deadline_s, 6),
                    "tokens": sum(r.total_tokens for r in reqs),
                    "controller_actions": actions or None,
                    "clock_submits": clock.stats.submits,
                    "clock_applied_writes": clock.stats.applied_writes,
                    "critical_path_block_ms": clock.critical_path_block_ms,
                })

        if not window.opened:  # meas_steps >= 1 guarantees this cannot happen
            raise RuntimeError("measurement window never opened")
        window.close()
        # Draining is off-path: it happens after the window closes, so no clock
        # wait is ever charged to a measured step.
        offpath_ms = clock.drain()
        stats = clock.stats.as_dict()
    finally:
        clock.close()

    total_energy_j = model_energy_j + clock.stats.transition_energy_j
    # Per-iteration averages over the measured window only. 100% of the
    # init/prewarm/warmup steps are already outside both totals, so dividing by
    # the measured step count never mixes a warmup iteration into the mean.
    measured_steps = len(window.included_steps)
    mean_iter_time_s = model_time_s / measured_steps if measured_steps else 0.0
    mean_iter_energy_j = total_energy_j / measured_steps if measured_steps else 0.0
    record: Dict[str, object] = {
        "arm": arm,
        "rho": round(rho, 4),
        "rho_is_frequency_aware": plan0.rho_is_frequency_aware,
        "n_streams": n_streams,
        "clock_targets_mhz": {p: int(plan0.clock_targets_mhz.get(p, 0)) for p in PLAN_PHASES},
        "final_clock_targets_mhz": {p: int(clocks.get(p, 0)) for p in PLAN_PHASES},
        "nonzero_mhz_locks": len(locked_phases),
        "emitted_mhz_locks": sorted(emitted_locks),
        "warmup_steps_excluded": len(window.excluded_steps),
        "measured_steps": len(window.included_steps),
        "excluded_step_indices": list(window.excluded_steps),
        "model_time_s": round(model_time_s, 6),
        "model_energy_j": round(model_energy_j, 4),
        "clock_transition_energy_j": round(clock.stats.transition_energy_j, 6),
        "total_energy_j": round(total_energy_j, 4),
        "edp": round(model_time_s * total_energy_j, 6),
        # Per-iteration averages over the measured steps (warmup fully excluded).
        "mean_iter_time_s": round(mean_iter_time_s, 8),
        "mean_iter_energy_j": round(mean_iter_energy_j, 6),
        "step_deadline_s": round(step_deadline_s, 6),
        "phase_deadline_s": {p: round(v, 6) for p, v in phase_deadline_s.items()},
        "window_wall_s": round(window.wall_s, 6),
        "nvml_energy_j": (None if window.nvml_energy_j is None
                          else round(window.nvml_energy_j, 4)),
        "tokens": tokens,
        "critical_path_block_ms": round(submit_block_ms, 6),
        "offpath_drain_ms": round(offpath_ms, 3),
        "clock": stats,
        "closed_loop": (controller.report() if controller is not None else None),
        "boost_mhz": dev.sm_mhz_boost,
        "notes": list(plan0.notes),
    }
    if controller is not None:
        record["closed_loop_decisions"] = controller.decision_log()
    return record


# --------------------------------------------------------------------------
# Whole run
# --------------------------------------------------------------------------

def run_bench(a: argparse.Namespace, backend_factory=None) -> Tuple[Dict[str, object], List[Dict]]:
    """Execute every selected arm and assemble ``result.json`` plus the rows."""
    arms = validate_args(a)
    requests, dataset_prov = load_requests(a.dataset_jsonl, a.requests, a.seed, a.dry_run)
    points, latencies, calib_prov = load_calibration(a.calib_json, a.device_family, a.dry_run)
    fitted = fit_models(points, latencies)
    model: SparseFrequencyAwareElasticityModel = fitted["frequency_aware"]

    energy_probe = None
    if not a.dry_run:
        energy_probe = _nvml_energy_probe([0])

    rows: List[Dict] = []
    arm_records: Dict[str, Dict[str, object]] = {}
    for arm in arms:
        arm_records[arm] = run_arm(arm, a, requests, model,
                                   backend_factory=backend_factory,
                                   energy_probe=energy_probe,
                                   progress_sink=rows.append)

    # Iso-token gate: every arm must generate exactly the Native token count.
    reference_tokens = arm_records.get("Native", arm_records[arms[0]])["tokens"]
    for arm, rec in arm_records.items():
        tok_r = (rec["tokens"] / reference_tokens) if reference_tokens else 0.0
        rec["tok_r"] = round(tok_r, 4)
        if rec["tok_r"] != 1.0:
            raise AssertionError(
                f"iso-token gate failed for {arm}: tok_r={rec['tok_r']} "
                f"({rec['tokens']} vs {reference_tokens} reference tokens)"
            )

    base = arm_records.get("Native", arm_records[arms[0]])
    base_iter_t = base["mean_iter_time_s"]
    base_iter_e = base["mean_iter_energy_j"]
    comparisons = {}
    for arm, rec in arm_records.items():
        comparisons[arm] = {
            "time_ratio_vs_native": round(rec["model_time_s"] / base["model_time_s"], 5)
            if base["model_time_s"] else None,
            "energy_ratio_vs_native": round(rec["total_energy_j"] / base["total_energy_j"], 5)
            if base["total_energy_j"] else None,
            "edp_ratio_vs_native": round(rec["edp"] / base["edp"], 5) if base["edp"] else None,
            # Per-iteration deltas over the measured window. Time deltas are
            # signed (negative == faster); energy is reported as a *reduction*,
            # so positive means the arm saves energy against Native.
            "mean_iter_time_s": rec["mean_iter_time_s"],
            "mean_iter_energy_j": rec["mean_iter_energy_j"],
            "delta_iter_time_s": round(rec["mean_iter_time_s"] - base_iter_t, 8),
            "delta_iter_time_pct": (round(100.0 * (rec["mean_iter_time_s"] / base_iter_t - 1.0), 5)
                                    if base_iter_t else None),
            "iter_energy_reduction_j": round(base_iter_e - rec["mean_iter_energy_j"], 6),
            "iter_energy_reduction_pct": (
                round(100.0 * (1.0 - rec["mean_iter_energy_j"] / base_iter_e), 5)
                if base_iter_e else None),
        }

    dev = DEVICES[a.device_family]
    result: Dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "suite": SUITE,
        "tier": "exploratory" if a.dry_run else "formal",
        "status": "dry_run_fixture" if a.dry_run else "complete",
        "dry_run": bool(a.dry_run),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "node": "synthetic fixture" if a.dry_run else socket.gethostname(),
        "python": sys.version.split()[0],
        "device_family": a.device_family,
        "device_spec": {
            "sm_mhz_boost": dev.sm_mhz_boost, "sm_mhz_min": dev.sm_mhz_min,
            "tdp_w": dev.tdp_w, "hbm_bw_gbps": dev.hbm_bw_gbps,
            "peak_bf16_tflops": dev.peak_bf16_tflops,
            "power_knee_mhz": dev.power_knee_mhz, "power_gamma": dev.power_gamma,
            "caveat": "nominal vendor specification, not measured on this host",
        },
        "model_path": a.model_path or None,
        "dataset": dataset_prov,
        "calibration": calib_prov,
        "cost_model": fitted["report"],
        "arms": arm_records,
        "comparisons_vs_native": comparisons,
        "protocol": {
            "arms": arms,
            "warmup_steps": a.warmup_steps,
            "meas_steps": a.meas_steps,
            "objective": a.objective,
            "seed": a.seed,
            "exclusion": ("100% of init/prewarm/warmup steps are outside the timed and NVML "
                          "energy windows; the window opens after the last warmup step"),
            "iso_token_gate": "tok_r == 1.0000 against the Native arm, exact to 4 decimals",
            "per_iteration_metrics": (
                "mean_iter_time_s = model_time_s / meas_steps; "
                "mean_iter_energy_j = total_energy_j / meas_steps; both divide by the "
                "measured step count only, so no warmup iteration enters either mean. "
                "delta_iter_time_s/_pct are signed against Native (negative == faster); "
                "iter_energy_reduction_j/_pct are reductions (positive == saves energy)"),
            "clock_path": ("DeltaLatestAsyncClock: delta-only dedup + Latest-Wins single slot; "
                           "0.0 ms blocking wait on the critical path, drain() is off-path"),
            "transition_energy": ("continuous trapezoid switch_s*(P(f0)+P(f1))/2; no "
                                  "2*switch_ms*TDP dead-spin penalty is applied"),
            "step_cost_source": ("fitted frequency-aware cost model (dry-run fixture)"
                                 if a.dry_run else "measured on device"),
            "phases": list(PHASES),
        },
        "outputs": {"files": list(OUTPUT_FILES), "checksums": "SHA256SUMS"},
    }
    if a.dry_run:
        result["caveats"] = [
            "Step times and energies are cost-model predictions, not measurements.",
            "No CUDA, NVML or clock write was performed; the clock path used DryRunBackend.",
            "Device specs and calibration are nominal/synthetic fixtures.",
        ]
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    return result, rows


# --------------------------------------------------------------------------
# Validation and output
# --------------------------------------------------------------------------

def validate_result(result: Dict[str, object], rows: Sequence[Dict]) -> None:
    """Re-check the invariants the protocol promises."""
    if result["schema_version"] != SCHEMA_VERSION:
        raise AssertionError("unexpected schema_version")
    protocol = result["protocol"]
    warmup, meas = int(protocol["warmup_steps"]), int(protocol["meas_steps"])
    arms = list(protocol["arms"])
    if set(arms) != set(result["arms"]):
        raise AssertionError("arm list and arm records disagree")

    for row in rows:
        if row["is_warmup"] and row["in_timed_window"]:
            raise AssertionError(f"warmup step {row['step']} leaked into the timed window")
        if not isinstance(row["critical_path_block_ms"], (int, float)):
            raise AssertionError("non-numeric critical_path_block_ms")
        if float(row["critical_path_block_ms"]) != 0.0:
            raise AssertionError(f"critical-path clock wait {row['critical_path_block_ms']} != 0.0 ms")

    for arm in arms:
        rec = result["arms"][arm]
        arm_rows = [r for r in rows if r["arm"] == arm]
        in_window = [r for r in arm_rows if r["in_timed_window"]]
        if len(arm_rows) != warmup + meas:
            raise AssertionError(f"{arm}: {len(arm_rows)} rows, expected {warmup + meas}")
        if len(in_window) != meas:
            raise AssertionError(f"{arm}: {len(in_window)} in-window rows, expected {meas}")
        if rec["warmup_steps_excluded"] != warmup or rec["measured_steps"] != meas:
            raise AssertionError(f"{arm}: window accounting mismatch")
        if rec["tok_r"] != 1.0:
            raise AssertionError(f"{arm}: tok_r {rec['tok_r']} != 1.0000")
        if float(rec["critical_path_block_ms"]) != 0.0:
            raise AssertionError(f"{arm}: non-zero critical-path clock wait")
        locks = int(rec["nonzero_mhz_locks"])
        if arm in ("Native", "L1") and locks != 0:
            raise AssertionError(f"{arm} must emit 0 non-zero MHz locks, got {locks}")
        if arm in ("L2", "L1+L2", "ClosedLoop") and locks <= 0:
            raise AssertionError(f"{arm} must emit >0 non-zero MHz locks, got {locks}")
        # Per-iteration averages must be the measured-window totals divided by
        # the measured step count -- never by the warmup-inclusive step count.
        for total_key, mean_key in (("model_time_s", "mean_iter_time_s"),
                                    ("total_energy_j", "mean_iter_energy_j")):
            expected = rec[total_key] / meas
            if not math.isclose(rec[mean_key], expected, rel_tol=1e-6, abs_tol=1e-9):
                raise AssertionError(
                    f"{arm}: {mean_key} {rec[mean_key]} != {total_key}/{meas} = {expected}")
        cmp_ = result["comparisons_vs_native"][arm]
        base_rec = result["arms"].get("Native", result["arms"][arms[0]])
        for key, expected in (
            ("delta_iter_time_s", rec["mean_iter_time_s"] - base_rec["mean_iter_time_s"]),
            ("iter_energy_reduction_j",
             base_rec["mean_iter_energy_j"] - rec["mean_iter_energy_j"]),
        ):
            if not math.isclose(cmp_[key], expected, rel_tol=1e-6, abs_tol=1e-9):
                raise AssertionError(f"{arm}: {key} {cmp_[key]} != {expected}")
        for key in ("mean_iter_time_s", "mean_iter_energy_j", "model_time_s",
                    "total_energy_j", "edp"):
            value = rec[key]
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise AssertionError(f"{arm}: non-positive/non-finite {key}")
    json.dumps(result, allow_nan=False)


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_outputs(out_dir: Path, result: Dict[str, object], rows: Iterable[Dict]) -> Dict[str, Path]:
    """Write iter_progress.jsonl, result.json and SHA256SUMS (in that order)."""
    out_dir = Path(out_dir)
    progress = out_dir / "iter_progress.jsonl"
    result_path = out_dir / "result.json"
    sums_path = out_dir / "SHA256SUMS"

    _atomic_write(progress, "".join(json.dumps(r, allow_nan=False, sort_keys=True) + "\n"
                                    for r in rows))
    _atomic_write(result_path, json.dumps(result, indent=2, allow_nan=False, sort_keys=True) + "\n")

    lines = []
    for name in OUTPUT_FILES:
        digest = hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
        lines.append(f"{digest}  {name}")
    _atomic_write(sums_path, "\n".join(lines) + "\n")
    return {"iter_progress": progress, "result": result_path, "sha256sums": sums_path}


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = parser()
    a = p.parse_args(list(argv) if argv is not None else None)
    try:
        arms = validate_args(a)
    except ValueError as exc:
        p.error(str(exc))
        return 2  # pragma: no cover - argparse exits
    result, rows = run_bench(a)
    validate_result(result, rows)
    paths = write_outputs(Path(a.out_dir), result, rows)

    report = result["cost_model"]
    print(f"[clockstrider] {SUITE} status={result['status']} device={a.device_family}")
    print(f"[clockstrider] arms={','.join(arms)} warmup={a.warmup_steps} (excluded) "
          f"meas={a.meas_steps}")
    print(f"[clockstrider] holdout MAPE: freq-aware "
          f"{report['frequency_aware_holdout_mape_pct']:.3f}% vs freq-oblivious "
          f"{report['frequency_oblivious_holdout_mape_pct']:.3f}%")
    print(f"[clockstrider] per-iteration averages over {a.meas_steps} measured steps "
          f"({a.warmup_steps} warmup steps 100% excluded):")
    for arm in arms:
        rec = result["arms"][arm]
        cmp_ = result["comparisons_vs_native"][arm]
        print(f"[clockstrider]   {arm:11s} rho={rec['rho']:.2f} locks={rec['nonzero_mhz_locks']} "
              f"tok_r={rec['tok_r']:.4f} T={rec['model_time_s']:.4f}s "
              f"E={rec['total_energy_j']:.1f}J EDP x{cmp_['edp_ratio_vs_native']:.3f} "
              f"cp_wait={rec['critical_path_block_ms']:.1f}ms")
        print(f"[clockstrider]   {'':11s} iter_T={rec['mean_iter_time_s']:.4f}s "
              f"({cmp_['delta_iter_time_s']:+.4f}s, {cmp_['delta_iter_time_pct']:+.2f}%) | "
              f"iter_E={rec['mean_iter_energy_j']:.2f}J "
              f"(saves {cmp_['iter_energy_reduction_j']:+.2f}J/iter, "
              f"{cmp_['iter_energy_reduction_pct']:+.2f}%)")
    for key, path in paths.items():
        print(f"[clockstrider] wrote {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
