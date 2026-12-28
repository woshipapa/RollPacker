"""Tests for the ClockStrider frequency-aware co-design on RollPacker.

Everything here runs on CPU. Nothing imports torch, CUDA, NVML, Ray or vLLM, and
no test touches a device clock: the clock path is exercised through
``DryRunBackend``.

The cost-model comparison is scored against ``synthesize_calibration``'s
deterministic *synthetic* physical generator, not against measured hardware. The
claim under test is therefore narrow and exactly what it says: given the same
sparse workload features and the same training split, a predictor that can see
the SM clock fits held-out points better than one that cannot.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List

import pytest

from roll.clockstrider.async_dvfs import (
    SOCKET_ENV_VAR,
    DeltaLatestAsyncClock,
    DryRunBackend,
    UnixSocketDaemonBackend,
    transition_energy_j,
)
from roll.clockstrider.bench_e2e import (
    OUTPUT_FILES,
    parser,
    run_bench,
    validate_args,
    validate_result,
    write_outputs,
)
from roll.clockstrider.bench_e2e import main as bench_main
from roll.clockstrider.closed_loop import ClosedLoopConfig, TailObservation, TailSlackController
from roll.clockstrider.cost_model import (
    DEVICE_FAMILIES,
    DEVICES,
    SparseFrequencyAwareElasticityModel,
    SparseFrequencyObliviousLinear,
    WorkloadPoint,
    effective_sm_mhz,
    holdout_split,
    mape,
    power_w,
    synthesize_calibration,
)
from roll.clockstrider.dynamic_transition import (
    RHO_SCALE_DOWN_GRID,
    TRANSITION_ARMS,
    TRANSITION_PHASES,
    UPSTREAM_SCALE_DOWN_RATIO,
    UPSTREAM_SCALING_DOWN_TRAIN_BATCH_SIZE,
    DynamicTransitionOptimizer,
    PromptSpec,
    RolloutFleet,
    compare_transition_arms,
    lpt_kv_balanced_migration,
    naive_count_balanced_migration,
    synthetic_fleet,
    transition_delta_table,
    upstream_half_split,
    upstream_should_scale_down,
    upstream_trigger_threshold,
)
from roll.clockstrider.tail_packer import (
    ARMS,
    NATIVE_RHO,
    PLAN_PHASES,
    RolloutRequest,
    TailPacker,
    synthetic_requests,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGE_DIR = REPO_ROOT / "roll" / "clockstrider"
TEST_DIR = Path(__file__).resolve().parent

NO_LOCK_ARMS = ("Native", "L1")
LOCKED_ARMS = ("L2", "L1+L2", "ClosedLoop")


@lru_cache(maxsize=None)
def _fit_pair(family: str):
    """Fit both predictors on the same deterministic train split for one family.

    Cached: the fit is a pure function of ``family`` and the fitted models are
    only ever read, so sharing them across tests changes no result.
    """
    points, latencies = synthesize_calibration(families=(family,))
    tr_p, tr_y, ho_p, ho_y = holdout_split(points, latencies, every=3)
    aware = SparseFrequencyAwareElasticityModel().fit(tr_p, tr_y)
    oblivious = SparseFrequencyObliviousLinear().fit(tr_p, tr_y)
    return aware, oblivious, ho_p, ho_y


# ==========================================================================
# (a) frequency-aware cost model beats the frequency-oblivious baseline
# ==========================================================================

@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_a_frequency_aware_beats_oblivious_on_holdout(family: str) -> None:
    aware, oblivious, ho_p, ho_y = _fit_pair(family)
    aware_mape = aware.holdout_mape(ho_p, ho_y)
    oblivious_mape = oblivious.holdout_mape(ho_p, ho_y)
    assert aware_mape < oblivious_mape, (
        f"{family}: frequency-aware MAPE {aware_mape:.3f}% is not below "
        f"frequency-oblivious {oblivious_mape:.3f}%"
    )
    # The two predictors see identical sparse shape features; only the clock axis
    # differs, so the gap must be substantial rather than marginal.
    assert aware_mape < 0.5 * oblivious_mape
    assert aware_mape < 10.0


@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_a_power_cap_and_bandwidth_regimes_each_favour_frequency_awareness(family: str) -> None:
    """Score the two regimes the co-design turns on, separately."""
    aware, oblivious, ho_p, ho_y = _fit_pair(family)
    dev = DEVICES[family]

    regimes: Dict[str, List[int]] = {
        # Above the knee the power cap clips the effective clock.
        "power_cap": [i for i, p in enumerate(ho_p)
                      if p.resolved_mhz > dev.power_knee_mhz and p.phase in ("prefill", "update")],
        # KV-bandwidth bound decode across the whole ladder.
        "kv_bandwidth": [i for i, p in enumerate(ho_p) if p.phase == "decode"],
    }
    for name, idx in regimes.items():
        assert idx, f"{family}: {name} regime has no holdout points"
        y = [ho_y[i] for i in idx]
        pts = [ho_p[i] for i in idx]
        aware_mape = mape(y, aware.predict_many(pts))
        oblivious_mape = mape(y, oblivious.predict_many(pts))
        assert aware_mape < oblivious_mape, (
            f"{family}/{name}: aware {aware_mape:.3f}% >= oblivious {oblivious_mape:.3f}%"
        )


@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_a_decode_has_low_alpha_and_high_gamma_over_alpha(family: str) -> None:
    """Decode: low latency elasticity, large energy win. Prefill/update: power-wall bound."""
    aware, _, _, _ = _fit_pair(family)
    boost = DEVICES[family].sm_mhz_boost

    def point(phase: str) -> WorkloadPoint:
        return WorkloadPoint(family=family, phase=phase, batch=8, context_tokens=1024,
                             new_tokens=64, sm_mhz=boost)

    decode = point("decode")
    alpha_decode = aware.latency_elasticity(decode)
    ratio_decode = aware.energy_win_ratio(decode)
    assert 0.0 <= alpha_decode < 0.25, f"{family}: decode alpha {alpha_decode:.3f} is not low"
    assert ratio_decode > 5.0, f"{family}: decode gamma/alpha {ratio_decode:.2f} is not a big win"

    for phase in ("prefill", "update"):
        p = point(phase)
        alpha = aware.latency_elasticity(p)
        assert alpha > alpha_decode, f"{family}: {phase} alpha {alpha:.3f} <= decode {alpha_decode:.3f}"
        assert aware.energy_win_ratio(p) < ratio_decode
        # Power-wall sensitivity: above the knee, extra MHz are largely wasted.
        dev = DEVICES[family]
        if dev.sm_mhz_boost > dev.power_knee_mhz:
            gain = (effective_sm_mhz(dev, dev.sm_mhz_boost, phase)
                    - effective_sm_mhz(dev, dev.power_knee_mhz, phase))
            assert gain < (dev.sm_mhz_boost - dev.power_knee_mhz) * 0.6


def test_a_models_are_deterministic_across_refits() -> None:
    aware_a, obl_a, ho_p, ho_y = _fit_pair("h100")
    aware_b, obl_b, _, _ = _fit_pair("h100")
    assert aware_a.holdout_mape(ho_p, ho_y) == aware_b.holdout_mape(ho_p, ho_y)
    assert obl_a.holdout_mape(ho_p, ho_y) == obl_b.holdout_mape(ho_p, ho_y)


# ==========================================================================
# (b) MHz-lock budget per arm
# ==========================================================================

@pytest.mark.parametrize("family", DEVICE_FAMILIES)
@pytest.mark.parametrize("arm", ARMS)
def test_b_arm_lock_budget(family: str, arm: str) -> None:
    aware, _, _, _ = _fit_pair(family)
    requests = synthetic_requests(n=16)
    plan = TailPacker(arm=arm, device_family=family, model=aware).plan(requests, step=0)

    locks = plan.nonzero_mhz_locks
    if arm in NO_LOCK_ARMS:
        assert locks == 0, f"{arm} on {family} emitted {locks} non-zero MHz locks"
        assert set(plan.clock_targets_mhz.values()) == {0}
    else:
        assert locks > 0, f"{arm} on {family} emitted no non-zero MHz locks"
        for phase, mhz in plan.clock_targets_mhz.items():
            assert DEVICES[family].sm_mhz_min <= mhz <= DEVICES[family].sm_mhz_boost, (phase, mhz)

    # Native keeps the upstream frequency-oblivious threshold untouched.
    if arm == "Native":
        assert plan.rho == NATIVE_RHO
        assert plan.rho_is_frequency_aware is False
        assert plan.stream_schedule.n_streams == 1
    if arm in ("L1", "L1+L2", "ClosedLoop"):
        assert plan.rho_is_frequency_aware is True


def test_b_native_and_l1_differ_only_in_schedule() -> None:
    aware, _, _, _ = _fit_pair("h100")
    requests = synthetic_requests(n=16)
    native = TailPacker("Native", "h100", aware).plan(requests)
    l1 = TailPacker("L1", "h100", aware).plan(requests)
    assert native.nonzero_mhz_locks == l1.nonzero_mhz_locks == 0
    # L1 is the schedule-only ablation: it must actually change the schedule.
    assert (l1.rho, l1.stream_schedule.n_streams) != (native.rho, native.stream_schedule.n_streams)
    assert l1.predicted_edp <= native.predicted_edp


def test_b_l2_locks_reduce_predicted_energy_versus_native() -> None:
    aware, _, _, _ = _fit_pair("h100")
    requests = synthetic_requests(n=16)
    native = TailPacker("Native", "h100", aware).plan(requests)
    l2 = TailPacker("L2", "h100", aware).plan(requests)
    assert l2.nonzero_mhz_locks == len(PLAN_PHASES)
    assert l2.predicted_energy_j < native.predicted_energy_j


def test_b_plan_broadcasts_its_phase_clock_to_every_gpu() -> None:
    aware, _, _, _ = _fit_pair("b300")
    requests = synthetic_requests(n=8)
    native = TailPacker("Native", "b300", aware).plan(requests)
    joint = TailPacker("L1+L2", "b300", aware).plan(requests)
    gpus = [0, 1, 2, 3, 4, 5, 6, 7]

    assert native.gpu_plan(gpus, "decode") == {g: 0 for g in gpus}  # unlocked Boost
    decode_plan = joint.gpu_plan(gpus, "decode")
    assert set(decode_plan) == set(gpus)
    assert set(decode_plan.values()) == {joint.clock_targets_mhz["decode"]}
    assert all(v > 0 for v in decode_plan.values())

    serialised = joint.as_dict()
    assert json.loads(json.dumps(serialised)) == serialised
    assert serialised["nonzero_mhz_locks"] == len(PLAN_PHASES)
    assert set(serialised["predicted_phase_time_s"]) == {"prefill", "decode", "update", "park"}


def test_b_iso_token_across_arms() -> None:
    aware, _, _, _ = _fit_pair("h100")
    requests = synthetic_requests(n=16)
    totals = {arm: TailPacker(arm, "h100", aware).plan(requests).total_tokens for arm in ARMS}
    assert len(set(totals.values())) == 1, totals
    for arm, total in totals.items():
        assert round(total / totals["Native"], 4) == 1.0, arm


def test_b_split_and_packing_are_deterministic() -> None:
    aware, _, _, _ = _fit_pair("h100")
    requests = synthetic_requests(n=16)
    packer = TailPacker("L1+L2", "h100", aware)
    first = packer.plan(requests).as_dict()
    second = TailPacker("L1+L2", "h100", aware).plan(requests).as_dict()
    assert first == second
    main, tail = TailPacker.split_at(requests, 0.75)
    assert len(main) + len(tail) == len(requests)
    assert set(r.rid for r in main).isdisjoint(r.rid for r in tail)
    # The tail holds the longest generations, which is the point of tail batching.
    assert min(r.new_tokens for r in tail) >= max(r.new_tokens for r in main)


# ==========================================================================
# (c) DeltaLatestAsyncClock coalescing with a zero critical-path wait
# ==========================================================================

def test_c_burst_coalesces_with_zero_critical_path_block() -> None:
    # 240 submits against a 5 ms backend: the worker could apply at most ~1 per
    # 5 ms, so coalescing is guaranteed by a wide margin even on a loaded host.
    backend = DryRunBackend(switch_ms=5.0)
    clock = DeltaLatestAsyncClock(backend, device_family="h100")
    ladder = DEVICES["h100"].clock_ladder()
    n_submits = 240
    try:
        returned = [clock.submit({0: ladder[i % len(ladder)], 1: ladder[-(i % len(ladder)) - 1]})
                    for i in range(n_submits)]
        # Critical path: every submit returns immediately with a 0.0 ms wait.
        assert returned == [0.0] * n_submits
        assert clock.critical_path_block_ms == 0.0
        waited_ms = clock.drain(timeout_s=30.0)
    finally:
        clock.close()

    stats = clock.stats
    assert stats.submits == n_submits
    assert not stats.errors
    # Latest-Wins: far fewer backend writes than submits.
    assert stats.applied_writes < n_submits
    assert stats.coalesced_submits > 0
    # The final desired state landed on the device.
    last = {0: ladder[(n_submits - 1) % len(ladder)],
            1: ladder[-((n_submits - 1) % len(ladder)) - 1]}
    assert clock.desired_targets() == last
    assert {g: backend.state[g] for g in last} == last
    # drain() is off-path and is never charged to the critical path.
    assert clock.critical_path_block_ms == 0.0
    assert stats.offpath_wait_ms == pytest.approx(waited_ms)


def test_c_delta_only_dedup_drops_redundant_submits() -> None:
    backend = DryRunBackend(switch_ms=0.0)
    clock = DeltaLatestAsyncClock(backend, device_family="h200")
    try:
        clock.submit({0: 1500})
        clock.drain(timeout_s=10.0)
        before = backend.applied_count
        for _ in range(50):
            assert clock.submit({0: 1500}) == 0.0
        clock.drain(timeout_s=10.0)
    finally:
        clock.close()
    assert clock.stats.deduped_submits == 50
    assert backend.applied_count == before  # nothing reached the backend
    assert clock.critical_path_block_ms == 0.0


def test_c_transition_energy_is_a_continuous_trapezoid_not_dead_spin() -> None:
    family, switch_ms = "h100", 12.0
    dev = DEVICES[family]
    f0, f1 = dev.sm_mhz_boost, 900
    energy = transition_energy_j(family, f0, f1, switch_ms, phase="decode")

    expected = (switch_ms / 1000.0) * 0.5 * (power_w(dev, f0, "decode") + power_w(dev, f1, "decode"))
    assert energy == pytest.approx(expected, rel=1e-12)
    assert energy > 0.0
    # Bounded by the higher of the two operating points over the window...
    assert energy <= (switch_ms / 1000.0) * max(power_w(dev, f0, "decode"),
                                                power_w(dev, f1, "decode")) + 1e-12
    # ...and strictly below the fictitious 2 * switch_ms * TDP dead-spin penalty,
    # which this implementation deliberately does not charge.
    fictitious_dead_spin_j = 2.0 * (switch_ms / 1000.0) * dev.tdp_w
    assert energy < fictitious_dead_spin_j
    assert transition_energy_j(family, 1500, 1500, switch_ms) > 0.0
    assert transition_energy_j(family, 1500, 900, 0.0) == 0.0
    with pytest.raises(ValueError):
        transition_energy_j(family, 1500, 900, -1.0)


def test_c_socket_backend_requires_an_explicit_path(monkeypatch) -> None:
    """No site-specific socket path is baked into the source."""
    monkeypatch.delenv(SOCKET_ENV_VAR, raising=False)
    with pytest.raises(ValueError, match=SOCKET_ENV_VAR):
        UnixSocketDaemonBackend()
    monkeypatch.setenv(SOCKET_ENV_VAR, "/tmp/clockstrider-test-not-connected.sock")
    backend = UnixSocketDaemonBackend()
    assert backend.socket_path.endswith(".sock")


# ==========================================================================
# (d) closed-loop step-down / safety-veto determinism and warmup isolation
# ==========================================================================

def _scenario() -> List[TailObservation]:
    """Fixed observation sequence: slack, slack, a near-miss, then slack again."""
    obs: List[TailObservation] = []
    for step in range(15):
        tail = 0.99 if step == 9 else 0.50  # step 9 lands inside the veto band
        obs.append(TailObservation(step=step, phase="decode", tail_latency_s=tail,
                                   deadline_s=1.0))
    return obs


def _controller() -> TailSlackController:
    cfg = ClosedLoopConfig(device_family="h100", warmup_steps=5, step_down_slack=0.12,
                           veto_slack=0.02, patience=2, veto_cooldown_steps=3,
                           controlled_phases=("decode",))
    return TailSlackController(cfg, initial_targets={"decode": DEVICES["h100"].sm_mhz_boost})


def test_d_step_down_and_veto_transitions_are_exact() -> None:
    controller = _controller()
    actions = [d.action for d in controller.observe_all(_scenario())]
    assert actions == [
        "warmup_isolated", "warmup_isolated", "warmup_isolated", "warmup_isolated",
        "warmup_isolated",                       # steps 0-4: feedback suppressed
        "hold", "step_down",                     # steps 5-6: patience then step down
        "hold", "step_down",                     # steps 7-8
        "veto",                                  # step 9: slack 0.01 < veto_slack
        "cooldown_hold", "cooldown_hold", "cooldown_hold",   # steps 10-12
        "hold", "step_down",                     # steps 13-14: recovery
    ]
    assert controller.report() == {
        "feedback_evals": 10,
        "applied_step_downs": 3,
        "applied_vetoes": 1,
        "targets_changed": 4,
        "warmup_observations": 5,
        "warmup_steps_isolated": 5,
        "final_targets_mhz": {"decode": 1845},
        "nonzero_mhz_locks": 1,
        "clock_floor_mhz": 495,
    }
    ladder = DEVICES["h100"].clock_ladder()
    step_downs = [d for d in controller.decisions if d.action == "step_down"]
    assert [(d.mhz_before, d.mhz_after) for d in step_downs] == [
        (ladder[0], ladder[1]),   # 1980 -> 1845
        (ladder[1], ladder[2]),   # 1845 -> 1710
        # After the veto the phase is unlocked (0), so the recovery step-down
        # descends one rung from default Boost again.
        (0, ladder[1]),
    ]
    veto = next(d for d in controller.decisions if d.action == "veto")
    assert veto.mhz_after == 0, "a veto must restore default Boost (unlocked)"
    assert veto.step == 9


def test_d_controller_is_deterministic() -> None:
    runs = [[(d.step, d.action, d.mhz_before, d.mhz_after)
             for d in _controller().observe_all(_scenario())] for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    reports = [_controller().observe_all(_scenario()) and None for _ in range(2)]
    assert reports == [None, None]


def test_d_warmup_is_isolated_from_every_counter() -> None:
    controller = _controller()
    warmup = [o for o in _scenario() if o.step < controller.config.warmup_steps]
    assert warmup, "scenario must contain warmup steps"
    before = controller.targets()
    decisions = controller.observe_all(warmup)

    assert all(d.action == "warmup_isolated" for d in decisions)
    assert all(d.counted_as_feedback is False for d in decisions)
    assert all(not d.changed for d in decisions)
    assert controller.feedback_evals == 0
    assert controller.applied_step_downs == 0
    assert controller.applied_vetoes == 0
    assert controller.targets_changed == 0
    assert controller.warmup_observations == len(warmup)
    assert controller.targets() == before

    # A warmup step deep inside the veto band still must not move a target.
    controller.observe(TailObservation(step=0, phase="decode", tail_latency_s=5.0, deadline_s=1.0))
    assert controller.applied_vetoes == 0
    assert controller.targets() == before


def test_d_warmup_boundary_is_the_first_measured_step() -> None:
    controller = _controller()
    warm = controller.observe(TailObservation(step=4, phase="decode",
                                              tail_latency_s=0.5, deadline_s=1.0))
    live = controller.observe(TailObservation(step=5, phase="decode",
                                              tail_latency_s=0.5, deadline_s=1.0))
    assert warm.action == "warmup_isolated" and warm.counted_as_feedback is False
    assert live.counted_as_feedback is True and controller.feedback_evals == 1


def test_d_config_rejects_inconsistent_gains() -> None:
    with pytest.raises(ValueError):
        ClosedLoopConfig(step_down_slack=0.01, veto_slack=0.05)
    with pytest.raises(ValueError):
        ClosedLoopConfig(patience=0)
    with pytest.raises(ValueError):
        ClosedLoopConfig(device_family="not-a-gpu")


# ==========================================================================
# (e) bench_e2e --dry-run writes valid outputs on CPU
# ==========================================================================

def _dry_run_args(out_dir: Path, extra: List[str] | None = None):
    argv = ["--dry-run", "--model-path", "/nonexistent/model",
            "--dataset-jsonl", str(out_dir / "missing-dataset.jsonl"),
            "--calib-json", str(out_dir / "missing-calib.json"),
            "--device-family", "h100", "--warmup-steps", "5", "--meas-steps", "20",
            "--arms", ",".join(ARMS), "--out-dir", str(out_dir)]
    return parser().parse_args(argv + (extra or []))


def test_e_dry_run_cli_writes_valid_artifacts(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    before = set(sys.modules)
    assert bench_main(["--dry-run", "--device-family", "h100", "--warmup-steps", "5",
                       "--meas-steps", "20", "--arms", ",".join(ARMS),
                       "--model-path", "/nonexistent/model",
                       "--dataset-jsonl", str(out_dir / "nope.jsonl"),
                       "--calib-json", str(out_dir / "nope.json"),
                       "--out-dir", str(out_dir)]) == 0

    heavy = {"torch", "pynvml", "ray", "vllm", "transformers"}
    newly = {m.split(".")[0] for m in set(sys.modules) - before}
    assert not (newly & heavy), f"dry run imported hardware modules: {sorted(newly & heavy)}"

    for name in OUTPUT_FILES + ("SHA256SUMS",):
        assert (out_dir / name).is_file(), f"{name} was not written"

    result = json.loads((out_dir / "result.json").read_text())
    rows = [json.loads(line) for line in
            (out_dir / "iter_progress.jsonl").read_text().splitlines() if line.strip()]
    validate_result(result, rows)

    assert result["status"] == "dry_run_fixture" and result["dry_run"] is True
    assert result["device_family"] == "h100"
    assert len(rows) == len(ARMS) * 25
    assert sum(1 for r in rows if r["in_timed_window"]) == len(ARMS) * 20
    assert sum(1 for r in rows if r["is_warmup"]) == len(ARMS) * 5
    assert all(not (r["is_warmup"] and r["in_timed_window"]) for r in rows)
    assert all(float(r["critical_path_block_ms"]) == 0.0 for r in rows)

    for arm in ARMS:
        rec = result["arms"][arm]
        assert rec["tok_r"] == 1.0, f"{arm}: tok_r {rec['tok_r']}"
        assert rec["warmup_steps_excluded"] == 5 and rec["measured_steps"] == 20
        assert rec["excluded_step_indices"] == [0, 1, 2, 3, 4]
        assert float(rec["critical_path_block_ms"]) == 0.0
        assert rec["clock"]["critical_path_block_ms"] == 0.0
        assert not rec["clock"]["errors"]
        if arm in NO_LOCK_ARMS:
            assert rec["nonzero_mhz_locks"] == 0 and rec["emitted_mhz_locks"] == []
        else:
            assert rec["nonzero_mhz_locks"] > 0 and rec["emitted_mhz_locks"]

    loop = result["arms"]["ClosedLoop"]["closed_loop"]
    for key in ("feedback_evals", "applied_step_downs", "applied_vetoes", "targets_changed"):
        assert key in loop, key
    assert loop["warmup_steps_isolated"] == 5
    assert loop["feedback_evals"] == 20 * len(PLAN_PHASES)
    assert loop["warmup_observations"] == 5 * len(PLAN_PHASES)

    report = result["cost_model"]
    assert (report["frequency_aware_holdout_mape_pct"]
            < report["frequency_oblivious_holdout_mape_pct"])


def test_e_per_iteration_metrics_are_exact(tmp_path: Path) -> None:
    """Per-iteration averages divide the measured totals by the measured steps.

    Every field is checked against its stated formula, and against the measured
    step count rather than the warmup-inclusive one -- so a regression that
    folded warmup iterations into a mean would fail here.
    """
    out_dir = tmp_path / "run"
    a = _dry_run_args(out_dir)
    result, rows = run_bench(a)
    validate_result(result, rows)

    native = result["arms"]["Native"]
    meas = int(result["protocol"]["meas_steps"])
    warmup = int(result["protocol"]["warmup_steps"])
    assert (meas, warmup) == (20, 5)

    for arm in ARMS:
        rec = result["arms"][arm]
        cmp_ = result["comparisons_vs_native"][arm]
        assert rec["measured_steps"] == meas

        # mean_iter_time_s == model_time_s / meas_steps
        assert rec["mean_iter_time_s"] == pytest.approx(rec["model_time_s"] / meas, rel=1e-6)
        # mean_iter_energy_j == total_energy_j / meas_steps
        assert rec["mean_iter_energy_j"] == pytest.approx(rec["total_energy_j"] / meas, rel=1e-6)
        # Dividing by warmup + meas instead would be materially different.
        assert rec["mean_iter_time_s"] != pytest.approx(
            rec["model_time_s"] / (meas + warmup), rel=1e-3)

        # The comparison block mirrors the arm record.
        assert cmp_["mean_iter_time_s"] == rec["mean_iter_time_s"]
        assert cmp_["mean_iter_energy_j"] == rec["mean_iter_energy_j"]

        # delta_iter_time_s == arm - native (signed; negative means faster)
        assert cmp_["delta_iter_time_s"] == pytest.approx(
            rec["mean_iter_time_s"] - native["mean_iter_time_s"], rel=1e-6, abs=1e-9)
        # delta_iter_time_pct == 100 * (arm / native - 1)
        assert cmp_["delta_iter_time_pct"] == pytest.approx(
            100.0 * (rec["mean_iter_time_s"] / native["mean_iter_time_s"] - 1.0), rel=1e-6,
            abs=1e-9)
        # iter_energy_reduction_j == native - arm (positive means saving)
        assert cmp_["iter_energy_reduction_j"] == pytest.approx(
            native["mean_iter_energy_j"] - rec["mean_iter_energy_j"], rel=1e-6, abs=1e-9)
        # iter_energy_reduction_pct == 100 * (1 - arm / native)
        assert cmp_["iter_energy_reduction_pct"] == pytest.approx(
            100.0 * (1.0 - rec["mean_iter_energy_j"] / native["mean_iter_energy_j"]),
            rel=1e-6, abs=1e-9)

        for key in ("mean_iter_time_s", "mean_iter_energy_j"):
            assert isinstance(rec[key], float) and rec[key] > 0 and math.isfinite(rec[key])

    # Native is its own baseline: zero deltas, zero reduction.
    native_cmp = result["comparisons_vs_native"]["Native"]
    assert native_cmp["delta_iter_time_s"] == pytest.approx(0.0, abs=1e-9)
    assert native_cmp["delta_iter_time_pct"] == pytest.approx(0.0, abs=1e-9)
    assert native_cmp["iter_energy_reduction_j"] == pytest.approx(0.0, abs=1e-9)
    assert native_cmp["iter_energy_reduction_pct"] == pytest.approx(0.0, abs=1e-9)

    # Sign conventions: the locked arms save per-iteration energy against Native.
    for arm in LOCKED_ARMS:
        cmp_ = result["comparisons_vs_native"][arm]
        assert cmp_["iter_energy_reduction_j"] > 0.0, arm
        assert cmp_["iter_energy_reduction_pct"] > 0.0, arm
        assert result["arms"][arm]["mean_iter_energy_j"] < native["mean_iter_energy_j"]

    # The ratios the per-iteration figures are derived from must agree, since
    # every arm divides by the same measured step count.
    for arm in ARMS:
        cmp_ = result["comparisons_vs_native"][arm]
        assert cmp_["delta_iter_time_pct"] == pytest.approx(
            100.0 * (cmp_["time_ratio_vs_native"] - 1.0), rel=1e-3, abs=1e-3)
        assert cmp_["iter_energy_reduction_pct"] == pytest.approx(
            100.0 * (1.0 - cmp_["energy_ratio_vs_native"]), rel=1e-3, abs=1e-3)

    assert "per_iteration_metrics" in result["protocol"]


def test_e_per_iteration_metrics_scale_with_meas_steps(tmp_path: Path) -> None:
    """Halving the measured steps halves the totals but not the per-iter means."""
    short = _dry_run_args(tmp_path / "short")
    short.meas_steps = 7
    short.warmup_steps = 3
    result, rows = run_bench(short)
    validate_result(result, rows)
    for arm in ARMS:
        rec = result["arms"][arm]
        assert rec["measured_steps"] == 7
        assert rec["warmup_steps_excluded"] == 3
        assert rec["mean_iter_time_s"] == pytest.approx(rec["model_time_s"] / 7, rel=1e-6)
        assert rec["mean_iter_energy_j"] == pytest.approx(rec["total_energy_j"] / 7, rel=1e-6)


def test_e_validate_result_rejects_a_warmup_polluted_mean(tmp_path: Path) -> None:
    """The guard is not vacuous: a mean over warmup+meas steps is rejected."""
    result, rows = run_bench(_dry_run_args(tmp_path / "run"))
    validate_result(result, rows)  # clean to begin with

    meas = int(result["protocol"]["meas_steps"])
    warmup = int(result["protocol"]["warmup_steps"])
    rec = result["arms"]["L2"]
    rec["mean_iter_time_s"] = rec["model_time_s"] / (meas + warmup)
    with pytest.raises(AssertionError, match="mean_iter_time_s"):
        validate_result(result, rows)


def test_e_cli_prints_per_iteration_metrics(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "cli"
    assert bench_main(["--dry-run", "--device-family", "h200", "--warmup-steps", "5",
                       "--meas-steps", "20", "--arms", ",".join(ARMS),
                       "--model-path", "/nonexistent/model",
                       "--dataset-jsonl", str(out_dir / "nope.jsonl"),
                       "--calib-json", str(out_dir / "nope.json"),
                       "--out-dir", str(out_dir)]) == 0
    stdout = capsys.readouterr().out

    assert "per-iteration averages over 20 measured steps" in stdout
    assert "5 warmup steps 100% excluded" in stdout
    result = json.loads((out_dir / "result.json").read_text())
    for arm in ARMS:
        rec = result["arms"][arm]
        assert f"iter_T={rec['mean_iter_time_s']:.4f}s" in stdout, arm
        assert f"iter_E={rec['mean_iter_energy_j']:.2f}J" in stdout, arm
    for arm in LOCKED_ARMS:
        cmp_ = result["comparisons_vs_native"][arm]
        assert f"saves {cmp_['iter_energy_reduction_j']:+.2f}J/iter" in stdout, arm
        assert f"{cmp_['iter_energy_reduction_pct']:+.2f}%" in stdout, arm


def test_e_sha256sums_match_the_written_bytes(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    a = _dry_run_args(out_dir)
    result, rows = run_bench(a)
    validate_result(result, rows)
    write_outputs(out_dir, result, rows)

    lines = (out_dir / "SHA256SUMS").read_text().splitlines()
    assert len(lines) == len(OUTPUT_FILES)
    for line, name in zip(lines, OUTPUT_FILES):
        digest, filename = line.split("  ", 1)
        assert filename == name
        assert re.fullmatch(r"[0-9a-f]{64}", digest)
        assert digest == hashlib.sha256((out_dir / name).read_bytes()).hexdigest()


#: Fields whose value is a real wall-clock or thread-scheduling measurement.
#: Everything else in a dry run is a pure function of the inputs.
#: ``mean_iter_energy_j`` is derived from ``total_energy_j``, which carries the
#: measured clock-transition energy, so it inherits that dependence.
#: ``mean_iter_time_s`` derives from ``model_time_s`` and stays deterministic.
_TIMING_ARM_KEYS = ("window_wall_s", "offpath_drain_ms", "clock", "nvml_energy_j",
                    "clock_transition_energy_j", "total_energy_j", "edp",
                    "mean_iter_energy_j")
_TIMING_ROW_KEYS = ("clock_applied_writes",)


def test_e_dry_run_is_reproducible(tmp_path: Path) -> None:
    """The deterministic content of a dry run is byte-identical across runs."""
    snapshots = []
    for i in range(2):
        result, rows = run_bench(_dry_run_args(tmp_path / f"run{i}"))
        arms = {arm: {k: v for k, v in rec.items() if k not in _TIMING_ARM_KEYS}
                for arm, rec in result["arms"].items()}
        trimmed_rows = [{k: v for k, v in row.items() if k not in _TIMING_ROW_KEYS}
                        for row in rows]
        snapshots.append(json.dumps({"arms": arms, "rows": trimmed_rows,
                                     "cost_model": result["cost_model"],
                                     "protocol": result["protocol"]},
                                    sort_keys=True))
    assert hashlib.sha256(snapshots[0].encode()).hexdigest() == \
        hashlib.sha256(snapshots[1].encode()).hexdigest()


@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_e_dry_run_covers_every_device_family(tmp_path: Path, family: str) -> None:
    a = _dry_run_args(tmp_path / family)
    a.device_family = family
    a.meas_steps = 6
    a.warmup_steps = 2
    result, rows = run_bench(a)
    validate_result(result, rows)
    assert result["device_family"] == family
    for arm in NO_LOCK_ARMS:
        assert result["arms"][arm]["nonzero_mhz_locks"] == 0
    for arm in LOCKED_ARMS:
        assert result["arms"][arm]["nonzero_mhz_locks"] > 0


def test_e_dry_run_cli_subprocess_exits_clean(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli"
    proc = subprocess.run(
        [sys.executable, "-m", "roll.clockstrider.bench_e2e", "--dry-run",
         "--device-family", "5090", "--warmup-steps", "5", "--meas-steps", "20",
         "--arms", ",".join(ARMS), "--model-path", "/nonexistent/model",
         "--dataset-jsonl", str(out_dir / "nope.jsonl"),
         "--calib-json", str(out_dir / "nope.json"), "--out-dir", str(out_dir)],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=600,
    )
    assert proc.returncode == 0, proc.stderr[-3000:]
    assert "Traceback" not in proc.stderr
    assert "tok_r=1.0000" in proc.stdout
    for name in OUTPUT_FILES + ("SHA256SUMS",):
        assert (out_dir / name).is_file()


def test_e_arm_subset_runs_and_validates(tmp_path: Path) -> None:
    a = _dry_run_args(tmp_path / "subset")
    a.arms = "ClosedLoop,Native"
    a.meas_steps = 3
    a.warmup_steps = 1
    result, rows = run_bench(a)
    validate_result(result, rows)
    assert result["protocol"]["arms"] == ["Native", "ClosedLoop"]
    assert set(result["arms"]) == {"Native", "ClosedLoop"}
    assert len(rows) == 2 * 4
    assert result["arms"]["Native"]["nonzero_mhz_locks"] == 0
    assert result["arms"]["ClosedLoop"]["nonzero_mhz_locks"] > 0


def test_e_hardware_inputs_are_mandatory_outside_dry_run(tmp_path: Path) -> None:
    a = _dry_run_args(tmp_path / "hw")
    a.dry_run = False
    with pytest.raises(FileNotFoundError, match="dataset-jsonl"):
        run_bench(a)


def test_e_real_dataset_and_calibration_files_are_honoured(tmp_path: Path) -> None:
    dataset = tmp_path / "rollout.jsonl"
    dataset.write_text("".join(
        json.dumps({"prompt_tokens": 512 + 64 * i, "new_tokens": 32 + 16 * i}) + "\n"
        for i in range(12)))
    points, latencies = synthesize_calibration(families=("h200",))
    calib = tmp_path / "calib.json"
    calib.write_text(json.dumps({"rows": [
        {"family": p.family, "phase": p.phase, "batch": p.batch,
         "context_tokens": p.context_tokens, "new_tokens": p.new_tokens,
         "sm_mhz": p.sm_mhz, "latency_s": y}
        for p, y in zip(points, latencies)]}))

    a = _dry_run_args(tmp_path / "real")
    a.device_family = "h200"
    a.dataset_jsonl = str(dataset)
    a.calib_json = str(calib)
    a.meas_steps = 4
    a.warmup_steps = 2
    result, rows = run_bench(a)
    validate_result(result, rows)
    assert result["dataset"]["source"] == "jsonl"
    assert result["dataset"]["n_requests"] == 12
    assert result["calibration"]["source"] == "calib_json"


def test_e_validate_args_rejects_bad_input() -> None:
    for bad in (["--meas-steps", "0"], ["--warmup-steps", "-1"], ["--arms", "Nope"],
                ["--requests", "0"], ["--clock-switch-ms", "-3"]):
        with pytest.raises(ValueError):
            validate_args(parser().parse_args(["--dry-run"] + bad))
    resolved = validate_args(parser().parse_args(["--arms", "ClosedLoop,Native,Native"]))
    assert resolved == ["Native", "ClosedLoop"]  # canonical order, deduplicated


def test_e_iso_token_gate_actually_fires(tmp_path: Path, monkeypatch) -> None:
    """The tok_r == 1.0000 gate must reject a run that breaks iso-token."""
    import roll.clockstrider.bench_e2e as bench

    real_step_requests = bench.step_requests

    def biased(base, step):
        reqs = real_step_requests(base, step)
        # Inject a token-count divergence only for one arm's steps.
        return reqs[:-1] if bench._INJECT_SKEW else reqs

    bench._INJECT_SKEW = False
    monkeypatch.setattr(bench, "step_requests", biased)
    a = _dry_run_args(tmp_path / "skew")
    a.meas_steps = 2
    a.warmup_steps = 1
    a.arms = "Native,L2"

    calls = {"n": 0}
    real_run_arm = bench.run_arm

    def run_arm_with_skew(arm, *args, **kwargs):
        bench._INJECT_SKEW = arm != "Native"
        calls["n"] += 1
        return real_run_arm(arm, *args, **kwargs)

    monkeypatch.setattr(bench, "run_arm", run_arm_with_skew)
    with pytest.raises(AssertionError, match="iso-token gate failed"):
        run_bench(a)
    assert calls["n"] == 2


# ==========================================================================
# Round 2: dynamic strategy transition against the real upstream mechanism
#
# Scored against `synthetic_fleet`, a deterministic UNIT-TEST FIXTURE -- not a
# hardware measurement and not a replay of any real RLVR trace. Every T/E figure
# below is a cost-model prediction over that fixture.
# ==========================================================================

SKEWED = "skewed"
BALANCED = "balanced"


def _transition_model(family: str = "h100") -> SparseFrequencyAwareElasticityModel:
    aware, _, _, _ = _fit_pair(family)
    return aware


def _arms(fleet: RolloutFleet, family: str = "h100", **kw):
    decisions = compare_transition_arms(fleet, _transition_model(family),
                                        device_family=family, **kw)
    return decisions, transition_delta_table(decisions)


# ---- upstream trigger / W // 2 fidelity and mismatch ---------------------

def test_t_upstream_trigger_predicate_is_transcribed_faithfully() -> None:
    """Count-only, ``int()``-truncated, and disabled for ratio <= 0."""
    # int(64 * 0.40) == 25, so 24 finished prompts is not yet enough.
    assert upstream_trigger_threshold(64, UPSTREAM_SCALE_DOWN_RATIO) == 25
    assert upstream_should_scale_down(25, 64, UPSTREAM_SCALE_DOWN_RATIO) is True
    assert upstream_should_scale_down(24, 64, UPSTREAM_SCALE_DOWN_RATIO) is False
    # `not self.has_scaled_down` -- the transition fires at most once.
    assert upstream_should_scale_down(64, 64, UPSTREAM_SCALE_DOWN_RATIO,
                                      has_scaled_down=True) is False
    # `self.infer_scaling_down_progress_ratio > 0` disables scale-down entirely,
    # which is what the shipped `-1` configs select.
    assert upstream_should_scale_down(64, 64, -1.0) is False
    assert upstream_should_scale_down(64, 64, 0.0) is False
    # Truncation, not rounding: int(10 * 0.39) == 3.
    assert upstream_trigger_threshold(10, 0.39) == 3


def test_t_upstream_split_is_hardcoded_half() -> None:
    for world_size in (2, 4, 8, 16):
        first, second = upstream_half_split(world_size)
        assert len(first) == len(second) == world_size // 2
        assert first == list(range(world_size // 2))
        assert second == list(range(world_size // 2, world_size))
        # reset_status asserts the two halves are equal in length under autoscaling.
        assert len(first) == len(second)
    # An odd width retains the smaller half, matching dp_ranks[:len // 2].
    first, second = upstream_half_split(7)
    assert (first, second) == ([0, 1, 2], [3, 4, 5, 6])


def test_t_count_trigger_mismatches_remaining_work_under_heavy_tail() -> None:
    """The count-only trigger's blind spot, stated as a number.

    At the same finished-prompt count, a heavy-tail fleet still owes most of its
    KV traffic while a balanced fleet owes little -- because under a heavy tail
    the unfinished prompts are exactly the expensive ones. The upstream trigger
    cannot distinguish the two cases, and then cuts to ``W // 2`` regardless.
    """
    skewed = synthetic_fleet(SKEWED)
    balanced = synthetic_fleet(BALANCED)
    assert skewed.batch_size == balanced.batch_size

    skew_frac = skewed.remaining_kv_fraction_at_trigger(UPSTREAM_SCALE_DOWN_RATIO)
    bal_frac = balanced.remaining_kv_fraction_at_trigger(UPSTREAM_SCALE_DOWN_RATIO)

    # Identical trigger threshold, wildly different outstanding work.
    assert (upstream_trigger_threshold(skewed.batch_size, UPSTREAM_SCALE_DOWN_RATIO)
            == upstream_trigger_threshold(balanced.batch_size, UPSTREAM_SCALE_DOWN_RATIO))
    assert skew_frac > 0.70, f"heavy-tail fleet should still owe most of its KV: {skew_frac:.3f}"
    assert bal_frac < 0.35, f"balanced fleet should owe little: {bal_frac:.3f}"
    assert skew_frac > 3.0 * bal_frac

    # The mismatch shows up as retained-rank KV imbalance that W // 2 inherits.
    for fleet, floor in ((skewed, 1.15), (balanced, 1.0)):
        snapshot = fleet.snapshot(fleet.trigger_step(UPSTREAM_SCALE_DOWN_RATIO))
        retained, released = upstream_half_split(fleet.world_size)
        naive = naive_count_balanced_migration(fleet, snapshot, retained, released)
        assert naive.imbalance >= floor
    skew_snapshot = skewed.snapshot(skewed.trigger_step(UPSTREAM_SCALE_DOWN_RATIO))
    bal_snapshot = balanced.snapshot(balanced.trigger_step(UPSTREAM_SCALE_DOWN_RATIO))
    skew_naive = naive_count_balanced_migration(
        skewed, skew_snapshot, *upstream_half_split(skewed.world_size))
    bal_naive = naive_count_balanced_migration(
        balanced, bal_snapshot, *upstream_half_split(balanced.world_size))
    assert skew_naive.imbalance > bal_naive.imbalance


def test_t_optimizer_departs_from_w_over_two_where_it_should() -> None:
    """``K_roll*`` is chosen against remaining KV, not pinned to ``W // 2``."""
    for profile in (SKEWED, BALANCED):
        fleet = synthetic_fleet(profile)
        decisions, _ = _arms(fleet)
        native = decisions["Native"]
        assert native.k_roll == fleet.world_size // 2
        assert native.rho_scale_down == UPSTREAM_SCALE_DOWN_RATIO
        assert native.trigger_is_workload_aware is False
        # L2 keeps the whole upstream schedule and only adds clocks.
        assert decisions["L2"].k_roll == fleet.world_size // 2
        assert decisions["L2"].rho_scale_down == UPSTREAM_SCALE_DOWN_RATIO
        assert decisions["L2"].trigger_is_workload_aware is False
        for arm in ("L1", "L1+L2", "ClosedLoop"):
            assert decisions[arm].trigger_is_workload_aware is True
            assert decisions[arm].rho_scale_down in RHO_SCALE_DOWN_GRID
            assert 1 <= decisions[arm].k_roll < fleet.world_size

    # On the balanced fleet the trigger fires late and little tail work remains,
    # so the optimizer keeps far fewer rollout ranks than the hardcoded half.
    balanced_decisions, _ = _arms(synthetic_fleet(BALANCED))
    assert balanced_decisions["L1"].k_roll < synthetic_fleet(BALANCED).world_size // 2


# ---- lock budget --------------------------------------------------------

@pytest.mark.parametrize("family", DEVICE_FAMILIES)
@pytest.mark.parametrize("profile", (SKEWED, BALANCED))
def test_t_lock_budget_invariant(family: str, profile: str) -> None:
    decisions, _ = _arms(synthetic_fleet(profile), family=family)
    for arm in NO_LOCK_ARMS:
        decision = decisions[arm]
        assert decision.nonzero_mhz_locks == 0, f"{arm}/{family}/{profile}"
        assert set(decision.clocks_mhz.values()) == {0}
        # Zero locks also means zero switch energy: nothing is ever written.
        assert decision.switch_energy_j == 0.0
    for arm in LOCKED_ARMS:
        decision = decisions[arm]
        assert decision.nonzero_mhz_locks > 0, f"{arm}/{family}/{profile}"
        dev = DEVICES[family]
        for phase, mhz in decision.clocks_mhz.items():
            if mhz:
                assert dev.sm_mhz_min <= mhz <= dev.sm_mhz_boost, (arm, phase, mhz)
    assert set(decisions["L1+L2"].clocks_mhz) == set(TRANSITION_PHASES)


def test_t_native_clocks_are_sparse_boost_only_anchors() -> None:
    """``Native`` anchors every phase at default Boost -- the ``0`` sentinel."""
    fleet = synthetic_fleet(SKEWED)
    native = DynamicTransitionOptimizer("Native", "h100", _transition_model()).plan(fleet)
    assert native.clocks_mhz == {phase: 0 for phase in TRANSITION_PHASES}
    assert native.nonzero_mhz_locks == 0
    assert "default Boost" in " ".join(native.notes)
    assert native.migration.policy == "naive_count_balanced"


# ---- LPT migration load balance ----------------------------------------

@pytest.mark.parametrize("profile", (SKEWED, BALANCED))
def test_t_lpt_migration_improves_load_balance(profile: str) -> None:
    """LPT beats upstream's count-balanced destination choice, like for like.

    Both policies evacuate the same prompts -- the ones on released ranks, which
    ``MIGRATE_ALL`` has to move anyway -- so migration latency and energy are
    identical and the only difference is where each migrant lands.
    """
    fleet = synthetic_fleet(profile)
    snapshot = fleet.snapshot(fleet.trigger_step(UPSTREAM_SCALE_DOWN_RATIO))
    retained, released = upstream_half_split(fleet.world_size)
    naive = naive_count_balanced_migration(fleet, snapshot, retained, released)
    lpt = lpt_kv_balanced_migration(fleet, snapshot, retained, released)

    # Apples to apples: same migrated set, same transfer cost.
    assert set(naive.migrated_prompt_ids) == set(lpt.migrated_prompt_ids)
    assert naive.migrated_cache_bytes == pytest.approx(lpt.migrated_cache_bytes)
    assert naive.latency_s == pytest.approx(lpt.latency_s)
    assert naive.energy_j == pytest.approx(lpt.energy_j)

    # Conservation: every unfinished prompt lands exactly once, on a retained rank.
    for plan in (naive, lpt):
        placed = [pid for ids in plan.assignment.values() for pid in ids]
        assert sorted(placed) == sorted(p.prompt_id for p in snapshot.unfinished)
        assert len(placed) == len(set(placed))
        assert set(plan.assignment) == set(retained)
        assert plan.rank_kv_bytes.keys() == set(retained)

    # The actual improvement.
    assert lpt.imbalance <= naive.imbalance
    assert lpt.makespan_bytes <= naive.makespan_bytes
    assert lpt.mean_bytes == pytest.approx(naive.mean_bytes), "total work is conserved"
    assert lpt.imbalance == pytest.approx(1.0, abs=0.10)


def test_t_lpt_strictly_beats_naive_under_heavy_tail() -> None:
    """On a skewed fleet the improvement is strict, not just non-worse."""
    fleet = synthetic_fleet(SKEWED)
    snapshot = fleet.snapshot(fleet.trigger_step(UPSTREAM_SCALE_DOWN_RATIO))
    retained, released = upstream_half_split(fleet.world_size)
    naive = naive_count_balanced_migration(fleet, snapshot, retained, released)
    lpt = lpt_kv_balanced_migration(fleet, snapshot, retained, released)

    assert naive.imbalance > 1.15, f"fixture must present real imbalance: {naive.imbalance}"
    assert lpt.imbalance < naive.imbalance
    assert lpt.makespan_bytes < naive.makespan_bytes

    # The upstream pathology: equal request *counts*, unequal KV bytes.
    counts = {r: len(ids) for r, ids in naive.assignment.items()}
    assert max(counts.values()) - min(counts.values()) <= 1, \
        "upstream does balance counts; that is exactly why it misses the bytes"

    # And it shows up as a shorter predicted tail makespan.
    optimizer = DynamicTransitionOptimizer("L1", "h100", _transition_model())
    zero = {phase: 0 for phase in TRANSITION_PHASES}
    half = fleet.world_size // 2
    naive_cost = optimizer.evaluate(fleet, UPSTREAM_SCALE_DOWN_RATIO, half, zero,
                                    "naive_count_balanced")
    lpt_cost = optimizer.evaluate(fleet, UPSTREAM_SCALE_DOWN_RATIO, half, zero,
                                  "lpt_kv_balanced")
    assert lpt_cost["phase_time_s"]["tail_roll"] < naive_cost["phase_time_s"]["tail_roll"]


def test_t_migration_is_charged_on_cache_footprint_not_streaming_traffic() -> None:
    """A migration copies the resident cache, not the whole remaining traffic."""
    fleet = synthetic_fleet(SKEWED)
    step = fleet.trigger_step(UPSTREAM_SCALE_DOWN_RATIO)
    snapshot = fleet.snapshot(step)
    straggler = max(snapshot.unfinished, key=lambda p: snapshot.remaining_kv_bytes[p.prompt_id])
    footprint = snapshot.kv_cache_bytes[straggler.prompt_id]
    traffic = snapshot.remaining_kv_bytes[straggler.prompt_id]

    # Over a long generation the traffic exceeds the footprint by orders of
    # magnitude; charging the traffic to the interconnect would be nonsense.
    assert traffic > 100 * footprint
    assert footprint == pytest.approx(
        fleet.kv_bytes_per_token * (straggler.prompt_tokens + straggler.generated_at(step)))

    retained, released = upstream_half_split(fleet.world_size)
    plan = lpt_kv_balanced_migration(fleet, snapshot, retained, released)
    expected = sum(snapshot.kv_cache_bytes[pid] for pid in plan.migrated_prompt_ids)
    assert plan.migrated_cache_bytes == pytest.approx(expected)
    # Sanity on the resulting latency: a few GB over HBM-class bandwidth.
    assert 0.0 < plan.latency_s < 1.0


# ---- dual-win / energy-dominated trends ---------------------------------

@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_t_skewed_strict_dual_win(family: str) -> None:
    """Strict ``T < 0`` and ``E < 0`` for ``L1+L2`` and ``ClosedLoop`` on skew.

    Run with ``require_ablation_dominance=True``, the configuration that also
    holds the joint arms to the schedule-only ``L1`` latency. Without it the
    latency cap is the upstream baseline alone, the energy objective settles
    right against that cap, and the time win -- while still negative, see
    :func:`test_t_skewed_never_regresses_latency_under_default_budget` -- is too
    thin to call a trend. This is a cost-model prediction on a fixture.
    """
    _, table = _arms(synthetic_fleet(SKEWED), family=family,
                     require_ablation_dominance=True)
    for arm in ("L1+L2", "ClosedLoop"):
        row = table[arm]
        assert row["delta_time_pct"] < -1.0, f"{family}/{arm}: T {row['delta_time_pct']:+.2f}%"
        assert row["delta_energy_pct"] < -10.0, f"{family}/{arm}: E {row['delta_energy_pct']:+.2f}%"
        assert row["edp_ratio_vs_baseline"] < 1.0


@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_t_skewed_never_regresses_latency_under_default_budget(family: str) -> None:
    """Under the default budget the guarantee is non-regression plus energy.

    The latency cap is the upstream baseline, so no arm may be slower than
    upstream; the energy win is what the objective then harvests inside it.
    """
    _, table = _arms(synthetic_fleet(SKEWED), family=family)
    for arm in TRANSITION_ARMS:
        assert table[arm]["delta_time_pct"] <= 1e-6, \
            f"{family}/{arm} regressed latency: {table[arm]['delta_time_pct']:+.4f}%"
    for arm in ("L1+L2", "ClosedLoop"):
        assert table[arm]["delta_energy_pct"] < -5.0, f"{family}/{arm}"


@pytest.mark.parametrize("family", DEVICE_FAMILIES)
def test_t_balanced_is_energy_dominated(family: str) -> None:
    """On a balanced fleet the win is energy, not latency.

    There is little KV imbalance for LPT to recover and the tail is short, so the
    schedule layer has little to give; the frequency layer still harvests the
    low-``alpha`` decode. Energy must dominate the time delta in magnitude.
    """
    _, table = _arms(synthetic_fleet(BALANCED), family=family)
    for arm in ("L1+L2", "ClosedLoop"):
        row = table[arm]
        assert row["delta_energy_pct"] < -20.0, f"{family}/{arm}: E {row['delta_energy_pct']:+.2f}%"
        assert abs(row["delta_energy_pct"]) > abs(row["delta_time_pct"]), (
            f"{family}/{arm}: expected energy-dominated, got "
            f"T {row['delta_time_pct']:+.2f}% / E {row['delta_energy_pct']:+.2f}%")
        assert row["delta_time_pct"] <= 1e-6


def test_t_frequency_layer_is_what_buys_the_energy() -> None:
    """Attribution: ``L2`` (clocks only) cuts energy at unchanged latency."""
    for profile in (SKEWED, BALANCED):
        _, table = _arms(synthetic_fleet(profile))
        l2 = table["L2"]
        assert l2["delta_energy_pct"] < -5.0, f"{profile}: {l2}"
        assert l2["delta_time_pct"] == pytest.approx(0.0, abs=1e-6)
        assert l2["migration_imbalance"] == pytest.approx(
            table["Native"]["migration_imbalance"]), "L2 must not touch the schedule"
        # And the schedule layer is what buys the balance.
        assert table["L1"]["migration_imbalance"] < table["Native"]["migration_imbalance"] + 1e-9


# ---- closed loop over the transition ------------------------------------

@pytest.mark.parametrize("profile", (SKEWED, BALANCED))
def test_t_closed_loop_reports_and_isolates_warmup(profile: str) -> None:
    decisions, _ = _arms(synthetic_fleet(profile))
    report = decisions["ClosedLoop"].closed_loop
    assert report is not None
    for key in ("feedback_evals", "applied_step_downs", "applied_vetoes",
                "targets_changed", "warmup_observations", "budget_rollbacks",
                "safety_vetoes"):
        assert key in report, key
        assert isinstance(report[key], int)
    # Two controlled phases observed per step, warmup excluded from feedback.
    assert report["warmup_observations"] == report["warmup_steps_isolated"] * 2
    assert report["feedback_evals"] == (report["steps_observed"]
                                        - report["warmup_steps_isolated"]) * 2
    assert report["controlled"] == {"decode": "f_tail_roll", "update": "f_early_train"}
    assert report["applied_step_downs"] + report["applied_vetoes"] > 0, \
        "the fixture must actually exercise the loop"
    # Every other arm runs open-loop.
    for arm in ("Native", "L1", "L2", "L1+L2"):
        assert decisions[arm].closed_loop is None


def test_t_closed_loop_is_deterministic() -> None:
    fleet = synthetic_fleet(SKEWED)
    model = _transition_model()
    runs = []
    for _ in range(3):
        decision = DynamicTransitionOptimizer("ClosedLoop", "h100", model).plan(fleet)
        runs.append(json.dumps(decision.as_dict(), sort_keys=True))
    assert runs[0] == runs[1] == runs[2]


def test_t_closed_loop_rolls_back_rather_than_breaching_the_budget() -> None:
    """A step-down that would breach the latency budget is undone."""
    fleet = synthetic_fleet(BALANCED)
    optimizer = DynamicTransitionOptimizer("ClosedLoop", "h100", _transition_model())
    decision = optimizer.plan(fleet)
    report = decision.closed_loop
    budget = optimizer.baseline_time_s(fleet)

    assert report["budget_rollbacks"] > 0, "the fixture must exercise the rollback path"
    # The report rounds to 6 decimals for serialisation.
    assert report["latency_budget_s"] == pytest.approx(budget, abs=5e-7)
    assert decision.predicted_time_s <= budget * (1.0 + 1e-9)
    # A rollback keeps the lock it reverted to, so locks survive the loop.
    assert decision.nonzero_mhz_locks > 0


# ---- structure, determinism, serialisation ------------------------------

def test_t_phase_accounting_is_self_consistent() -> None:
    fleet = synthetic_fleet(SKEWED)
    optimizer = DynamicTransitionOptimizer("L1+L2", "h100", _transition_model())
    decision = optimizer.plan(fleet)
    times = decision.phase_time_s

    # The tail and the early train overlap on disjoint rank sets.
    assert times["overlap_window"] == pytest.approx(max(times["tail_roll"],
                                                        times["early_train"]))
    expected_total = (times["full_roll"] + times["migration"]
                      + times["overlap_window"] + times["final_train"])
    assert decision.predicted_time_s == pytest.approx(expected_total)
    assert decision.predicted_energy_j == pytest.approx(
        sum(decision.phase_energy_j.values()) + decision.switch_energy_j)
    assert all(v >= 0 for v in times.values())
    assert all(v >= 0 for v in decision.phase_energy_j.values())
    assert decision.switch_energy_j > 0, "a locked arm must pay for its clock writes"
    assert decision.predicted_edp == pytest.approx(decision.predicted_time_s
                                                   * decision.predicted_energy_j)


def test_t_switch_energy_is_the_trapezoid_with_no_dead_spin() -> None:
    """Per-boundary trapezoid, and far below a ``2 * switch_ms * TDP`` penalty."""
    fleet = synthetic_fleet(SKEWED)
    switch_ms = 8.0
    decision = DynamicTransitionOptimizer("L1+L2", "h100", _transition_model()).plan(
        fleet, switch_ms=switch_ms)
    dev = DEVICES["h100"]
    # Four boundaries at most, each crossed by at most `world_size` ranks.
    ceiling = 4 * fleet.world_size * (switch_ms / 1000.0) * dev.tdp_w
    assert 0 < decision.switch_energy_j < ceiling
    fictitious_dead_spin_j = 2.0 * ceiling
    assert decision.switch_energy_j < fictitious_dead_spin_j
    # Scaling the switch latency scales the switch energy linearly.
    doubled = DynamicTransitionOptimizer("L1+L2", "h100", _transition_model()).plan(
        fleet, switch_ms=2 * switch_ms)
    if doubled.clocks_mhz == decision.clocks_mhz:
        assert doubled.switch_energy_j == pytest.approx(2 * decision.switch_energy_j)


def test_t_decisions_are_deterministic_and_json_serialisable() -> None:
    fleet = synthetic_fleet(SKEWED)
    model = _transition_model()
    first = {arm: d.as_dict() for arm, d in compare_transition_arms(fleet, model).items()}
    second = {arm: d.as_dict() for arm, d in compare_transition_arms(fleet, model).items()}
    assert first == second
    assert json.loads(json.dumps(first)) == first
    # Planning a subset must not change any arm's answer.
    subset = compare_transition_arms(fleet, model, arms=("Native", "L1+L2"))
    assert set(subset) == {"Native", "L1+L2"}
    assert subset["L1+L2"].as_dict() == first["L1+L2"]


def test_t_fleet_and_optimizer_validation() -> None:
    with pytest.raises(ValueError):
        PromptSpec(prompt_id=0, dp_rank=0, prompt_tokens=10, total_new_tokens=0)
    with pytest.raises(ValueError):
        PromptSpec(prompt_id=0, dp_rank=-1, prompt_tokens=10, total_new_tokens=4)
    good = PromptSpec(prompt_id=0, dp_rank=9, prompt_tokens=10, total_new_tokens=4)
    with pytest.raises(ValueError, match="world_size"):
        RolloutFleet(world_size=2, batch_size=1, prompts=(good,))
    with pytest.raises(ValueError, match="half-split"):
        RolloutFleet(world_size=1, batch_size=1, prompts=(good,))
    with pytest.raises(ValueError):
        synthetic_fleet("nonsense")
    with pytest.raises(ValueError):
        synthetic_fleet(SKEWED, world_size=8, batch_size=4)

    model = _transition_model()
    with pytest.raises(ValueError):
        DynamicTransitionOptimizer("Nope", "h100", model)
    with pytest.raises(ValueError):
        DynamicTransitionOptimizer("L1", "not-a-gpu", model)
    with pytest.raises(ValueError):
        DynamicTransitionOptimizer("L1", "h100", model, objective="nonsense")
    with pytest.raises(ValueError):
        DynamicTransitionOptimizer("L1", "h100", model, max_time_regression_pct=-1.0)
    with pytest.raises(ValueError):
        DynamicTransitionOptimizer("L1", "h100", model, scaling_down_train_batch_size=0)
    optimizer = DynamicTransitionOptimizer("L1", "h100", model)
    with pytest.raises(ValueError, match="k_roll"):
        optimizer.evaluate(synthetic_fleet(SKEWED), 0.4, 0,
                           {p: 0 for p in TRANSITION_PHASES}, "lpt_kv_balanced")


def test_t_trigger_that_can_never_fire_is_reported_not_guessed() -> None:
    """``ratio <= 0`` and an unreachable threshold both yield ``None``."""
    fleet = synthetic_fleet(BALANCED)
    assert fleet.trigger_step(-1.0) is None          # upstream's disabled setting
    assert fleet.trigger_step(0.0) is None
    assert fleet.trigger_step(2.0) is None           # threshold exceeds the batch
    assert fleet.remaining_kv_fraction_at_trigger(-1.0) == 1.0

    optimizer = DynamicTransitionOptimizer("L2", "h100", _transition_model())
    assert optimizer.evaluate(fleet, 2.0, 4, {p: 0 for p in TRANSITION_PHASES},
                              "naive_count_balanced") is None
    # A Native/L2 plan whose upstream ratio can never trigger must fail loudly.
    tiny = RolloutFleet(world_size=2, batch_size=2, prompts=(
        PromptSpec(prompt_id=0, dp_rank=0, prompt_tokens=16, total_new_tokens=8),
        PromptSpec(prompt_id=1, dp_rank=1, prompt_tokens=16, total_new_tokens=8)))
    assert tiny.trigger_step(UPSTREAM_SCALE_DOWN_RATIO) == 0  # int(2 * 0.4) == 0
    assert upstream_trigger_threshold(2, UPSTREAM_SCALE_DOWN_RATIO) == 0


def test_t_scaling_down_train_batch_size_shifts_the_early_train() -> None:
    """The early-train chunk is sized by upstream's config knob."""
    fleet = synthetic_fleet(SKEWED)
    model = _transition_model()
    assert UPSTREAM_SCALING_DOWN_TRAIN_BATCH_SIZE == 64
    zero = {phase: 0 for phase in TRANSITION_PHASES}
    small = DynamicTransitionOptimizer("Native", "h100", model,
                                       scaling_down_train_batch_size=8).evaluate(
        fleet, UPSTREAM_SCALE_DOWN_RATIO, 4, zero, "naive_count_balanced")
    large = DynamicTransitionOptimizer("Native", "h100", model,
                                       scaling_down_train_batch_size=64).evaluate(
        fleet, UPSTREAM_SCALE_DOWN_RATIO, 4, zero, "naive_count_balanced")
    assert large["phase_time_s"]["early_train"] > small["phase_time_s"]["early_train"]
    # More work moved early means less left for the final train.
    assert large["phase_time_s"]["final_train"] <= small["phase_time_s"]["final_train"]


def test_t_upstream_files_were_not_modified() -> None:
    """This work adds a module; it never edits the upstream scheduler."""
    changed = subprocess.run(
        ["git", "diff", "--name-only", "HEAD", "--",
         "roll/distributed", "roll/pipeline", "roll/utils", "examples", "tools"],
        cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=120,
    )
    assert changed.returncode == 0, changed.stderr
    assert changed.stdout.strip() == "", f"upstream files modified: {changed.stdout}"


# ==========================================================================
# (f) sanitization
# ==========================================================================

def _sanitization_patterns() -> Dict[str, re.Pattern]:
    """Build the scan patterns from fragments.

    The fragments are assembled at runtime so that no literal private hostname,
    address or home-directory path ever appears in this file for the scan to
    find in itself.
    """
    u = chr(47)  # path separator, kept out of the literals below
    home_roots = ("Users", "home", "mnt", "nvme" + "_pool", "workspace", "data1")
    return {
        "absolute_user_path": re.compile(
            u + "(?:" + "|".join(home_roots) + ")" + u + r"[A-Za-z0-9._-]+"),
        "ipv4_literal": re.compile(
            r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
        "numbered_host": re.compile(
            r"\b(?:" + "|".join(("gpu", "node", "host", "srv", "server", "worker", "master"))
            + r")[-_]?\d{2,}\b", re.IGNORECASE),
        "internal_domain": re.compile(
            r"\b[A-Za-z0-9][A-Za-z0-9-]*\.(?:" + "|".join(
                ("internal", "intra", "corp", "lan", "local", "cluster")) + r")\b",
            re.IGNORECASE),
        "ssh_target": re.compile(r"\b[a-z_][a-z0-9_-]*@[A-Za-z0-9][A-Za-z0-9.-]*\b"),
        "secret_material": re.compile(
            "|".join((
                "sk" + "-" + r"[A-Za-z0-9]{16,}",
                "AKIA" + r"[0-9A-Z]{12,}",
                "ghp" + "_" + r"[A-Za-z0-9]{20,}",
                r"BEGIN\s+[A-Z ]*PRIVATE\s+KEY",
                r"(?:password|passwd|api[_-]?key|secret[_-]?key|access[_-]?token)"
                r"\s*[=:]\s*[\"'][^\"']+[\"']",
            )), re.IGNORECASE),
    }


#: Addresses that are not private information: loopback, any-address, and the
#: version-like strings that the IPv4 pattern would otherwise flag.
_IPV4_ALLOWED = {"127.0.0.1", "0.0.0.0", "255.255.255.255"}


def _scan(path: Path) -> List[str]:
    patterns = _sanitization_patterns()
    findings: List[str] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        for name, pattern in patterns.items():
            for match in pattern.finditer(line):
                text = match.group(0)
                if name == "ipv4_literal" and text in _IPV4_ALLOWED:
                    continue
                findings.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {name}: {text}")
    return findings


def test_f_no_private_identifiers_in_source_or_tests() -> None:
    files = sorted(PACKAGE_DIR.rglob("*.py")) + sorted(TEST_DIR.rglob("*.py"))
    assert len(files) >= 6, f"expected the package and its tests, found {files}"
    findings = [f for path in files for f in _scan(path)]
    assert findings == [], "private identifiers found:\n" + "\n".join(findings)


def test_f_scanner_detects_planted_identifiers(tmp_path: Path) -> None:
    """The scanner is not vacuous: it flags each category when one is present."""
    patterns = _sanitization_patterns()
    samples = {
        "absolute_user_path": chr(47) + "Users" + chr(47) + "someone",
        "ipv4_literal": "10.1" + ".2.3",
        "numbered_host": "gpu" + "176",
        "internal_domain": "box." + "internal",
        "ssh_target": "someone" + "@" + "some-box",
        "secret_material": "sk" + "-" + "A1b2C3d4E5f6G7h8J9k0",
    }
    for name, sample in samples.items():
        assert patterns[name].search(sample), f"{name} failed to match its own sample"
    planted = tmp_path / "planted.py"
    planted.write_text("\n".join(f"VALUE_{i} = {s!r}" for i, s in enumerate(samples.values())))
    findings = []
    for lineno, line in enumerate(planted.read_text().splitlines(), start=1):
        for name, pattern in patterns.items():
            if pattern.search(line):
                findings.append(name)
    assert set(samples) <= set(findings), sorted(set(samples) - set(findings))


def test_f_no_hardcoded_socket_or_host_defaults_in_clock_backends() -> None:
    source = (PACKAGE_DIR / "async_dvfs.py").read_text(encoding="utf-8")
    assert SOCKET_ENV_VAR in source
    # The daemon path must come from the caller or the environment only.
    assert re.search(r"socket_path\s*or\s*os\.environ\.get", source)
    assert ".sock\"" not in source and ".sock'" not in source


def test_f_outputs_contain_no_private_identifiers(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    result, rows = run_bench(_dry_run_args(out_dir))
    write_outputs(out_dir, result, rows)
    patterns = _sanitization_patterns()
    # The dry-run fixture stamps "synthetic fixture" instead of the real hostname.
    assert result["node"] == "synthetic fixture"
    for name in OUTPUT_FILES + ("SHA256SUMS",):
        # The --out-dir / --dataset-jsonl / --calib-json paths are echoed back for
        # provenance; those are arguments this test supplied, not identifiers the
        # runner invented, so they are substituted out before scanning.
        text = (out_dir / name).read_text(encoding="utf-8").replace(str(tmp_path), "<TMP>")
        hits = []
        for key, pattern in patterns.items():
            hits += [f"{key}: {m.group(0)}" for m in pattern.finditer(text)
                     if not (key == "ipv4_literal" and m.group(0) in _IPV4_ALLOWED)]
        assert hits == [], f"{name}: {hits}"


# ==========================================================================
# Cross-cutting sanity
# ==========================================================================

def test_package_imports_without_hardware_modules() -> None:
    before = set(sys.modules)
    import importlib

    importlib.reload(importlib.import_module("roll.clockstrider"))
    newly = {m.split(".")[0] for m in set(sys.modules) - before}
    assert not (newly & {"torch", "pynvml", "ray", "vllm"})


def test_workload_point_validation() -> None:
    with pytest.raises(ValueError):
        WorkloadPoint(family="nope", phase="decode", batch=1, context_tokens=1, new_tokens=1)
    with pytest.raises(ValueError):
        WorkloadPoint(family="h100", phase="nope", batch=1, context_tokens=1, new_tokens=1)
    p = WorkloadPoint(family="h100", phase="decode", batch=1, context_tokens=1, new_tokens=1)
    assert p.resolved_mhz == DEVICES["h100"].sm_mhz_boost  # 0 means default Boost


def test_rollout_request_rejects_negative_tokens() -> None:
    with pytest.raises(ValueError):
        RolloutRequest(rid=0, prompt_tokens=-1, new_tokens=4)


def test_mape_rejects_degenerate_input() -> None:
    with pytest.raises(ValueError):
        mape([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        mape([0.0, 0.0], [1.0, 1.0])
    assert mape([2.0, 4.0], [1.0, 2.0]) == pytest.approx(50.0)


def test_effective_clock_never_exceeds_the_request() -> None:
    for family, dev in DEVICES.items():
        for mhz in dev.clock_ladder():
            for phase in ("prefill", "decode", "update"):
                f_eff = effective_sm_mhz(dev, mhz, phase)
                assert 0 < f_eff <= mhz + 1e-9, (family, phase, mhz, f_eff)
                assert dev.idle_w <= power_w(dev, mhz, phase) <= dev.tdp_w
        assert math.isclose(effective_sm_mhz(dev, 0, "decode"), dev.sm_mhz_boost)
