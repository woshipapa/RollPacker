"""Per-rank asynchronous SM-clock control for the ClockStrider co-design.

The critical path of an RLVR step cannot afford a synchronous clock write: an
NVML ``nvmlDeviceSetGpuLockedClocks`` round trip, or a daemon RPC, costs
single-digit to tens of milliseconds, and a naive implementation issues one at
every phase boundary of every rank.

``DeltaLatestAsyncClock`` removes that cost with three properties:

1. **Delta-only deduplication** -- a submit whose requested MHz already matches
   the desired state for every GPU it names is dropped outright; nothing reaches
   the backend.
2. **Latest-Wins single-slot overwrite** -- at most one pending request exists
   per rank. A burst of submits collapses into that slot (per-GPU latest wins),
   so N submits during one phase produce far fewer than N backend writes.
3. **Zero blocking wait on the critical path** -- ``submit`` never joins the
   worker thread. ``critical_path_block_ms`` is therefore exactly ``0.0``.
   Off-path synchronisation is done explicitly through ``drain()``, whose cost
   is accounted separately in ``offpath_wait_ms``.

Backends are pluggable: :class:`NvmlBackend` (real hardware),
:class:`UnixSocketDaemonBackend` (an unprivileged client talking to a clock
daemon over an AF_UNIX socket whose path comes from the caller or the
``CLOCKSTRIDER_CLOCK_SOCKET`` environment variable -- never hardcoded), and
:class:`DryRunBackend` (CPU-only, records every applied plan).

Transition energy
-----------------
``transition_energy_j`` integrates power *continuously* across the transition:
the GPU keeps executing work while the clock ramps, so the energy spent is the
trapezoid between the two operating points,
``switch_s * (P(f_from) + P(f_to)) / 2``. There is deliberately **no**
``2 * switch_ms * TDP`` dead-spin term: the hardware does not stall at full TDP
for two switch windows, and charging that penalty would fabricate a cost that
no counter measures.
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional

from roll.clockstrider.cost_model import DEVICES, DeviceSpec, power_w

__all__ = [
    "ClockBackend",
    "DryRunBackend",
    "NvmlBackend",
    "UnixSocketDaemonBackend",
    "ClockWrite",
    "DeltaLatestAsyncClock",
    "transition_energy_j",
    "SOCKET_ENV_VAR",
]

#: Environment variable holding the clock-daemon socket path. No default path is
#: baked into the source so that no site-specific location can leak into the repo.
SOCKET_ENV_VAR = "CLOCKSTRIDER_CLOCK_SOCKET"


@dataclass(frozen=True)
class ClockWrite:
    """One applied backend write."""

    seq: int
    plan: Dict[int, int]
    switch_ms: float
    monotonic_s: float


class ClockBackend:
    """Interface for a device-clock writer."""

    name = "abstract"

    def apply(self, plan: Mapping[int, int]) -> float:
        """Apply ``{gpu_index: mhz}`` (``0`` resets to default Boost).

        Returns the acknowledged switch latency in milliseconds.
        """
        raise NotImplementedError

    def reset(self) -> float:
        """Unlock every GPU this backend controls."""
        raise NotImplementedError

    def close(self) -> None:
        return None


class DryRunBackend(ClockBackend):
    """CPU-only backend. Records plans and simulates the write latency."""

    name = "dry_run"

    def __init__(self, switch_ms: float = 2.0, gpu_indices: Optional[List[int]] = None) -> None:
        if switch_ms < 0:
            raise ValueError("switch_ms must be non-negative")
        self.switch_ms = float(switch_ms)
        self.gpu_indices = list(gpu_indices) if gpu_indices is not None else []
        self.state: Dict[int, int] = {}
        self.writes: List[ClockWrite] = []
        self.resets = 0
        self._lock = threading.Lock()

    @property
    def applied_count(self) -> int:
        return len(self.writes)

    def apply(self, plan: Mapping[int, int]) -> float:
        t0 = time.perf_counter()
        if self.switch_ms:
            time.sleep(self.switch_ms / 1000.0)
        with self._lock:
            self.state.update({int(g): int(m) for g, m in plan.items()})
            self.writes.append(ClockWrite(seq=len(self.writes), plan=dict(plan),
                                          switch_ms=self.switch_ms,
                                          monotonic_s=time.monotonic()))
        return (time.perf_counter() - t0) * 1000.0

    def reset(self) -> float:
        with self._lock:
            self.resets += 1
            self.state = {int(g): 0 for g in self.state}
        return 0.0


class NvmlBackend(ClockBackend):
    """Real NVML backend. ``pynvml`` is imported lazily so CPU hosts stay clean."""

    name = "nvml"

    def __init__(self, gpu_indices: Optional[List[int]] = None) -> None:
        import pynvml as nv  # noqa: PLC0415 - lazy on purpose

        self.nv = nv
        nv.nvmlInit()
        try:
            count = nv.nvmlDeviceGetCount()
            self.gpu_indices = list(gpu_indices) if gpu_indices is not None else list(range(count))
            bad = [g for g in self.gpu_indices if not 0 <= g < count]
            if bad:
                raise ValueError(f"gpu indices {bad} outside the {count} visible devices")
            self.handles = {g: nv.nvmlDeviceGetHandleByIndex(g) for g in self.gpu_indices}
        except BaseException:
            nv.nvmlShutdown()
            raise

    def apply(self, plan: Mapping[int, int]) -> float:
        t0 = time.perf_counter()
        for g, mhz in plan.items():
            handle = self.handles[int(g)]
            if int(mhz) <= 0:
                self.nv.nvmlDeviceResetGpuLockedClocks(handle)
            else:
                self.nv.nvmlDeviceSetGpuLockedClocks(handle, int(mhz), int(mhz))
        return (time.perf_counter() - t0) * 1000.0

    def reset(self) -> float:
        t0 = time.perf_counter()
        for handle in self.handles.values():
            self.nv.nvmlDeviceResetGpuLockedClocks(handle)
        return (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        self.nv.nvmlShutdown()


class UnixSocketDaemonBackend(ClockBackend):
    """Client for a privileged clock daemon reachable over an AF_UNIX socket.

    The path must be supplied by the caller or via ``CLOCKSTRIDER_CLOCK_SOCKET``;
    there is no built-in path. Protocol is newline-delimited JSON:
    ``{"op": "set_clocks", "plan": {"0": 1500}}`` -> ``{"ok": true}``.
    """

    name = "unix_socket_daemon"

    def __init__(self, socket_path: Optional[str] = None, timeout_s: float = 5.0) -> None:
        path = socket_path or os.environ.get(SOCKET_ENV_VAR)
        if not path:
            raise ValueError(
                f"no clock-daemon socket path given; pass socket_path or set ${SOCKET_ENV_VAR}"
            )
        self.socket_path = str(path)
        self.timeout_s = float(timeout_s)

    def _rpc(self, payload: dict) -> dict:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
            sock.settimeout(self.timeout_s)
            sock.connect(self.socket_path)
            sock.sendall((json.dumps(payload) + "\n").encode())
            chunks: List[bytes] = []
            while not chunks or not chunks[-1].endswith(b"\n"):
                chunk = sock.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
        raw = b"".join(chunks).decode().strip()
        reply = json.loads(raw) if raw else {}
        if not reply.get("ok"):
            raise RuntimeError(f"clock daemon rejected {payload['op']}: {reply}")
        return reply

    def apply(self, plan: Mapping[int, int]) -> float:
        t0 = time.perf_counter()
        self._rpc({"op": "set_clocks", "plan": {str(int(g)): int(m) for g, m in plan.items()}})
        return (time.perf_counter() - t0) * 1000.0

    def reset(self) -> float:
        t0 = time.perf_counter()
        self._rpc({"op": "reset_all"})
        return (time.perf_counter() - t0) * 1000.0


def transition_energy_j(device_family: str, mhz_from: int, mhz_to: int, switch_ms: float,
                        phase: str = "decode") -> float:
    """Energy spent while the clock ramps, as a continuous trapezoid.

    The device keeps running the current phase through the transition, so the
    cost is ``switch_s * mean(P(f_from), P(f_to))`` -- bounded above by
    ``switch_s * max(P)``. No dead-spin penalty is added.
    """
    if switch_ms < 0:
        raise ValueError("switch_ms must be non-negative")
    dev: DeviceSpec = DEVICES[device_family]
    p0 = power_w(dev, mhz_from or dev.sm_mhz_boost, phase)
    p1 = power_w(dev, mhz_to or dev.sm_mhz_boost, phase)
    return (switch_ms / 1000.0) * 0.5 * (p0 + p1)


@dataclass
class ClockStats:
    submits: int = 0
    deduped_submits: int = 0
    coalesced_submits: int = 0
    applied_writes: int = 0
    critical_path_block_ms: float = 0.0
    offpath_wait_ms: float = 0.0
    backend_switch_ms_total: float = 0.0
    transition_energy_j: float = 0.0
    errors: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "submits": self.submits,
            "deduped_submits": self.deduped_submits,
            "coalesced_submits": self.coalesced_submits,
            "applied_writes": self.applied_writes,
            "critical_path_block_ms": round(self.critical_path_block_ms, 6),
            "offpath_wait_ms": round(self.offpath_wait_ms, 3),
            "backend_switch_ms_total": round(self.backend_switch_ms_total, 3),
            "transition_energy_j": round(self.transition_energy_j, 4),
            "errors": list(self.errors),
        }


class DeltaLatestAsyncClock:
    """Per-rank background clock writer: delta-only + Latest-Wins single slot.

    Usage on the critical path is ``submit(plan)`` only; it returns in constant
    time without touching the backend or joining the worker. Call ``drain()``
    from an off-path point (sleep / advantage computation / CPU prep) when the
    new clocks must be known to have landed.
    """

    def __init__(self, backend: ClockBackend, device_family: str = "h100",
                 phase_hint: str = "decode", start: bool = True) -> None:
        if device_family not in DEVICES:
            raise ValueError(f"unknown device family {device_family!r}")
        self.backend = backend
        self.device_family = device_family
        self.phase_hint = phase_hint
        self.stats = ClockStats()
        self._desired: Dict[int, int] = {}
        self._applied: Dict[int, int] = {}
        self._slot: Optional[Dict[int, int]] = None
        self._cv = threading.Condition()
        self._stop = False
        self._idle = threading.Event()
        self._idle.set()
        self._thread = threading.Thread(target=self._loop, name="clockstrider-dvfs", daemon=True)
        if start:
            self._thread.start()

    # ---- critical path -------------------------------------------------

    def submit(self, plan: Mapping[int, int]) -> float:
        """Request ``{gpu_index: mhz}``. Never blocks; always returns ``0.0`` ms.

        Returns the blocking wait this call imposed on the critical path, which
        is zero by construction. The return value exists so callers can sum it
        and assert the invariant.
        """
        normalised = {int(g): int(m) for g, m in plan.items()}
        with self._cv:
            self.stats.submits += 1
            delta = {g: m for g, m in normalised.items() if self._desired.get(g) != m}
            if not delta:
                # Delta-only dedup: desired state already matches, drop it.
                self.stats.deduped_submits += 1
                return 0.0
            self._desired.update(delta)
            if self._slot is not None:
                # Latest-Wins: overwrite the single pending slot per GPU.
                self.stats.coalesced_submits += 1
                self._slot.update(delta)
            else:
                self._slot = dict(delta)
            self._idle.clear()
            self._cv.notify()
        return 0.0

    @property
    def critical_path_block_ms(self) -> float:
        """Total blocking wait charged to the critical path. Invariant: ``0.0``."""
        return self.stats.critical_path_block_ms

    # ---- off path ------------------------------------------------------

    def drain(self, timeout_s: float = 10.0) -> float:
        """Wait off-path until the pending slot has been applied.

        Returns the wait in ms, accounted to ``offpath_wait_ms`` -- never to
        ``critical_path_block_ms``.
        """
        t0 = time.perf_counter()
        if not self._idle.wait(timeout=timeout_s):
            self.stats.errors.append(f"drain timed out after {timeout_s}s")
        waited = (time.perf_counter() - t0) * 1000.0
        self.stats.offpath_wait_ms += waited
        return waited

    def desired_targets(self) -> Dict[int, int]:
        with self._cv:
            return dict(self._desired)

    def applied_targets(self) -> Dict[int, int]:
        with self._cv:
            return dict(self._applied)

    def close(self, timeout_s: float = 10.0) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=timeout_s)
        self.backend.close()

    def __enter__(self) -> "DeltaLatestAsyncClock":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- worker --------------------------------------------------------

    def _loop(self) -> None:
        while True:
            with self._cv:
                while self._slot is None and not self._stop:
                    self._cv.wait()
                if self._slot is None and self._stop:
                    return
                batch, self._slot = self._slot, None
                previous = dict(self._applied)
            try:
                switch_ms = float(self.backend.apply(batch))
            except Exception as exc:  # keep the rank alive; surface in stats
                with self._cv:
                    self.stats.errors.append(f"{type(exc).__name__}: {exc}")
                    if self._slot is None:
                        self._idle.set()
                continue
            energy = 0.0
            for g, mhz in batch.items():
                energy += transition_energy_j(self.device_family, previous.get(g, 0), mhz,
                                              switch_ms, self.phase_hint)
            with self._cv:
                self._applied.update(batch)
                self.stats.applied_writes += 1
                self.stats.backend_switch_ms_total += switch_ms
                self.stats.transition_energy_j += energy
                if self._slot is None:
                    self._idle.set()
