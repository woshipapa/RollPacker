"""Recheck a proposed transition at a real completion event before dispatch."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TypeVar

from .admission import Decision, Observation, TailFeedback, revalidate
from .clocks import ARMS
from .contracts import BatchLedger, Move
from .meter import Window
from .model import Link, Score, choose, clock_search, cost, menu
from .prices import Prices
from .work import Layout, Migration, Projection, Request, project


Result = TypeVar("Result")
PHASES = ("full_roll", "tail_roll", "early_train", "final_train")
OFF = (0, 0, 0, 0)


@dataclass(frozen=True)
class State:
    """Causal snapshot. Include ready work only after full group completion."""

    active: tuple[Request, ...]
    finished: int
    eligible_flops: int
    unit_flops: Mapping[str, int]


@dataclass(frozen=True)
class Binding:
    """A proposed or admitted transition, separate from a transfer receipt."""

    arm: str
    score: Score
    frequency_corrections: int
    ready: bool = False

    def submit(self, window: Window, phase: str, layout: Layout) -> int:
        """Post on local phase entry. Call with release on the normal return path."""
        if window.lane.arm != self.arm or window.rank >= layout.world:
            raise ValueError("stale arm or rank")
        if phase == "release":
            return window.post(phase, 0)
        if phase != "full_roll" and not self.ready:
            raise RuntimeError("phase entered before placement admission")
        rank = window.rank
        p = self.score.schedule
        f = self.score.mhz[PHASES.index(phase)]
        if phase == "tail_roll" and (rank >= p.keep * layout.rollout_tp or not p.early_flops):
            raise ValueError("tail role mismatch")
        if phase == "early_train" and rank < p.keep * layout.rollout_tp:
            raise ValueError("actor role mismatch")
        if phase == "full_roll" and not p.before[rank // layout.rollout_tp]:
            f = 0
        if phase == "tail_roll" and not p.tail.loads[rank // layout.rollout_tp]:
            f = 0
        return window.post(phase, f)


def route(arm: str, native: Callable[[], Result], optimized: Callable[[], Result]) -> Result:
    """Choose placement before touching any optimized state or price source."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}")
    if arm in ("Native", "L2-only"):
        return native()
    return optimized()


def _corrected(score: Score, layout: Layout, prices: Prices) -> int:
    p = score.schedule
    width = layout.world
    tp = layout.rollout_tp
    free = width - p.keep * tp
    counts = 0
    for role, n, load in (
        ("rollout", tp, max(p.before)),
        ("rollout", tp, max(p.tail.loads)),
        ("actor", free, p.early_flops),
        ("actor", width, p.final_flops),
    ):
        if not load:
            continue
        base = prices.estimate(role, n, 0, load)
        for hz in prices.menu(role, n)[1:]:
            q = prices.estimate(role, n, hz, load)
            counts += int((q.duration_ns, q.power_w) != (base.duration_ns, base.power_w))
    return counts


def forecast(arm: str, snapshot: State, layout: Layout, prices: Prices, link: Link) -> Binding:
    """Joint optimization exclusively for L1 layouts. No migration side effects."""
    if arm not in ("L1", "L2-open", "L2-full"):
        raise ValueError("Native and L2-only require upstream scheduling")
    paths = project(
        snapshot.active,
        layout,
        snapshot.finished,
        snapshot.eligible_flops,
        snapshot.unit_flops,
    )
    plan = choose(paths, layout, prices, link)
    best = plan["l1" if arm == "L1" else "open"]
    return Binding(
        arm,
        best,
        _corrected(best, layout, prices),
        best.schedule.keep == layout.replicas,
    )


def native_clocks(actual: Projection, layout: Layout, prices: Prices, link: Link) -> Binding:
    """Overlay only clocks on an immutable observed native assignment."""
    _, q = clock_search(actual, layout, prices, link)
    if q.schedule != actual:
        raise ValueError("unexpected native reassignment")
    return Binding("L2-only", q, _corrected(q, layout, prices), True)


def admit(prediction: Binding, current: State, layout: Layout, prices: Prices, link: Link) -> Binding | None:
    """Resolve capacity and membership drift, then reprice the remaining window."""
    if prediction.ready or prediction.arm not in ("L1", "L2-open", "L2-full"):
        raise ValueError("expected a fresh proposal")
    p = revalidate(
        prediction.score.schedule,
        layout,
        current.active,
        current.finished,
        current.eligible_flops,
        current.unit_flops,
    )
    if p is None:
        return None
    options = project(
        current.active,
        layout,
        current.finished,
        current.eligible_flops,
        current.unit_flops,
    )
    (wait,) = [x for x in options if x.keep == layout.replicas]
    reference = cost(wait, layout, prices, link, OFF)
    baseline, opened = clock_search(p, layout, prices, link, reference)
    if opened.protected_ns > reference.ns or opened.energy_j >= reference.energy_j:
        return None
    selected = baseline if prediction.arm == "L1" else opened
    return Binding(prediction.arm, selected, _corrected(selected, layout, prices), True)


class Feedback:
    """Bind the previous tail observation to a freshly admitted next input."""

    def __init__(self) -> None:
        self.engine = TailFeedback()
        self._pending: tuple[int, Layout, int, tuple[int, ...], Decision] | None = None

    def observe(
        self,
        sample: Observation,
        binding: Binding,
        layout: Layout,
        prices: Prices,
        link: Link,
    ) -> Decision:
        """Use the completed paired observation, preserving all vetoes."""
        if (
            binding.arm != "L2-full"
            or not binding.ready
            or not 0 <= sample.iteration < 60
            or sample.warmup != (sample.iteration < 10)
        ):
            raise ValueError("unmatched feedback evidence")
        dec = self.engine.completed(sample, binding.score, layout, prices, link)
        if dec.evaluated:
            self._pending = (
                sample.iteration,
                layout,
                binding.score.schedule.keep,
                binding.score.mhz,
                dec,
            )
        else:
            self._pending = None
        return dec

    def apply(self, index: int, binding: Binding, layout: Layout, prices: Prices, link: Link) -> Binding:
        """Recheck the total guarded time and net energy including idle power."""
        if binding.arm != "L2-full" or not binding.ready or not 10 <= index < 60:
            raise ValueError("closed-loop only")
        q = binding.score
        p = q.schedule
        if self._pending is None or not p.early_flops:
            return binding
        i, prior, keep, targets, d = self._pending
        if i + 1 != index or prior != layout or keep != p.keep:
            return binding
        if d.action in ("rollbacks", "vetoes"):
            change = 0
        elif d.action == "step_downs" and tuple(q.mhz) == targets:
            ladder = menu(p, layout, prices)[1]
            j = ladder.index(q.mhz[1]) + 1
            if j >= len(ladder) or ladder[j] != d.next_mhz:
                return binding
            change = d.next_mhz
        else:
            return binding
        a, _, c, e = q.mhz
        candidate = cost(p, layout, prices, link, (a, change, c, e))
        boost = cost(p, layout, prices, link, OFF)
        if change and (
            candidate.protected_ns > min(q.ns, boost.ns) or candidate.energy_j >= min(q.energy_j, boost.energy_j)
        ):
            return binding
        if not change and (candidate.protected_ns > boost.ns or candidate.energy_j > boost.energy_j):
            candidate = boost
        return Binding(binding.arm, candidate, binding.frequency_corrections, True)


@dataclass(frozen=True)
class Accepted:
    """Source and destination digests cover ordered tokens and generation budget."""

    move: Move
    original_digest: str
    accepted_digest: str


def migrate(
    binding: Binding,
    state: BatchLedger,
    start_ns: int,
    send: Callable[[Migration], Sequence[Accepted]],
    now: Callable[[], int],
) -> dict[str, int]:
    """Dispatch once, requiring actual receipt before counting migration success."""
    if state.hold or binding.arm not in ("L1", "L2-open", "L2-full") or not binding.ready:
        raise ValueError("unadmitted migration")
    proposal = binding.score.schedule.tail
    if not binding.score.schedule.early_flops or start_ns < state.closed_ns:
        raise ValueError("no admissible release")
    for uid, src, dst in proposal.moves:
        if state.owners.get(uid) != src or src == dst or not 0 <= dst < len(proposal.loads):
            raise ValueError("invalid owner or destination")
    state.hold = True
    received = tuple(send(proposal))
    cutoff = now()
    for r in received:
        if (
            len(r.original_digest) != 64
            or any(c not in "0123456789abcdef" for c in r.original_digest)
            or r.original_digest != r.accepted_digest
        ):
            raise ValueError("unverified token stream")
    state.hold = False
    return state.add(
        proposal,
        tuple(v.move for v in received),
        start_ns,
        cutoff,
        {v.move.uid for v in received},
    )
