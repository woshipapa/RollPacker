"""Callbacks for both single-domain and multi-domain RollPacker schedulers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol

from .block import digest
from .contracts import check_token_callback, rollpacker_ratio
from .dynamic import Binding
from .work import Layout


class Mutex(Protocol):
    """Scheduler dispatch lock."""

    def acquire(self, blocking: bool) -> bool: ...
    def release(self) -> None: ...


class Scheduler(Protocol):
    """Public fields shared by both async schedulers."""

    lock: Mutex
    requests_buffers: Mapping[str, object]
    request_id_2_dp_rank: Mapping[str, int]

    def migrate_requests(self, request_id: str | None, dp_rank: int = -1) -> None: ...


def scale_ratio(proposal: Binding, layout: Layout, retained: Sequence[int]) -> float | None:
    """Resolve the optimizer-only progress threshold for a verified half split."""
    if proposal.arm not in ("L1", "L2-open", "L2-full"):
        raise ValueError("native split and trigger must remain unchanged")
    ratio = rollpacker_ratio(proposal.score.schedule, layout)
    if ratio is not None and tuple(retained) != tuple(range(layout.replicas // 2)):
        raise ValueError("retained pools do not match the registered rank map")
    return ratio


def evacuate(
    scheduler: Scheduler,
    admitted: Binding,
    layout: Layout,
    *,
    verified_full_prefix: bool,
    dispatch_frozen: bool,
) -> dict[str, int]:
    """Invoke MIGRATE_ALL once per retiring server from its normal callback.

    The scheduler must hold input dispatch and verify that the backend exports
    full prefixes before any request can be stopped. The result is a route
    map for subsequent callbacks. No acceptance is counted at submission.
    """
    if (
        not admitted.ready
        or admitted.arm not in ("L1", "L2-open", "L2-full")
        or not verified_full_prefix
        or not dispatch_frozen
    ):
        raise ValueError("unverified dispatch or token contract")
    p = admitted.score.schedule
    if not p.early_flops or p.keep * 2 != layout.replicas:
        raise ValueError("unavailable server split")
    if not scheduler.lock.acquire(blocking=False):
        raise RuntimeError("dispatch is still active")
    try:
        owners = {uid: scheduler.request_id_2_dp_rank[uid] for uid in scheduler.requests_buffers}
    finally:
        scheduler.lock.release()
    # migrate_requests takes this same non-reentrant lock internally.
    if set(owners) != {uid for shard in p.tail.assignments for uid in shard}:
        raise ValueError("active request set changed")
    retiring = range(p.keep, layout.replicas)
    expected = {uid: rank for uid, rank in owners.items() if rank in retiring}
    sources = {uid: src for uid, src, _ in p.tail.moves}
    if len(sources) != len(p.tail.moves) or expected != sources:
        raise ValueError("owner map changed before MIGRATE_ALL")
    routes = {uid: dst for uid, _, dst in p.tail.moves}
    if any(not 0 <= d < p.keep for d in routes.values()):
        raise ValueError("invalid destination")
    for rank in retiring:
        scheduler.migrate_requests(request_id=None, dp_rank=rank)
    return routes


def callback(
    record: Mapping[str, object],
    routes: Mapping[str, int],
    uid: str,
    prompt: Sequence[int],
    generated: Sequence[int],
    cap: int,
) -> tuple[int, int, str]:
    """Verify the exported prefix and derive destination and remaining budget."""
    if uid not in routes:
        raise ValueError("unregistered callback")
    remaining = check_token_callback(record, uid, prompt, generated, cap)
    return (
        routes[uid],
        remaining,
        digest([uid, list(prompt), list(generated), remaining]),
    )
