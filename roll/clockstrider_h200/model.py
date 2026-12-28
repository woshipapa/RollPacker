"""Single-transition CPU search. No baseline, execution or measured results here."""

from dataclasses import dataclass
from itertools import product
from math import fsum, isfinite

from .work import Projection


@dataclass(frozen=True)
class Link:
    idle_w: float
    setup_ns: int
    bytes_per_sec: int
    transition_w: float
    payload_mode: str
    bytes_per_request: int
    prefill_ns_per_token: int
    switch_ns: int = 15_000_000
    # Opt in only with evidence that a TP cohort can post a Boost reset at
    # local completion. A reset costs just as much on either path.
    local_release: bool = False

    def __post_init__(self):
        assert self.payload_mode in ("materialized_kv", "token_replay")
        assert self.bytes_per_request >= 0
        assert self.prefill_ns_per_token >= 0 and (
            (self.payload_mode == "token_replay") == bool(self.prefill_ns_per_token)
        )
        assert self.setup_ns >= 0 and self.switch_ns > 0 and self.bytes_per_sec > 0
        assert 0 < self.idle_w <= self.transition_w and isfinite(self.transition_w)

    def transfer(self, migration):
        # Input ids and trimmed prompt ids are int32 in the token replay model.
        # Additional per-request wire bytes must come from an independent anchor.
        payload = len(migration.moves) * self.bytes_per_request
        prefill = 0
        if self.payload_mode == "token_replay":
            payload += 4 * (migration.context_tokens + migration.prompt_tokens)
            prefill = self.prefill_ns_per_token * migration.context_tokens
        else:
            payload += migration.resident_kv_bytes
        duration = self.setup_ns + prefill + (payload * 1_000_000_000 + self.bytes_per_sec - 1) // self.bytes_per_sec
        return payload, prefill, duration


@dataclass(frozen=True)
class Score:
    schedule: Projection
    mhz: tuple[int, int, int, int]
    ns: int
    energy_j: float
    busy_gpu_ns: int
    idle_gpu_ns: int
    migration_gpu_ns: int
    transition_gpu_ns: int
    transition_j: float
    migration_j: float
    idle_j: float
    active_j: float
    guard_ns: int
    changes: int
    nonzero_writes: int

    @property
    def protected_ns(self):
        return self.ns + self.guard_ns


def cost(schedule, layout, prices, link, targets):
    """Return exact integer per-rank budgets for the modeled serial barriers.

    No overlapping charge for transition and idle. Each rank joins every barrier
    in the projection, including the workers with no active requests. Migration
    service includes packing, repartition, and all-board occupancy at Boost.
    """
    p = schedule
    full, tail, early, final = targets
    n, tp = layout.world, layout.rollout_tp
    assert p.keep * tp <= n and p.final_flops > 0
    assert len(p.before) == layout.replicas and len(p.tail.loads) == p.keep
    free = n - p.keep * tp
    assert (free > 0) == (p.early_flops > 0) == (sum(p.tail.loads) > 0)
    assert (any(p.before) or not full) and (free or not (early or tail))

    # Each lane holds elapsed nanoseconds, target and the preceding measured
    # power estimate. A clock of 0 denotes native Boost, never 0 MHz hardware.
    elapsed = [0] * n
    clocks = [0] * n
    power = [link.idle_w] * n
    waits = service = transfers = switches = changes = writes = guard = 0
    active_energy = []
    switch_energy = []
    transfer_j = 0

    def switch(i, target, next_w):
        nonlocal switches, changes, writes
        if clocks[i] != target:
            switches += link.switch_ns
            elapsed[i] += link.switch_ns
            changes += 1
            writes += int(target != 0)
            switch_energy.append(link.switch_ns * (power[i] + next_w) / 2e9)
        clocks[i] = target
        power[i] = next_w

    def phase(i, role, width, hz, units):
        nonlocal service
        if not units:
            # No work on this device. Release any preceding lock.
            switch(i, 0, link.idle_w)
            return 0
        q = prices.estimate(role, width, hz, units)
        switch(i, hz, q.power_w)
        elapsed[i] += q.duration_ns
        service += q.duration_ns
        active_energy.append(q.power_w * q.duration_ns / 1e9)
        return q.guard_ns if hz else 0

    def join():
        nonlocal waits
        end = max(elapsed)
        for i in range(n):
            waits += end - elapsed[i]
            elapsed[i] = end

    if any(p.before):
        guard += max(phase(i, "rollout", tp, full, p.before[i // tp]) for i in range(n))
        join()
    if free:
        # All workers at the same collective boundary. Charge launch/reset
        # before the link uses the board. This path is not applied to "wait".
        for i in range(n):
            switch(i, 0, link.transition_w)
        join()
        _, _, replica_ns = link.transfer(p.tail)
        for i in range(n):
            elapsed[i] += replica_ns
        transfers = n * replica_ns
        transfer_j = transfers * link.transition_w / 1e9
        margin = []
        for i in range(n):
            if i < p.keep * tp:
                margin.append(phase(i, "rollout", tp, tail, p.tail.loads[i // tp]))
            else:
                margin.append(phase(i, "actor", free, early, p.early_flops))
        guard += max(margin)
        if link.local_release and final == 0:
            next_w = prices.estimate("actor", n, 0, p.final_flops).power_w
            for i in range(n):
                switch(i, 0, next_w)
        join()
    guard += max(phase(i, "actor", n, final, p.final_flops) for i in range(n))
    join()
    for i in range(n):
        switch(i, 0, link.idle_w)
    join()
    assert len(set(elapsed)) == 1 and set(clocks) == {0}
    assert service + waits + transfers + switches == n * elapsed[0]
    sj = fsum(switch_energy)
    aj = fsum(active_energy)
    ij = waits * link.idle_w / 1e9
    total = fsum([sj, transfer_j, ij, aj])
    assert isfinite(total) and total > 0
    return Score(
        p,
        tuple(targets),
        elapsed[0],
        total,
        service,
        waits,
        transfers,
        switches,
        sj,
        transfer_j,
        ij,
        aj,
        guard,
        changes,
        writes,
    )


def menu(p, layout, prices):
    n = layout.world
    free = n - p.keep * layout.rollout_tp
    f = prices.menu("rollout", layout.rollout_tp)
    return (
        f if any(p.before) else (0,),
        f if free else (0,),
        prices.menu("actor", free) if free else (0,),
        prices.menu("actor", n),
    )


def clock_search(p, layout, prices, link, against=None):
    """No slower than both the placement in Boost and the independent wait path."""
    m = menu(p, layout, prices)
    boost = cost(p, layout, prices, link, (0, 0, 0, 0))
    limit = min(boost.ns, against.ns) if against is not None else boost.ns
    budget = min(boost.energy_j, against.energy_j) if against is not None else boost.energy_j
    candidates = []
    for freq in product(*m):
        if not any(freq):
            continue
        trial = cost(p, layout, prices, link, freq)
        if trial.protected_ns <= limit and trial.energy_j < budget:
            candidates.append(trial)
    return boost, min(
        candidates,
        key=lambda v: (v.energy_j, v.protected_ns, v.changes, v.mhz),
        default=boost,
    )


def choose(projections, layout, prices, link):
    paths = list(projections)
    (wait,) = [p for p in paths if p.keep == layout.replicas]
    fallback = cost(wait, layout, prices, link, (0, 0, 0, 0))
    feasible = [(fallback, fallback)]
    for candidate in paths:
        boost, plan = clock_search(candidate, layout, prices, link, fallback)
        if plan.protected_ns <= fallback.ns and plan.energy_j < fallback.energy_j:
            feasible.append((boost, plan))
    winner = min(
        feasible,
        key=lambda pair: (pair[1].energy_j, pair[1].protected_ns, pair[1].changes),
    )
    return dict(
        wait=fallback,
        l1=winner[0],
        open=winner[1],
        paths=len(paths),
        admitted=len(feasible) - 1,
    )
