"""Causal work projections and TP-safe migration proposals for one sealed batch.

Each Request describes one active sequence. Siblings of one sequence group
share a migration destination. Reject queues without explicit ownership.
Predicted lengths are capped by the configured generation limit. A projection
must be checked against live queue state before dispatch.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Request:
    uid: str
    owner: int
    prompt: int
    decoded: int
    generation_cap: int
    estimated_remaining: int
    kv_bytes_per_token: int
    group: str | None = None

    def __post_init__(self):
        assert self.group is None or (type(self.group) is str and self.group)
        assert type(self.uid) is str and self.uid and self.owner >= 0 and self.prompt > 0
        assert 0 <= self.decoded < self.generation_cap
        assert self.estimated_remaining > 0 and self.kv_bytes_per_token > 0
        assert all(
            type(n) is int
            for n in (
                self.owner,
                self.prompt,
                self.decoded,
                self.generation_cap,
                self.estimated_remaining,
                self.kv_bytes_per_token,
            )
        )

    @property
    def steps(self):
        return min(self.estimated_remaining, self.generation_cap - self.decoded)

    @property
    def reservation(self):
        # Use the hard cap, not the estimated length, for KV admission.
        return self.kv_bytes_per_token * (self.prompt + self.generation_cap)

    def bytes_read(self, n):
        assert 0 <= n <= self.steps
        return (n * (self.prompt + self.decoded) + n * (n - 1) // 2) * self.kv_bytes_per_token

    def suffix(self, elapsed):
        assert 0 <= elapsed < self.steps
        return Request(
            self.uid,
            self.owner,
            self.prompt,
            self.decoded + elapsed,
            self.generation_cap,
            self.steps - elapsed,
            self.kv_bytes_per_token,
            self.group,
        )

    @property
    def resident(self):
        return (self.prompt + self.decoded) * self.kv_bytes_per_token


@dataclass(frozen=True)
class Layout:
    world: int
    rollout_tp: int
    actor_tp: int
    actor_valid_dp: tuple[int, ...]
    active_limit: int
    kv_limit: int
    supported_keep: tuple[int, ...]

    @property
    def replicas(self):
        return self.world // self.rollout_tp

    def __post_init__(self):
        assert self.world in (8, 16)
        assert self.rollout_tp > 0 and not self.world % self.rollout_tp
        assert self.actor_tp > 0 and not self.world % self.actor_tp
        assert self.world // self.actor_tp in self.actor_valid_dp
        assert self.active_limit > 0 and self.kv_limit > 0
        assert all(0 < k <= self.world // self.actor_tp for k in self.actor_valid_dp)
        assert len(set(self.supported_keep)) == len(self.supported_keep)
        assert all(0 < k < self.replicas for k in self.supported_keep)

    def widths(self):
        # Whole contiguous rollout replicas. Never round the actor count up.
        for k in self.supported_keep:
            free = self.world - k * self.rollout_tp
            if not free % self.actor_tp and free // self.actor_tp in self.actor_valid_dp:
                yield k


@dataclass(frozen=True)
class Migration:
    assignments: tuple[tuple[str, ...], ...]
    loads: tuple[int, ...]
    counts: tuple[int, ...]
    resident_kv_bytes: int
    context_tokens: int
    prompt_tokens: int
    moves: tuple[tuple[str, int, int], ...]


def allocate(live, layout, keep):
    """Pin existing destinations, move only evicted requests, largest first."""
    assert keep in set(layout.widths()) | {layout.replicas}
    assert len(live) == len({r.uid for r in live})
    assert all(0 <= r.owner < layout.replicas for r in live)
    buckets = [[] for _ in range(keep)]
    capacity = [0] * keep
    load = [0] * keep

    grouped = {}
    for r in live:
        key = (r.group is not None, r.group or r.uid)
        grouped.setdefault(key, []).append(r)
    assert all(len({r.owner for r in batch}) == 1 for batch in grouped.values())

    def fits(batch, k):
        return (
            len(buckets[k]) + len(batch) <= layout.active_limit
            and capacity[k] + sum(r.reservation for r in batch) <= layout.kv_limit
        )

    def assign(batch, k):
        buckets[k].extend(r.uid for r in batch)
        capacity[k] += sum(r.reservation for r in batch)
        load[k] += sum(r.bytes_read(r.steps) for r in batch)

    for batch in grouped.values():
        k = batch[0].owner
        if k < keep:
            if not fits(batch, k):
                return None
            assign(batch, k)

    moves = []
    volume = contexts = prompts = 0
    evicted = [g for g in grouped.values() if g[0].owner >= keep]
    for batch in sorted(
        evicted,
        key=lambda g: (-sum(r.bytes_read(r.steps) for r in g), min(r.uid for r in g)),
    ):
        choices = [k for k in range(keep) if fits(batch, k)]
        if not choices:
            return None
        k = min(choices, key=lambda j: (load[j], capacity[j], j))
        assign(batch, k)
        for r in batch:
            moves.append((r.uid, r.owner, k))
            volume += r.resident
            contexts += r.prompt + r.decoded
            prompts += r.prompt
    assert sorted(r.uid for r in live) == sorted(uid for lane in buckets for uid in lane)
    assert sum(load) == sum(r.bytes_read(r.steps) for r in live)
    return Migration(
        tuple(tuple(v) for v in buckets),
        tuple(load),
        tuple(map(len, buckets)),
        volume,
        contexts,
        prompts,
        tuple(moves),
    )


@dataclass(frozen=True)
class Projection:
    elapsed: int
    threshold: int
    total: int
    keep: int
    before: tuple[int, ...]
    tail: Migration
    early_flops: int
    final_flops: int
    population: tuple[str, ...]

    def trigger(self, finished):
        assert 0 <= finished <= self.total
        return self.threshold < self.total and finished >= self.threshold


def project(active, layout, done, done_flops, unit_flops):
    """Forecast completion events assuming one decode step per live request.

    done_flops is eligible work from actually completed prompts. unit_flops
    contains only predeclared costs available at this decision. Forecasting
    never reads sampled future lengths, rewards or per-test performance.
    """
    assert type(done) is int and done >= 0 and active
    assert type(done_flops) is int and done_flops >= 0 and bool(done) == bool(done_flops)
    assert set(unit_flops) == {v.uid for v in active}
    assert all(type(x) is int and x > 0 for x in unit_flops.values())
    assert allocate(active, layout, layout.replicas) is not None
    # The projected count and training work are group-granular. A group
    # crossing the threshold contributes only when the last member completes.
    finish = {}
    for r in active:
        key = (r.group is not None, r.group or r.uid)
        finish[key] = max(finish.get(key, 0), r.steps)
    total = done + len(finish)
    population = tuple(sorted(unit_flops))
    train = done_flops + sum(unit_flops.values())
    for tick in sorted({0} | {r.steps for r in active}):
        before = [0] * layout.replicas
        rest = []
        early = done_flops
        for r in active:
            before[r.owner] += r.bytes_read(min(tick, r.steps))
            if r.steps > tick:
                rest.append(r.suffix(tick))
            if finish[r.group is not None, r.group or r.uid] <= tick:
                early += unit_flops[r.uid]
        assert sum(before) + sum(r.bytes_read(r.steps) for r in rest) == sum(r.bytes_read(r.steps) for r in active)
        if not rest:
            # Full rollout followed by training. Always an explicit no-migration option.
            yield Projection(
                tick,
                total,
                total,
                layout.replicas,
                tuple(before),
                allocate([], layout, layout.replicas),
                0,
                train,
                population,
            )
        elif early:
            for keep in layout.widths():
                assignment = allocate(rest, layout, keep)
                if assignment is not None:
                    yield Projection(
                        tick,
                        done + sum(end <= tick for end in finish.values()),
                        total,
                        keep,
                        tuple(before),
                        assignment,
                        early,
                        train - early,
                        population,
                    )
