"""Verify observed migration events separately from planned actions."""

from dataclasses import dataclass
from math import inf, nextafter


def rollpacker_ratio(plan, layout):
    """Represent the exact prompt crossing using the upstream int(B * rho)."""
    if plan.keep == layout.replicas:
        return None
    if layout.replicas % 2 or plan.keep != layout.replicas // 2:
        raise ValueError("native server split cannot express requested width")
    target = plan.threshold
    if not 0 < target < plan.total:
        raise ValueError("invalid prompt threshold")
    ratio = target / plan.total
    if int(plan.total * ratio) < target:
        ratio = nextafter(ratio, inf)
    if int(plan.total * ratio) != target:
        raise ValueError("threshold not representable")
    return ratio


def check_token_callback(record, request_id, prompt, generated, cap):
    """Reject output-only or truncated views on paths expecting full input IDs."""
    if record["request_id"] != request_id:
        raise ValueError("identity")
    if len(prompt) != record["prompt_length"] or list(prompt) != list(record["prompt_token_ids"]):
        raise ValueError("prompt")
    stream = list(record["token_ids"])
    if stream != [*prompt, *generated]:
        raise ValueError("token history")
    remaining = cap - (len(stream) - len(prompt))
    if remaining <= 0:
        raise ValueError("exhausted budget")
    return remaining


@dataclass(frozen=True)
class Move:
    uid: str
    src: int
    dst: int
    wire_bytes: int
    submit_ns: int
    callback_ns: int
    requeue_ns: int
    admitted_ns: int
    # All four timestamps must share the same observer clock.
    observer: str


def reconcile(migration, events):
    expected = {uid: (src, dst) for uid, src, dst in migration.moves}
    if len(expected) != len(migration.moves):
        raise ValueError("duplicate proposal")
    seen = set()
    total = 0
    for e in events:
        if e.uid in seen or expected.get(e.uid) != (e.src, e.dst):
            raise ValueError("unexpected or repeated request")
        if type(e.wire_bytes) is not int or e.wire_bytes <= 0:
            raise ValueError("missing measured payload")
        stamps = (e.submit_ns, e.callback_ns, e.requeue_ns, e.admitted_ns)
        if not e.observer or not all(type(t) is int and t > 0 for t in stamps) or stamps != tuple(sorted(stamps)):
            raise ValueError("callback order or clock")
        seen.add(e.uid)
        total += e.wire_bytes
    if set(expected) != seen:
        raise ValueError("unconfirmed migration")
    return dict(proposed=len(expected), completed=len(seen), payload_bytes=total)


class BatchLedger:
    """Check serial migration receipts on the observer's own monotonic timeline.

    One batch can contain several training transitions. Callback order within a
    transfer may differ from submission order. Overlapping transitions or a
    regenerated token prefix make the entire batch ineligible, not a shorter
    successful sample. The ledger never sends requests or changes allocations.
    """

    def __init__(self, owner_by_id, observer, opened_ns):
        if not owner_by_id or not observer or type(opened_ns) is not int or opened_ns <= 0:
            raise ValueError("empty starting state")
        self.owners = dict(owner_by_id)
        self.observer = observer
        self.closed_ns = opened_ns
        self.releases = 0
        self.requests = 0
        self.accounted_ns = 0
        self.bytes = 0
        self.hold = False

    def add(self, proposal, events, start_ns, stop_ns, verified_uids):
        if self.hold:
            raise ValueError("batch on hold")
        self.hold = True
        if not (self.closed_ns <= start_ns < stop_ns):
            raise ValueError("overlap")
        records = tuple(events)
        proof = reconcile(proposal, records)
        if set(verified_uids) != {v.uid for v in records}:
            raise ValueError("missing token evidence")
        updated = self.owners.copy()
        for v in records:
            if not (v.observer == self.observer and start_ns <= v.submit_ns <= v.admitted_ns <= stop_ns):
                raise ValueError("observer or window mismatch")
            if self.owners.get(v.uid) != v.src or v.src == v.dst:
                raise ValueError("stale source")
            updated[v.uid] = v.dst
        self.closed_ns = stop_ns
        self.accounted_ns += stop_ns - start_ns
        self.bytes += proof["payload_bytes"]
        self.requests += proof["completed"]
        self.releases += 1
        self.owners = updated
        self.hold = False
        return proof
