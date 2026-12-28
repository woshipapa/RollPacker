"""No new synchronization. Consume only already-available CPU observations."""

from dataclasses import dataclass
from math import isfinite

from .model import cost, menu
from .work import project


def revalidate(proposal, layout, live, finished, eligible_flops, unit_flops):
    """A forecast is not an executable migration list.

    At the real completion event, resolve ownership and capacity using ONLY
    requests still live. On drift, return no instruction instead of dispatching
    stale ids. Re-price the returned projection before any possible execution.
    """
    if not proposal.trigger(finished) or not live or not eligible_flops:
        return None
    if finished + len({(r.group is not None, r.group or r.uid) for r in live}) != proposal.total:
        return None
    if len({r.uid for r in live}) != len(live):
        raise ValueError("duplicate request")
    if not {r.uid for r in live}.issubset(proposal.population):
        raise ValueError("unregistered request")
    if eligible_flops + sum(unit_flops.values()) != proposal.early_flops + proposal.final_flops:
        raise ValueError("training budget changed")
    for candidate in project(live, layout, finished, eligible_flops, unit_flops):
        if candidate.elapsed:
            break
        if candidate.keep == proposal.keep:
            return candidate
    return None


@dataclass(frozen=True)
class Observation:
    iteration: int
    warmup: bool
    group: tuple[int, ...]
    executed: int
    window_ns: int
    tail_slack_ns: int
    paired_l1_ns: int
    max_wait_ns: int
    critical: bool
    observed: bool
    valid: bool = True

    def __post_init__(self):
        assert self.iteration >= 0 and self.group and len(set(self.group)) == len(self.group)
        assert all(
            type(x) is int
            for x in [
                self.window_ns,
                self.tail_slack_ns,
                self.paired_l1_ns,
                self.max_wait_ns,
            ]
        )
        assert min(self.window_ns, self.paired_l1_ns) > 0 and self.max_wait_ns >= 0
        assert self.tail_slack_ns <= self.window_ns and self.executed in (
            0,
            1350,
            1500,
            1650,
        )


@dataclass(frozen=True)
class Decision:
    next_mhz: int
    action: str
    reason: str
    evaluated: bool
    net_j: float | None = None


class TailFeedback:
    """One-step decisions about a TP-aligned tail cohort, for its next occurrence.

    The action is a proposal, not a hardware write. No part of this class calls
    a collective, an NVML API, or a per-rank data source.
    """

    def __init__(self):
        self.history = {}
        self.last = -1
        self.counts = dict(feedback_evals=0, rollbacks=0, vetoes=0, holds=0, step_downs=0)

    def completed(self, x, static, layout, prices, link):
        if x.warmup:
            if self.last >= 0:
                raise ValueError("late warmup")
            return Decision(0, "skip", "warmup", False)
        if x.iteration <= self.last:
            raise ValueError("duplicate or reversed input")
        self.last = x.iteration
        p = static.schedule
        if not p.early_flops or not sum(p.tail.loads):
            self.history.clear()
            return Decision(0, "skip", "no tail", False)
        if x.group != tuple(range(p.keep * layout.rollout_tp)):
            raise ValueError("rank group")
        key = (layout, p.keep, static.mhz, x.group, x.executed)
        previous = self.history.get(key)
        self.history.clear()
        self.counts["feedback_evals"] += 1

        def result(hz, action, reason, net=None):
            self.counts[action] += 1
            return Decision(hz, action, reason, True, net)

        def stop(reason):
            self.history.clear()
            return result(0, "rollbacks" if x.executed else "vetoes", reason)

        if not x.valid or (x.executed and not x.observed):
            return stop("observation")
        if x.critical:
            return stop("critical")
        if x.max_wait_ns > 5_000_000:
            return stop("queue")
        if x.window_ns * 1000 > x.paired_l1_ns * 1005:
            return stop("overrun")
        if x.tail_slack_ns * 100 < x.window_ns:
            return stop("slack")
        ladder = menu(p, layout, prices)[1]
        if x.executed not in ladder:
            return stop("frequency")
        slack = x.tail_slack_ns / x.window_ns
        if not previous or previous[0] + 1 != x.iteration:
            ema = slack
            count = int(slack > 0.03)
        else:
            ema = (previous[1] + 2 * slack) / 3
            count = previous[2] + 1 if min(ema, slack) > 0.03 else 0
        self.history[key] = (x.iteration, ema, count)
        if count < 2 or min(ema, slack) <= 0.03:
            return result(x.executed, "holds", "history or margin")
        i = ladder.index(x.executed)
        if i + 1 >= len(ladder):
            return result(x.executed, "holds", "minimum")
        hz = ladder[i + 1]

        def quote(f):
            a, b, c, d = static.mhz
            return cost(p, layout, prices, link, (a, f, c, d))

        before, after = quote(x.executed), quote(hz)
        delta = after.energy_j - before.energy_j
        # Compare active critical TP group service, not just total makespan.
        tp = layout.rollout_tp
        load = max(p.tail.loads)
        times = [prices.estimate("rollout", tp, f, load) for f in [x.executed, hz]]
        headroom = min(x.tail_slack_ns, ema * x.window_ns)
        need = max(0, times[1].duration_ns - times[0].duration_ns) + 2 * link.switch_ns + times[1].guard_ns
        if headroom <= need or after.protected_ns > min(x.paired_l1_ns, before.ns):
            return result(x.executed, "vetoes", "time", delta)
        if not isfinite(delta) or delta >= 0:
            return result(x.executed, "vetoes", "net board energy", delta)
        self.history.clear()
        return result(hz, "step_downs", "net saving", delta)
