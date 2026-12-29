"""In-process gateway for multiple synthetic clients. All times are simulated µs."""

from collections import defaultdict
from dataclasses import dataclass

from kvcue.contracts import Request, Trace


@dataclass(frozen=True)
class Limits:
    slots: int = 2
    prefix_tokens: int = 512
    max_ttl_us: int = 1_000_000
    dispatch_us: int = 1_000

    def __post_init__(self):
        if any(type(n) is not int or n <= 0 for n in vars(self).values()):
            raise ValueError("gateway limits must be positive integers")


@dataclass
class Ticket:
    client_id: str
    event_id: str
    source_id: int
    arrival_us: int
    end_us: int
    reason: str = "expired"
    prefix: tuple[int, int] | None = None
    demand_id: int | None = None
    job_id: int | None = None


@dataclass(frozen=True)
class Warmup:
    request: Request
    deadline_us: int


class Gateway:
    """Reserve bounded work without seeing a future prompt or routing decision."""

    def __init__(self, limits: Limits = Limits(), public_prefixes: tuple[int, ...] = ()):
        self.limits = limits
        self.public = frozenset(public_prefixes)
        self.prefixes: dict[int, Request] = {}
        self.tickets: dict[tuple[str, str], Ticket] = {}
        self.active: dict[tuple[str, str], Ticket] = {}
        self.now_us = 0

    def _advance(self, now_us: int) -> None:
        if now_us < self.now_us:
            raise ValueError("gateway events must be chronological")
        self.now_us = now_us
        self.active = {k: t for k, t in self.active.items() if t.end_us > now_us}

    def prefetch(
        self, now_us: int, client_id: str, event_id: str, source_id: int, ttl_us: int
    ) -> Ticket:
        self._advance(now_us)
        key = (client_id, event_id)
        if key in self.tickets:
            return self.tickets[key]
        ticket = Ticket(
            client_id, event_id, source_id, now_us, now_us + min(ttl_us, self.limits.max_ttl_us)
        )
        self.tickets[key] = ticket
        source = self.prefixes.get(source_id)
        if (
            not source
            or not source.prefix_tokens
            or (source.client_id != client_id and source.prefix_group not in self.public)
        ):
            ticket.reason = "unknown_prefix"
            return ticket
        prefix = (source.prefix_group, source.prefix_tokens)
        reserved = list(self.active.values())
        if ticket.end_us <= now_us + self.limits.dispatch_us:
            ticket.reason = "expired"
        elif any(
            t.prefix == prefix and (t.client_id == client_id or prefix[0] in self.public)
            for t in reserved
        ):
            ticket.reason = "duplicate"
        elif (
            any(t.client_id == client_id for t in reserved)
            or len(reserved) >= self.limits.slots
            or sum(t.prefix[1] for t in reserved) + prefix[1] > self.limits.prefix_tokens
        ):
            ticket.reason = "capacity"
        else:
            ticket.prefix = prefix
            self.active[key] = ticket
        return ticket

    def cancel(self, now_us: int, client_id: str, event_id: str) -> None:
        self._advance(now_us)
        ticket = self.active.pop((client_id, event_id), None)
        if ticket:
            ticket.end_us, ticket.reason = now_us, "cancelled"

    def submit(self, request_id: int, request: Request, events: tuple[str, ...] = ()) -> None:
        self._advance(request.arrival_us)
        # Only the server's previously submitted synthetic prefix can be referenced.
        self.prefixes[request_id] = request
        for event_id in events:
            ticket = self.active.pop((request.client_id, event_id), None)
            if ticket:
                ticket.end_us, ticket.reason = self.now_us, "demand"
                ticket.demand_id = request_id

    def warmups(self, count: int) -> dict[int, Warmup]:
        """Compile reservations to extra requests. Keep all original request IDs stable."""
        jobs = {}
        for ticket in self.tickets.values():
            start = ticket.arrival_us + self.limits.dispatch_us
            if not ticket.prefix or start >= ticket.end_us:
                continue
            # One synthetic suffix token lets the engine reuse the full known prefix.
            request = Request(
                start, *ticket.prefix, suffix_tokens=1, output_tokens=1, client_id=ticket.client_id
            )
            ticket.job_id = count + len(jobs)
            jobs[ticket.job_id] = Warmup(request, ticket.end_us)
        return jobs


def replay(trace: Trace, limits: Limits = Limits()) -> Gateway:
    """Translate a recorded client timeline, with cancellation before demand on ties."""
    gateway = Gateway(limits, trace.public_prefixes)
    links = defaultdict(list)
    timeline = [(r.arrival_us, 2, i) for i, r in enumerate(trace.requests)]
    seen = set()
    for i, h in sorted(enumerate(trace.hints), key=lambda item: item[1].arrival_us):
        key = h.client_id, h.event_id
        if key in seen:
            continue
        seen.add(key)
        timeline.append((h.arrival_us, 0, i))
        if h.cancel_us is not None:
            timeline.append((h.cancel_us, 1, i))
        if h.request_id is not None and trace.requests[h.request_id].client_id == h.client_id:
            links[h.request_id].append(h.event_id)
    for now, kind, i in sorted(timeline):
        if kind == 2:
            gateway.submit(i, trace.requests[i], tuple(links[i]))
        elif kind == 1:
            gateway.cancel(now, trace.hints[i].client_id, trace.hints[i].event_id)
        else:
            h = trace.hints[i]
            ticket = gateway.prefetch(now, h.client_id, h.event_id, h.source_id, h.ttl_us)
            if (
                h.request_id in gateway.prefixes
                and gateway.prefixes[h.request_id].client_id == h.client_id
            ):
                gateway.cancel(now, h.client_id, h.event_id)
                ticket.reason = "late"
    if gateway.active:
        gateway._advance(max(t.end_us for t in gateway.active.values()))
    return gateway
