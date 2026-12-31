"""Online admission for a worker-local one-token warm-up. No demand lookahead."""

from dataclasses import dataclass, field


@dataclass
class LocalAdmission:
    """Track only confirmed completions, reservations and the last load observation."""

    slots: int = 2
    sequences: int = 8
    active: dict = field(default_factory=dict)
    ready: dict = field(default_factory=dict)

    def decide(self, key, client, now_ms, age_ms, running, waiting, pinned, outstanding):
        if key in self.active or self.ready.get(key, 0) > now_ms:
            return "recent"
        if len(self.active) >= self.slots or client in self.active.values():
            return "capacity"
        if age_ms > 350:
            return "stale"
        # Reserve one scheduler slot for real requests. The gateway knows the
        # exact pinned count even before asynchronously scraped gauges update.
        if waiting or max(running, pinned) + len(self.active) >= self.sequences - 1:
            return "busy"
        if outstanding + len(self.active) >= 2 * self.sequences - 2:
            return "cluster_busy"
        self.active[key] = client
        return "dispatch"

    def finish(self, key, now_ms, completed):
        self.active.pop(key)
        if completed:
            self.observe(key, now_ms)

    def observe(self, key, now_ms):
        self.ready[key] = now_ms + 500
        self.ready = {k: v for k, v in self.ready.items() if v > now_ms}
