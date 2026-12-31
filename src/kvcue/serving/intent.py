"""Online scheduling for two eight-slot workers in the short private-cache replay."""

ARMS = ("dynamo", "reactive", "intent", "selective")


class IntentRouter:
    """Soft plans never lock a slot. Every submission rechecks observed outstanding work."""

    def __init__(self, arm):
        if arm not in ARMS[1:]:
            raise ValueError("use reactive, intent or selective")
        self.arm = arm
        self.plans = {}
        self.warming = {}
        # The driver primes all 24 public prefixes on A before the timed window.
        self.resident = [set(range(24)), set()]

    def _choose(self, group, now_ms, load, preferred=None):
        self.plans = {k: v for k, v in self.plans.items() if v[2] > now_ms}

        def score(node):
            # A queued request competes with a full generation. One estimated
            # miss is cheaper than waiting behind a full batch.
            depth = load[node]
            planned = sum(v[0] == node for v in self.plans.values())
            miss = group not in self.resident[node]
            return (
                depth
                + 4 * max(0, depth - 7)
                + 1.5 * miss
                + 0.6 * planned
                - 0.35 * (node == preferred),
                node,
            )

        return min((0, 1), key=score)

    def hint(self, index, group, client, now_ms, load):
        if self.arm == "reactive":
            raise ValueError("reactive scheduling has no hints")
        node = self._choose(group, now_ms, load)
        self.plans[index] = (node, group, now_ms + 500)
        if self.arm == "intent":
            return node, "reserve"
        if group in self.resident[node]:
            return node, "resident"
        if load[node] >= 5 or max(load) < 7:
            return node, "pressure"
        if group in self.warming or client in self.warming.values() or len(self.warming) >= 2:
            return node, "capacity"
        self.warming[group] = client
        return node, "dispatch"

    def route(self, index, group, now_ms, load):
        plan = self.plans.pop(index, None)
        preferred = plan[0] if plan and plan[1] == group and now_ms < plan[2] else None
        return self._choose(group, now_ms, load, preferred)

    def complete(self, group, node, now_ms, warm=False):
        if warm:
            self.warming.pop(group, None)
        # A placement estimate for this bounded working set, never a proof of a hit.
        self.resident[node].add(group)
