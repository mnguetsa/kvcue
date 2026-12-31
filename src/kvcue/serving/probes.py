"""Validate actual topology, isolation and cross-worker retrieval before timing demand."""

import time
from dataclasses import dataclass

from kvcue.serving.dynamo import Dynamo
from kvcue.serving.lmcache import LMCache
from kvcue.serving.metrics import changes, snapshot
from kvcue.serving.plan import CACHE_MODEL, CHUNK, MODEL, REVISION, tokens


@dataclass(frozen=True)
class Endpoints:
    frontend: int = 8000
    workers: tuple[int, int] = (8090, 8091)
    caches: tuple[int, int] = (8080, 8081)

    def clients(self, shared):
        frontend = Dynamo(f"http://127.0.0.1:{self.frontend}")
        caches = []
        if shared:
            caches = [LMCache(f"http://127.0.0.1:{p}", revision=REVISION) for p in self.caches]
        return frontend, caches

    def metrics(self, shared):
        return snapshot(self.workers, self.caches if shared else ())


def probe(endpoints, frontend, caches, seed, publish_ms):
    frontend.check(MODEL)
    for cache in caches:
        cache.check()
    # Materialize worker metrics before binding the local metric and MP ports.
    frontend.generate(MODEL, tokens(seed, "discovery", 0, 32), "", 1)
    workers = tuple(endpoints.metrics(bool(caches)))
    source, target = workers

    def serve(node, group, suffix, scope=""):
        prompt = tokens(seed, "probe", group, CHUNK) + tokens(seed, "tail", suffix, 16)
        return frontend.generate(MODEL, prompt, scope, 1, worker=node)

    # Prime one complete chunk on a hard-pinned source. Changing only the
    # suffix makes any target hit attributable to the prefix under test.
    published = serve(source, 1, 0)
    if published["cached_tokens"]:
        raise RuntimeError("dirty stack: a new public probe unexpectedly hit KV")
    serve(source, 2, 1, "private-a")
    time.sleep(publish_ms / 1000)
    before = endpoints.metrics(bool(caches))
    warm = None
    if caches:
        warm = caches[1].prefetch(CACHE_MODEL, tokens(seed, "probe", 1, CHUNK), "")
        if warm["status"] != "completed" or warm["found_keys"] < 1:
            raise RuntimeError("no L2 object reached target L1 in the isolated public probe")
    resumed = serve(target, 1, 2)
    after = endpoints.metrics(bool(caches))
    counters = changes(before, after)[target]
    external = counters.get("vllm:external_prefix_cache_hits_total")
    if caches and not ((resumed["cached_tokens"] or 0) >= CHUNK or (external or 0) >= CHUNK):
        raise RuntimeError("could not verify cross-worker consumption after warming L1")
    if not caches and (resumed["cached_tokens"] or external):
        raise RuntimeError("local-only control unexpectedly reused a remote prefix")

    # Negative isolation checks for both cross-worker and same-worker lookups.
    # An omitted prompt_tokens_details is unknown, never evidence of zero hits.
    other = serve(target, 2, 3, "private-b")
    # The first negative can itself publish private-b to shared L2.
    local = serve(source, 2, 4, "private-c")
    if other["cached_tokens"] or local["cached_tokens"]:
        raise RuntimeError("isolated synthetic scopes shared KV; refusing to run")
    positive = serve(source, 2, 5, "private-a")
    isolation = (
        other["cached_tokens"] == local["cached_tokens"] == 0
        and (positive["cached_tokens"] or 0) >= CHUNK
    )
    return dict(
        workers=workers,
        public_source=published,
        public_warm=warm,
        public_target=resumed,
        target_counters=counters,
        isolation="observed" if isolation else "unverified",
        private_cross_worker=other,
        private_local=local,
        private_positive=positive,
    )
