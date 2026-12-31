"""Receive vLLM KV events over a private, worker-specific IPC socket."""

import asyncio

from .residency import KVIndex


class VLLMEvents:
    """One vLLM publisher per worker. Event payloads contain token IDs and cache salts."""

    def __init__(
        self,
        endpoint: str,
        *,
        topic: str = "kv",
        block_size: int = 16,
        max_blocks: int = 65_536,
        stale_seconds: float = 60.0,
    ) -> None:
        try:
            import msgspec
            import zmq.asyncio
        except ImportError:
            raise ValueError("install the kvcue[server] extra for vLLM events") from None

        if (
            not isinstance(endpoint, str)
            or not endpoint.startswith("ipc:///")
            or any(part in ("", ".", "..") for part in endpoint.removeprefix("ipc:///").split("/"))
            or not endpoint.isprintable()
            or "*" in endpoint
            or len(endpoint.removeprefix("ipc://").encode()) > zmq.IPC_PATH_MAX_LEN
        ):
            raise ValueError("expected a private ipc:///absolute/path event endpoint")
        if not isinstance(topic, str) or not topic.isprintable() or len(topic.encode()) > 128:
            raise ValueError("expected a short event topic")
        self.endpoint = endpoint
        self.block_size = block_size
        self.index = KVIndex(
            block_size=block_size, max_blocks=max_blocks, stale_seconds=stale_seconds
        )
        self._topic = topic.encode()
        self._zmq = zmq
        self._decode = msgspec.msgpack.decode
        self._task: asyncio.Task | None = None
        self._closed = False

    def estimate(self, token_ids: tuple[int, ...], *, cache_salt: str) -> int | None:
        return self.index.estimate(token_ids, cache_salt=cache_salt)

    async def start(self) -> None:
        if self._closed:
            raise RuntimeError("event listener closed")
        if self._task is None:
            self._task = asyncio.create_task(self._listen())

    async def aclose(self) -> None:
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
        self.index.invalidate()

    async def _listen(self) -> None:
        zmq = self._zmq
        ctx = zmq.asyncio.Context.instance()
        while True:
            try:
                with ctx.socket(zmq.SUB) as stream:
                    stream.setsockopt(zmq.LINGER, 0)
                    stream.setsockopt(zmq.RCVHWM, 32)
                    stream.setsockopt(zmq.MAXMSGSIZE, 1024 * 1024)
                    stream.setsockopt(zmq.SUBSCRIBE, self._topic)
                    with stream.get_monitor_socket(events=zmq.EVENT_DISCONNECTED) as lost:
                        stream.connect(self.endpoint)
                        poller = zmq.asyncio.Poller()
                        poller.register(stream, zmq.POLLIN)
                        poller.register(lost, zmq.POLLIN)
                        while True:
                            ready = dict(await poller.poll())
                            if lost in ready:
                                break  # Discard any queued frames from the old publisher.
                            if stream in ready:
                                await self._receive(stream)
            except (zmq.ZMQError, ValueError):
                pass
            finally:
                self.index.invalidate()
            await asyncio.sleep(0.1)

    async def _receive(self, stream) -> None:
        # MAXMSGSIZE bounds individual frames. Also bound the multipart frame count.
        frames = [await stream.recv()]
        while stream.getsockopt(self._zmq.RCVMORE):
            if len(frames) == 3:
                raise ValueError("too many event frames")
            frames.append(await stream.recv())
        if frames[0] != self._topic:  # ZeroMQ subscriptions are prefix matches.
            return
        try:
            _, sequence, payload = frames
            if len(sequence) != 8:
                raise ValueError
            self.index.ingest(int.from_bytes(sequence, "big"), self._decode(payload))
        except Exception:
            # Never include event contents in diagnostics or keep stale state after a loss.
            self.index.invalidate()
