"""Simulator-independent inputs and measurements. All times are in microseconds."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", value):
        raise ValueError("invalid synthetic client or event ID")


@dataclass(frozen=True)
class Request:
    arrival_us: int
    prefix_group: int
    prefix_tokens: int
    suffix_tokens: int
    output_tokens: int
    client_id: str = "chat"

    def __post_init__(self):
        _identifier(self.client_id)
        for name, value in vars(self).items():
            if name == "client_id":
                continue
            minimum = 0 if name in {"arrival_us", "prefix_group", "prefix_tokens"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

    @property
    def prompt_tokens(self) -> int:
        return self.prefix_tokens + self.suffix_tokens


@dataclass(frozen=True)
class Hint:
    """A synthetic client signal. Only the demand event reveals its correlation."""

    event_id: str
    arrival_us: int
    source_id: int
    ttl_us: int
    client_id: str = "chat"
    request_id: int | None = None
    cancel_us: int | None = None

    def __post_init__(self):
        _identifier(self.event_id)
        _identifier(self.client_id)
        for value in (self.arrival_us, self.source_id, self.ttl_us):
            if type(value) is not int or value < 0:
                raise ValueError("hint time, source ID and TTL must be nonnegative integers")
        if self.request_id is not None and (
            type(self.request_id) is not int or self.request_id < 0
        ):
            raise ValueError("invalid hint request ID")
        if self.cancel_us is not None and (
            type(self.cancel_us) is not int or self.cancel_us < self.arrival_us
        ):
            raise ValueError("cancellation must be at or after the hint")


@dataclass(frozen=True)
class Trace:
    seed: int
    requests: tuple[Request, ...]
    hints: tuple[Hint, ...] = ()
    public_prefixes: tuple[int, ...] = ()

    def prefix_label(self, request: Request) -> str:
        """Only server-allowlisted groups generate identical tokens across clients."""
        label = f"p{request.prefix_group}"
        if request.client_id == "chat" or request.prefix_group in self.public_prefixes:
            return label
        return f"{request.client_id}:{label}"

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2^63)")
        if not self.requests:
            raise ValueError("the trace is empty")
        if any(type(n) is not int or n < 0 for n in self.public_prefixes):
            raise ValueError("invalid public prefix group")
        last = 0
        lengths = {}
        for i, req in enumerate(self.requests):
            if req.arrival_us < last:
                raise ValueError(f"request {i} arrives out of order")
            if lengths.setdefault(self.prefix_label(req), req.prefix_tokens) != req.prefix_tokens:
                raise ValueError("a prefix group must have a consistent length")
            last = req.arrival_us
        for hint in self.hints:
            if hint.request_id is not None and hint.request_id >= len(self.requests):
                raise ValueError("unknown final request in hint trace")


@dataclass(frozen=True)
class Result:
    request_id: int
    arrival_us: int
    status: str
    worker: str | None
    ttft_us: int | None
    scheduling_delay_us: int | None
    e2e_us: int | None
    prompt_tokens: int
    local_tokens: int = 0
    external_tokens: int = 0
    preemptions: int = 0


@dataclass(frozen=True)
class Measurement:
    rows: list[Result]
    metadata: dict


class Backend(Protocol):
    def run(self, trace: Trace, directory: Path) -> Measurement:
        """Execute the trace and save backend-specific inputs and outputs."""
        ...
