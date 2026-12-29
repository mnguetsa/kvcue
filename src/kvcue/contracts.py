"""Simulator-independent inputs and measurements. All times are in microseconds."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class Request:
    arrival_us: int
    prefix_group: int
    prefix_tokens: int
    suffix_tokens: int
    output_tokens: int

    def __post_init__(self):
        for name, value in vars(self).items():
            minimum = 0 if name in {"arrival_us", "prefix_group", "prefix_tokens"} else 1
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")

    @property
    def prompt_tokens(self) -> int:
        return self.prefix_tokens + self.suffix_tokens


@dataclass(frozen=True)
class Trace:
    seed: int
    requests: tuple[Request, ...]

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**63:
            raise ValueError("seed must be an integer in [0, 2^63)")
        if not self.requests:
            raise ValueError("the trace is empty")
        last = 0
        lengths = {}
        for i, req in enumerate(self.requests):
            if req.arrival_us < last:
                raise ValueError(f"request {i} arrives out of order")
            if lengths.setdefault(req.prefix_group, req.prefix_tokens) != req.prefix_tokens:
                raise ValueError("a prefix group must have a consistent length")
            last = req.arrival_us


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
