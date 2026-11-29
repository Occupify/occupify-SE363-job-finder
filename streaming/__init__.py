"""Kafka streaming consumers and micro-batch indexers for Occupify."""

from typing import Any

__all__ = ["JobStreamConsumer"]


def __getattr__(name: str) -> Any:
    if name == "JobStreamConsumer":
        from streaming.job_consumer import JobStreamConsumer

        return JobStreamConsumer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
