from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Iterable, Optional
from src.core.models import AggResult, MemoryManager, MetricsCollector, TupleRecord


class AbstractAggOperator(ABC):
    """Volcano-style iterator interface shared by all four physical operators."""

    name: str = "AbstractAggOperator"
    guarantees_sorted_output: bool = False

    def __init__(
        self,
        input_stream: Iterable[TupleRecord],
        memory_manager: MemoryManager,
        metrics: MetricsCollector,
        mode: str = "groupby",
        estimated_groups: Optional[int] = None,
    ):
        self.input_stream = input_stream
        self.mem = memory_manager
        self.metrics = metrics
        self.mode = mode
        self.estimated_groups = estimated_groups
        self.distinct_only = (mode == "distinct")

    @abstractmethod
    def open(self) -> None:
        """Allocate buffers, build runs/partitions, and prepare output iteration."""

    @abstractmethod
    def next(self) -> Optional[AggResult]:
        """Return next aggregated record, or None when exhausted."""

    @abstractmethod
    def close(self) -> None:
        """Release memory buffers and clean up temporary spill files."""
