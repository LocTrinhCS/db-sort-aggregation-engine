from __future__ import annotations
from dataclasses import dataclass
import json
import os
import tempfile
from typing import Iterator, List, Optional, Tuple

KeyType = Tuple[str, ...]


@dataclass
class TupleRecord:
    key: KeyType
    value: float


@dataclass
class AggState:
    sum_val: float = 0.0
    count_val: int = 0
    min_val: float = float("inf")
    max_val: float = float("-inf")

    def update(self, val: float) -> None:
        self.sum_val += val
        self.count_val += 1
        if val < self.min_val:
            self.min_val = val
        if val > self.max_val:
            self.max_val = val

    def merge(self, other: "AggState") -> None:
        self.sum_val += other.sum_val
        self.count_val += other.count_val
        if other.min_val < self.min_val:
            self.min_val = other.min_val
        if other.max_val > self.max_val:
            self.max_val = other.max_val

    def to_list(self) -> list:
        return [self.sum_val, self.count_val, self.min_val, self.max_val]

    @staticmethod
    def from_list(data: list) -> "AggState":
        return AggState(data[0], data[1], data[2], data[3])


@dataclass
class AggResult:
    key: KeyType
    state: AggState


@dataclass
class MetricsCollector:
    pages_read: int = 0
    pages_written: int = 0
    key_comparisons: int = 0
    column_accesses: int = 0
    execution_time_ms: float = 0.0
    peak_memory_bytes: int = 0

    def record_memory(self, current_bytes: int) -> None:
        if current_bytes > self.peak_memory_bytes:
            self.peak_memory_bytes = current_bytes


class MemoryManager:
    """Strict logical byte accounting for reproducible external-memory simulation."""

    def __init__(self, budget_bytes: int, page_size: int, tuple_bytes: int = 64):
        self.budget_bytes = budget_bytes
        self.page_size = page_size
        self.tuple_bytes = tuple_bytes
        self.current_bytes = 0
        self.tuples_per_page = max(1, page_size // tuple_bytes)
        self.max_tuples = max(1, budget_bytes // tuple_bytes)
        self.fan_in = max(2, budget_bytes // page_size)

    def allocate(self, num_bytes: int, metrics: MetricsCollector) -> bool:
        self.current_bytes += num_bytes
        metrics.record_memory(self.current_bytes)
        return self.current_bytes <= self.budget_bytes

    def release(self, num_bytes: int) -> None:
        self.current_bytes = max(0, self.current_bytes - num_bytes)

    def reset(self) -> None:
        self.current_bytes = 0


class InstrumentedComparator:
    """Composite-key comparator tracking key_comparisons and column_accesses.

    Supports standard short-circuit comparison and simulated Offset-Value Coding (OVC)
    which skips shared prefix columns when keys are compared near previously seen keys.
    """

    def __init__(self, metrics: MetricsCollector, use_ovc: bool = False):
        self.metrics = metrics
        self.use_ovc = use_ovc

    def compare_with_lcp(self, k1: KeyType, k2: KeyType, start_col: int = 0) -> Tuple[int, int]:
        """Short-circuit composite key comparison returning (cmp_result, first_diff_col_idx)."""
        self.metrics.key_comparisons += 1
        n = min(len(k1), len(k2))
        col = start_col if (self.use_ovc and 0 <= start_col < n) else 0
        for i in range(col, n):
            self.metrics.column_accesses += 2
            if k1[i] < k2[i]:
                return -1, i
            if k1[i] > k2[i]:
                return 1, i
        if len(k1) < len(k2):
            return -1, n
        if len(k1) > len(k2):
            return 1, n
        return 0, n

    def compare(self, k1: KeyType, k2: KeyType, ovc_hint_prefix: int = 0) -> int:
        res, _ = self.compare_with_lcp(k1, k2, start_col=ovc_hint_prefix)
        return res

    def hash_key(self, key: KeyType) -> int:
        """Hash Aggregation must inspect and hash all K columns of the composite key."""
        self.metrics.column_accesses += len(key)
        return hash(key)


class PagedRunFile:
    """Page-based temporary disk file that counts pages_read and pages_written."""

    def __init__(self, page_size: int, tuples_per_page: int, metrics: MetricsCollector):
        self.page_size = page_size
        self.tuples_per_page = max(1, tuples_per_page)
        self.metrics = metrics
        fd, self.path = tempfile.mkstemp(prefix="proj8_run_", suffix=".jsonl")
        os.close(fd)
        self.num_pages = 0
        self.num_records = 0

    def write_records(self, records: List[Tuple[KeyType, AggState]]) -> None:
        if not records:
            return
        with open(self.path, "w", encoding="utf-8") as f:
            for i in range(0, len(records), self.tuples_per_page):
                page_chunk = records[i : i + self.tuples_per_page]
                serialized = [
                    [list(k), st.to_list()] for k, st in page_chunk
                ]
                f.write(json.dumps(serialized) + "\n")
                self.num_pages += 1
                self.metrics.pages_written += 1
        self.num_records = len(records)

    def iter_pages(self) -> Iterator[List[Tuple[KeyType, AggState]]]:
        if not os.path.exists(self.path):
            return
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                self.metrics.pages_read += 1
                raw = json.loads(line)
                yield [(tuple(item[0]), AggState.from_list(item[1])) for item in raw]

    def cleanup(self) -> None:
        if os.path.exists(self.path):
            os.remove(self.path)
