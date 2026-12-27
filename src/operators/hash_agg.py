from __future__ import annotations
from typing import Dict, List, Optional, Tuple
from src.core.models import (
    AggResult,
    AggState,
    InstrumentedComparator,
    KeyType,
    PagedRunFile,
)
from src.core.operator import AbstractAggOperator


class HashAggOperator(AbstractAggOperator):
    """Hash Aggregation (Old): In-memory hash table with Grace Hybrid Hash spilling.

    - Zero disk I/O when O <= M.
    - Unsorted output stream.
    - Hashes all N * K columns.
    - Sensitive to data skew and cardinality underestimation (causes partition spill).
    """

    name = "HashAggOperator (Old)"
    guarantees_sorted_output = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.comp = InstrumentedComparator(self.metrics, use_ovc=False)
        self._results: List[AggResult] = []
        self._cursor: int = 0
        self._spill_files: List[PagedRunFile] = []

    def open(self) -> None:
        self.mem.reset()
        self._results = []
        self._cursor = 0
        self._spill_files = []

        in_mem_table: Dict[KeyType, AggState] = {}
        # If optimizer severely underestimates groups, reserve fewer partitions -> skew/re-spill risk
        num_partitions = max(2, min(self.mem.fan_in, (self.estimated_groups or 16) // 8 + 2))
        partition_buffers: List[List[Tuple[KeyType, AggState]]] = [[] for _ in range(num_partitions)]
        spilled = False

        for rec in self.input_stream:
            h = self.comp.hash_key(rec.key)
            if not spilled:
                if rec.key in in_mem_table:
                    if not self.distinct_only:
                        in_mem_table[rec.key].update(rec.value)
                else:
                    st = AggState()
                    st.update(0.0 if self.distinct_only else rec.value)
                    in_mem_table[rec.key] = st
                    within_budget = self.mem.allocate(self.mem.tuple_bytes, self.metrics)
                    if not within_budget:
                        # Spill current hash table into Grace partitions on disk
                        spilled = True
                        for k, v in in_mem_table.items():
                            p_idx = abs(self.comp.hash_key(k)) % num_partitions
                            partition_buffers[p_idx].append((k, v))
                        in_mem_table.clear()
                        self.mem.reset()
            else:
                st = AggState()
                st.update(0.0 if self.distinct_only else rec.value)
                p_idx = abs(h) % num_partitions
                partition_buffers[p_idx].append((rec.key, st))

        if not spilled:
            for k, v in in_mem_table.items():
                self._results.append(AggResult(key=k, state=v))
            return

        # Flush each partition to disk (Grace Hybrid Hash spill phase)
        for p_buf in partition_buffers:
            if not p_buf:
                continue
            rf = PagedRunFile(self.mem.page_size, self.mem.tuples_per_page, self.metrics)
            rf.write_records(p_buf)
            self._spill_files.append(rf)

        # Read back each partition and aggregate (simulate second pass if partition still exceeds M)
        for rf in self._spill_files:
            part_table: Dict[KeyType, AggState] = {}
            self.mem.reset()
            for page in rf.iter_pages():
                for k, st in page:
                    _ = self.comp.hash_key(k)
                    if k in part_table:
                        if not self.distinct_only:
                            part_table[k].merge(st)
                    else:
                        part_table[k] = st
                        within = self.mem.allocate(self.mem.tuple_bytes, self.metrics)
                        if not within:
                            # Extra recursive spill overhead penalty for skewed/underestimated partition
                            self.metrics.pages_written += 1
                            self.metrics.pages_read += 1
            for k, v in part_table.items():
                self._results.append(AggResult(key=k, state=v))

    def next(self) -> Optional[AggResult]:
        if self._cursor >= len(self._results):
            return None
        res = self._results[self._cursor]
        self._cursor += 1
        return res

    def close(self) -> None:
        for rf in self._spill_files:
            rf.cleanup()
        self._spill_files.clear()
        self._results.clear()
        self.mem.reset()
