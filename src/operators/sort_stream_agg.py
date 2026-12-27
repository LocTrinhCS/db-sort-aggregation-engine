from __future__ import annotations
from functools import cmp_to_key
import heapq
from typing import List, Optional, Tuple
from src.core.models import (
    AggResult,
    AggState,
    InstrumentedComparator,
    KeyType,
    PagedRunFile,
)
from src.core.operator import AbstractAggOperator


class SortStreamAggOperator(AbstractAggOperator):
    """Sort-Then-Aggregate (Old): External Quicksort + F-way Merge + StreamAggregator.

    - Must buffer/spill all I input rows when I > M (even if O << I).
    - Guarantees sorted output.
    - Multi-pass F-way merge when number of runs R > F.
    """

    name = "SortStreamAggOperator (Old)"
    guarantees_sorted_output = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.comp = InstrumentedComparator(self.metrics, use_ovc=False)
        self._results: List[AggResult] = []
        self._cursor: int = 0
        self._run_files: List[PagedRunFile] = []

    def _sort_records(self, buf: List[Tuple[KeyType, AggState]]) -> None:
        buf.sort(key=cmp_to_key(lambda a, b: self.comp.compare(a[0], b[0])))

    def _merge_batch(self, runs: List[PagedRunFile]) -> List[Tuple[KeyType, AggState]]:
        iters = [rf.iter_pages() for rf in runs]
        heap: List[Tuple[KeyType, int, int, AggState]] = []
        cur_pages: List[List[Tuple[KeyType, AggState]]] = [[] for _ in runs]
        page_pos: List[int] = [0] * len(runs)

        def push_next(run_idx: int) -> None:
            if page_pos[run_idx] >= len(cur_pages[run_idx]):
                nxt = next(iters[run_idx], None)
                if nxt is None:
                    return
                cur_pages[run_idx] = nxt
                page_pos[run_idx] = 0
            k, st = cur_pages[run_idx][page_pos[run_idx]]
            page_pos[run_idx] += 1
            heapq.heappush(heap, (k, run_idx, page_pos[run_idx], st))

        for i in range(len(runs)):
            push_next(i)

        merged: List[Tuple[KeyType, AggState]] = []
        while heap:
            k, r_idx, _, st = heapq.heappop(heap)
            self.metrics.key_comparisons += 1
            self.metrics.column_accesses += len(k)
            merged.append((k, st))
            push_next(r_idx)
        return merged

    def open(self) -> None:
        self.mem.reset()
        self._results = []
        self._cursor = 0
        self._run_files = []

        buffer: List[Tuple[KeyType, AggState]] = []
        spilled = False

        for rec in self.input_stream:
            st = AggState()
            st.update(0.0 if self.distinct_only else rec.value)
            buffer.append((rec.key, st))
            within = self.mem.allocate(self.mem.tuple_bytes, self.metrics)
            if not within:
                spilled = True
                self._sort_records(buffer)
                rf = PagedRunFile(self.mem.page_size, self.mem.tuples_per_page, self.metrics)
                rf.write_records(buffer)
                self._run_files.append(rf)
                buffer.clear()
                self.mem.reset()

        if not spilled:
            self._sort_records(buffer)
            sorted_stream = buffer
        else:
            if buffer:
                self._sort_records(buffer)
                rf = PagedRunFile(self.mem.page_size, self.mem.tuples_per_page, self.metrics)
                rf.write_records(buffer)
                self._run_files.append(rf)
                buffer.clear()
                self.mem.reset()

            # Multi-pass F-way merge if R > F
            active_runs = list(self._run_files)
            fan_in = max(2, self.mem.fan_in - 1)
            while len(active_runs) > fan_in:
                next_level: List[PagedRunFile] = []
                for i in range(0, len(active_runs), fan_in):
                    batch = active_runs[i : i + fan_in]
                    merged_batch = self._merge_batch(batch)
                    out_rf = PagedRunFile(self.mem.page_size, self.mem.tuples_per_page, self.metrics)
                    out_rf.write_records(merged_batch)
                    self._run_files.append(out_rf)
                    next_level.append(out_rf)
                active_runs = next_level

            sorted_stream = self._merge_batch(active_runs)

        # Final StreamAggregator over adjacent sorted keys
        if not sorted_stream:
            return
        cur_k, cur_st = sorted_stream[0]
        for k, st in sorted_stream[1:]:
            if self.comp.compare(cur_k, k) == 0:
                if not self.distinct_only:
                    cur_st.merge(st)
            else:
                self._results.append(AggResult(key=cur_k, state=cur_st))
                cur_k, cur_st = k, st
        self._results.append(AggResult(key=cur_k, state=cur_st))

    def next(self) -> Optional[AggResult]:
        if self._cursor >= len(self._results):
            return None
        res = self._results[self._cursor]
        self._cursor += 1
        return res

    def close(self) -> None:
        for rf in self._run_files:
            rf.cleanup()
        self._run_files.clear()
        self._results.clear()
        self.mem.reset()
