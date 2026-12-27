from __future__ import annotations
import heapq
from typing import Iterator, List, Optional, Tuple
from src.core.btree import InMemoryBTree
from src.core.models import (
    AggResult,
    AggState,
    InstrumentedComparator,
    KeyType,
    PagedRunFile,
)
from src.core.operator import AbstractAggOperator


class NewInSortAggOperator(AbstractAggOperator):
    """New In-Sort Aggregation (New) — Do, Graefe, & Naughton (Google F1 Query).

    Core innovations:
    1. Early Aggregation (New) via In-Memory B-Tree:
       - Hit updates aggregate in-place (zero memory growth, absorbs skew in RAM).
       - Zero disk I/O when O <= M while still outputting sorted keys.
       - Flushes sorted leaf runs when O > M.
    2. Wide Merging (New) in Final Merge Pass:
       - Single shared input buffer page P across all R runs.
       - Accumulating B-Tree + Forecasting Priority Queue (tracking max key per run page).
       - Sliding-window eviction: keys K < K_min are finalized immediately in 1 pass.
    3. CPU Optimization (New): Short-circuit comparison & Offset-Value Coding (OVC).
    """

    name = "NewInSortAgg (New)"
    guarantees_sorted_output = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.comp = InstrumentedComparator(self.metrics, use_ovc=True)
        self._results: List[AggResult] = []
        self._cursor: int = 0
        self._run_files: List[PagedRunFile] = []

    def _wide_merge(self, runs: List[PagedRunFile]) -> List[AggResult]:
        """Single-pass Wide Merging using 1 shared input buffer + Forecasting PQ + B-Tree."""
        self.mem.reset()
        # Allocate 1 shared input buffer page P
        self.mem.allocate(self.mem.page_size, self.metrics)

        accum_tree = InMemoryBTree(self.comp, order=32)
        run_iters: List[Iterator[List[Tuple[KeyType, AggState]]]] = [rf.iter_pages() for rf in runs]
        # Forecasting Priority Queue: (max_key_of_loaded_page, run_idx)
        forecast_pq: List[Tuple[KeyType, int]] = []
        finalized: List[AggResult] = []

        def load_next_page(run_idx: int) -> None:
            page = next(run_iters[run_idx], None)
            if page is None:
                return
            for k, st in page:
                inserted = accum_tree.upsert_state(k, st, distinct_only=self.distinct_only)
                if inserted:
                    self.mem.allocate(self.mem.tuple_bytes, self.metrics)
            max_key_in_page = page[-1][0]
            heapq.heappush(forecast_pq, (max_key_in_page, run_idx))

        # Initial load: 1 page per run through the single shared input buffer
        for r_idx in range(len(runs)):
            load_next_page(r_idx)

        # Sliding-window merge loop
        while forecast_pq:
            k_min, next_run_idx = heapq.heappop(forecast_pq)
            # Evict and emit all keys K < k_min (guaranteed no further occurrences in any run)
            evicted = accum_tree.evict_less_than(k_min)
            for k, st in evicted:
                finalized.append(AggResult(key=k, state=st))
                self.mem.release(self.mem.tuple_bytes)
            # Read next page from the run that held k_min into the shared buffer
            load_next_page(next_run_idx)

        # Flush remaining finalized keys in sorted order
        for k, st in accum_tree.evict_less_than(None):
            finalized.append(AggResult(key=k, state=st))
            self.mem.release(self.mem.tuple_bytes)

        return finalized

    def open(self) -> None:
        self.mem.reset()
        self._results = []
        self._cursor = 0
        self._run_files = []

        btree = InMemoryBTree(self.comp, order=32)
        spilled = False

        # Phase 1: Early Aggregation (New) during Run Generation
        for rec in self.input_stream:
            inserted = btree.upsert_value(rec.key, rec.value, distinct_only=self.distinct_only)
            if inserted:
                within = self.mem.allocate(self.mem.tuple_bytes, self.metrics)
                if not within:
                    # Flush-and-Clear sorted run from B-Tree leaves
                    spilled = True
                    rf = PagedRunFile(self.mem.page_size, self.mem.tuples_per_page, self.metrics)
                    rf.write_records(btree.items_sorted())
                    self._run_files.append(rf)
                    btree.clear()
                    self.mem.reset()

        if not spilled:
            # No-Spill Regime (O <= M): 0 Disk I/O, already sorted!
            self._results = [AggResult(key=k, state=st) for k, st in btree.items_sorted()]
            btree.clear()
            return

        if btree.size > 0:
            rf = PagedRunFile(self.mem.page_size, self.mem.tuples_per_page, self.metrics)
            rf.write_records(btree.items_sorted())
            self._run_files.append(rf)
            btree.clear()
            self.mem.reset()

        # Phase 2: Wide Merging (New) across all R runs in a single pass
        self._results = self._wide_merge(self._run_files)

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
