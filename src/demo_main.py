from __future__ import annotations
import argparse
import csv
import math
import os
import sys
import time
from typing import Dict, List, Tuple

# Ensure project root is on sys.path when invoked as `python3 src/demo_main.py`
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.core.models import AggResult, AggState, KeyType, MemoryManager, MetricsCollector, TupleRecord
from src.operators.hash_agg import HashAggOperator
from src.operators.new_in_sort_agg import NewInSortAggOperator
from src.operators.sort_stream_agg import SortStreamAggOperator
from src.operators.sort_trad_early_agg import SortTraditionalEarlyAggOperator


def load_csv(path: str) -> List[TupleRecord]:
    records: List[TupleRecord] = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        _ = next(reader, None)  # skip header
        for row in reader:
            if len(row) < 2:
                continue
            key = tuple(row[:-1])
            val = float(row[-1])
            records.append(TupleRecord(key=key, value=val))
    return records


def compute_ground_truth(records: List[TupleRecord], mode: str) -> Dict[KeyType, AggState]:
    gt: Dict[KeyType, AggState] = {}
    distinct_only = (mode == "distinct")
    for r in records:
        if r.key not in gt:
            st = AggState()
            st.update(0.0 if distinct_only else r.value)
            gt[r.key] = st
        elif not distinct_only:
            gt[r.key].update(r.value)
    return gt


def verify_results(results: List[AggResult], gt: Dict[KeyType, AggState], mode: str) -> Tuple[bool, bool]:
    if len(results) != len(gt):
        return False, False
    seen = set()
    for res in results:
        if res.key not in gt or res.key in seen:
            return False, False
        seen.add(res.key)
        if mode == "groupby":
            exp = gt[res.key]
            if (
                res.state.count_val != exp.count_val
                or not math.isclose(res.state.sum_val, exp.sum_val, rel_tol=1e-6, abs_tol=1e-6)
                or not math.isclose(res.state.min_val, exp.min_val, rel_tol=1e-6, abs_tol=1e-6)
                or not math.isclose(res.state.max_val, exp.max_val, rel_tol=1e-6, abs_tol=1e-6)
            ):
                return False, False
    is_sorted = all(results[i].key <= results[i + 1].key for i in range(len(results) - 1))
    return True, is_sorted


def theoretical_complexity(op_name: str, I: int, O: int, M_tuples: int, F: int) -> str:
    if "HashAgg" in op_name:
        if O <= M_tuples:
            return "0 I/O (O<=M); CPU: N*K hash"
        return f"Spill ~ log_{F}(O/M)*I (skew/misest. risk)"
    if "SortStreamAgg" in op_name:
        if I <= M_tuples:
            return "0 I/O (I<=M); O(I log I)"
        return f"Spill ~ log_{F}(I/M)*I"
    if "SortTradEarlyAgg" in op_name:
        if I <= M_tuples:
            return "0 I/O (I<=M); O(I log I)"
        return f"Spill ~ log_{F}(O/M)*I + (I-O)/(F-1)"
    # NewInSortAgg (New)
    if O <= M_tuples:
        return "0 I/O (O<=M, Sorted); OVC/short-circuit"
    return f"EarlyAgg + WideMerge ~ log_{F}(O/M)*I (1-pass)"


def run_benchmark(
    input_path: str,
    mode: str,
    mem_pages: int,
    page_size: int,
    est_groups: int,
    title: str = "",
) -> None:
    records = load_csv(input_path)
    gt = compute_ground_truth(records, mode)
    tuple_bytes = 64
    M_bytes = mem_pages * page_size
    M_tuples = max(1, M_bytes // tuple_bytes)
    F = max(2, mem_pages)
    I, O = len(records), len(gt)

    if title:
        print(f"\n=== {title} ===")
    print(f"Input: {input_path} | Mode: {mode.upper()} | I={I} rows, O={O} groups")
    print(f"Budget: M={M_bytes}B ({M_tuples} tuples), P={page_size}B, F={F}, EstGroups={est_groups}")
    print("-" * 124)
    print(
        f"{'Operator':<24} | {'OK':>3} | {'Sort':>4} | {'Time(ms)':>8} | "
        f"{'Pages R/W':>11} | {'KeyComps':>9} | {'ColAccess':>10} | {'Theoretical Complexity'}"
    )
    print("-" * 124)

    op_classes = [
        HashAggOperator,
        SortStreamAggOperator,
        SortTraditionalEarlyAggOperator,
        NewInSortAggOperator,
    ]

    for cls in op_classes:
        mem = MemoryManager(budget_bytes=M_bytes, page_size=page_size, tuple_bytes=tuple_bytes)
        metrics = MetricsCollector()
        op = cls(records, mem, metrics, mode=mode, estimated_groups=est_groups)

        t0 = time.perf_counter()
        op.open()
        out: List[AggResult] = []
        while True:
            item = op.next()
            if item is None:
                break
            out.append(item)
        op.close()
        metrics.execution_time_ms = (time.perf_counter() - t0) * 1000.0

        ok, is_sorted = verify_results(out, gt, mode)
        rw = f"{metrics.pages_read}/{metrics.pages_written}"
        theory = theoretical_complexity(op.name, I, O, M_tuples, F)
        print(
            f"{op.name:<24} | {'YES' if ok else 'NO':>3} | {'YES' if is_sorted else 'NO':>4} | "
            f"{metrics.execution_time_ms:>8.2f} | {rw:>11} | {metrics.key_comparisons:>9} | "
            f"{metrics.column_accesses:>10} | {theory}"
        )


def main():
    parser = argparse.ArgumentParser(description="Project 8: Sort-Based Aggregation Engine (Python Demo)")
    parser.add_argument("--input", help="Path to input CSV file")
    parser.add_argument("--mode", choices=["groupby", "distinct"], default="groupby")
    parser.add_argument("--mem-pages", type=int, default=8, help="Memory budget in pages")
    parser.add_argument("--page-size", type=int, default=1024, help="Page size in bytes")
    parser.add_argument("--est-groups", type=int, default=50, help="Optimizer estimated distinct groups")
    parser.add_argument("--run-all-scenarios", action="store_true", help="Run all 3 report demo scenarios")
    args = parser.parse_args()

    if args.run_all_scenarios:
        run_benchmark(
            os.path.join(ROOT_DIR, "data", "scenario_a_small_groups.csv"),
            mode=args.mode,
            mem_pages=8,
            page_size=1024,
            est_groups=50,
            title="Scenario A: Small Group Count (O <= M) — Zero-Spill vs. Full Sort",
        )
        run_benchmark(
            os.path.join(ROOT_DIR, "data", "scenario_b_skew_underest.csv"),
            mode=args.mode,
            mem_pages=8,
            page_size=1024,
            est_groups=20,
            title="Scenario B: Skewed Data & Underestimated Cardinality (O > M)",
        )
        run_benchmark(
            os.path.join(ROOT_DIR, "data", "scenario_c_overest.csv"),
            mode=args.mode,
            mem_pages=10,
            page_size=1024,
            est_groups=10000,
            title="Scenario C: Overestimated Cardinality (O <= M, EstGroups >> O)",
        )
    else:
        if not args.input:
            parser.error("Provide --input <csv_path> or use --run-all-scenarios.")
        run_benchmark(args.input, args.mode, args.mem_pages, args.page_size, args.est_groups)


if __name__ == "__main__":
    main()
