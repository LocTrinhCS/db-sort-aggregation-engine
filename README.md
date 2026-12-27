# db-sort-aggregation-engine

[![CI](https://github.com/LocTrinhCS/db-sort-aggregation-engine/actions/workflows/ci.yml/badge.svg)](https://github.com/LocTrinhCS/db-sort-aggregation-engine/actions/workflows/ci.yml)

Python implementation and CLI benchmark suite for **A Sort-Based Aggregation Engine** — based on Do, Graefe, & Naughton (*ACM TODS 47(4), 2022/2023*, Google F1 Query).

Compares four Volcano-style aggregation operators under controlled memory budgets (`M`), page sizes (`P`), merge fan-in (`F`), and cardinality estimation errors:

- **`HashAggOperator` (Old)** — Classic hash aggregation with recursive partitioning on spill.
- **`SortStreamAggOperator` (Old)** — Full external sort followed by streaming group aggregation.
- **`SortTraditionalEarlyAggOperator` (Old)** — Traditional early aggregation during run generation.
- **`NewInSortAggOperator` (New)** — In-memory B-Tree early aggregation + wide merging + OVC/short-circuit key comparisons (achieves **0 I/O** and sorted output when $O \le M$, and minimal 1-pass spill under skew/misestimation).

## Repository Structure

```text
.
├── data/                         # 3 curated benchmark CSV datasets (Scenarios A, B, C)
├── scripts/
│   └── generate_datasets.py      # Deterministic dataset generator for Scenarios A, B, and C
├── src/
│   ├── core/
│   │   ├── models.py             # MemoryManager, MetricsCollector, InstrumentedComparator, PagedRunFile
│   │   ├── btree.py              # Custom InMemoryBTree for early aggregation & wide merging
│   │   └── operator.py           # Volcano iterator base class (open / next / close)
│   ├── operators/
│   │   ├── hash_agg.py
│   │   ├── sort_stream_agg.py
│   │   ├── sort_trad_early_agg.py
│   │   └── new_in_sort_agg.py
│   └── demo_main.py              # CLI benchmark runner (groupby & distinct modes)
├── tests/
│   └── test_operators.py         # Correctness, sort-order, and zero-spill regime tests
└── .github/workflows/ci.yml      # Automated CI across Python 3.11 & 3.12
```

## Quick Start

Zero external dependencies required (pure Python 3.10+ standard library):

```bash
# 1. Run unit tests
python3 -m unittest discover -s tests -v

# 2. Run all 3 curated benchmark scenarios (GROUP BY)
python3 src/demo_main.py --run-all-scenarios --mode groupby

# 3. Run all 3 curated benchmark scenarios (DISTINCT)
python3 src/demo_main.py --run-all-scenarios --mode distinct

# 4. Run on a single custom dataset & memory configuration
python3 src/demo_main.py \
  --input data/scenario_b_skew_underest.csv \
  --mode groupby \
  --mem-pages 8 \
  --page-size 1024 \
  --est-groups 20

# 5. Regenerate datasets (already pre-generated in data/)
python3 scripts/generate_datasets.py
```

## Sample Benchmark Highlights (`GROUP BY`)

| Scenario | Operator | Sorted Output | Pages R/W | Key Comparisons |
|---|---|---:|---:|---:|
| **A — Small Groups** ($O \le M$: 5,000 rows, 40 groups) | `HashAggOperator` (Old) | No | `0 / 0` | `0` |
| | `SortStreamAggOperator` (Old) | Yes | `665 / 665` | `43,600` |
| | `SortTradEarlyAgg` (Old) | Yes | `134 / 134` | `37,021` |
| | **`NewInSortAgg` (New)** | **Yes** | **`0 / 0`** | **`23,450`** |
| **B — Skew & Underestimation** ($O > M$: 6,000 rows, 445 groups) | `HashAggOperator` (Old) | No | `360 / 360` | `0` |
| | `SortStreamAggOperator` (Old) | Yes | `798 / 798` | `51,726` |
| | `SortTradEarlyAgg` (Old) | Yes | `264 / 264` | `47,302` |
| | **`NewInSortAgg` (New)** | **Yes** | **`132 / 132`** | `69,462` |
| **C — Overestimated Cardinality** ($O \le M$, $\text{Est} \gg O$) | `HashAggOperator` (Old) | No | `0 / 0` | `0` |
| | `SortStreamAggOperator` (Old) | Yes | `656 / 656` | `45,088` |
| | `SortTradEarlyAgg` (Old) | Yes | `198 / 198` | `40,820` |
| | **`NewInSortAgg` (New)** | **Yes** | **`0 / 0`** | **`29,683`** |
