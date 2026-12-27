import os
import sys
import unittest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.core.models import MemoryManager, MetricsCollector, TupleRecord
from src.demo_main import compute_ground_truth, verify_results
from src.operators.hash_agg import HashAggOperator
from src.operators.new_in_sort_agg import NewInSortAggOperator
from src.operators.sort_stream_agg import SortStreamAggOperator
from src.operators.sort_trad_early_agg import SortTraditionalEarlyAggOperator

ALL_OPS = [
    HashAggOperator,
    SortStreamAggOperator,
    SortTraditionalEarlyAggOperator,
    NewInSortAggOperator,
]


def _make_sample_records(n_rows=400, n_groups=30):
    return [
        TupleRecord(key=(f"R{i % 3}", f"C{i % n_groups:03d}"), value=float((i % 17) + 1))
        for i in range(n_rows)
    ]


class TestAggregationOperators(unittest.TestCase):
    def test_all_operators_correctness_and_order(self):
        records = _make_sample_records(n_rows=400, n_groups=30)
        for mode in ("groupby", "distinct"):
            gt = compute_ground_truth(records, mode)
            for mem_pages in (4, 32):
                for op_cls in ALL_OPS:
                    with self.subTest(op=op_cls.name, mode=mode, mem_pages=mem_pages):
                        mem = MemoryManager(budget_bytes=mem_pages * 512, page_size=512, tuple_bytes=64)
                        metrics = MetricsCollector()
                        op = op_cls(records, mem, metrics, mode=mode, estimated_groups=15)
                        op.open()
                        out = []
                        while True:
                            item = op.next()
                            if item is None:
                                break
                            out.append(item)
                        op.close()

                        ok, is_sorted = verify_results(out, gt, mode)
                        self.assertTrue(ok, f"{op.name} failed correctness check")
                        if op.guarantees_sorted_output:
                            self.assertTrue(is_sorted, f"{op.name} output must be sorted")

    def test_new_in_sort_zero_io_when_o_le_m(self):
        records = _make_sample_records(n_rows=600, n_groups=20)
        mem = MemoryManager(budget_bytes=8 * 512, page_size=512, tuple_bytes=64)
        metrics = MetricsCollector()
        op = NewInSortAggOperator(records, mem, metrics, mode="groupby")
        op.open()
        while op.next() is not None:
            pass
        op.close()
        self.assertEqual(metrics.pages_read, 0)
        self.assertEqual(metrics.pages_written, 0)


if __name__ == "__main__":
    unittest.main()
