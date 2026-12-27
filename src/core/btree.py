from __future__ import annotations
from typing import List, Optional, Tuple
from src.core.models import AggState, InstrumentedComparator, KeyType


class _BTreeNode:
    def __init__(self, leaf: bool = True):
        self.leaf = leaf
        self.keys: List[KeyType] = []
        self.values: List[AggState] = []  # populated on leaves
        self.children: List["_BTreeNode"] = []  # populated on internal nodes


class InMemoryBTree:
    """In-Memory B-Tree for Early Aggregation (New) and Wide Merging (New).

    Supports:
    - Hit: in-place aggregate update (no extra memory growth)
    - Miss: key insertion with node splitting
    - Ordered leaf scan (Flush-and-Clear)
    - Sliding-window eviction of keys < threshold (Wide Merging)
    """

    def __init__(self, comparator: InstrumentedComparator, order: int = 32):
        self.comp = comparator
        self.order = max(4, order)
        self.root = _BTreeNode(leaf=True)
        self.size = 0

    def _binary_search(self, keys: List[KeyType], target: KeyType) -> Tuple[int, bool]:
        lo, hi = 0, len(keys) - 1
        lcp_lo, lcp_hi = 0, 0
        while lo <= hi:
            mid = (lo + hi) // 2
            # Safe OVC / prefix-skipping: every key in [lo, hi] shares at least min(lcp_lo, lcp_hi) columns
            safe_prefix = min(lcp_lo, lcp_hi) if self.comp.use_ovc else 0
            c, match_col = self.comp.compare_with_lcp(target, keys[mid], start_col=safe_prefix)
            if c == 0:
                return mid, True
            if c < 0:
                hi = mid - 1
                lcp_hi = match_col
            else:
                lo = mid + 1
                lcp_lo = match_col
        return lo, False

    def upsert_value(self, key: KeyType, value: float, distinct_only: bool = False) -> bool:
        """Returns True if a NEW key was inserted (Miss), False if existing key updated (Hit)."""
        state = AggState()
        state.update(0.0 if distinct_only else value)
        return self.upsert_state(key, state, distinct_only=distinct_only)

    def upsert_state(self, key: KeyType, state: AggState, distinct_only: bool = False) -> bool:
        """Merge an AggState into the B-Tree. Returns True on Miss (new key), False on Hit."""
        inserted = self._insert_nonfull_or_update(self.root, key, state, distinct_only)
        if inserted and len(self.root.keys) >= self.order:
            old_root = self.root
            new_root = _BTreeNode(leaf=False)
            new_root.children.append(old_root)
            self._split_child(new_root, 0)
            self.root = new_root
        return inserted

    def _insert_nonfull_or_update(
        self, node: _BTreeNode, key: KeyType, state: AggState, distinct_only: bool
    ) -> bool:
        idx, found = self._binary_search(node.keys, key)
        if node.leaf:
            if found:
                if not distinct_only:
                    node.values[idx].merge(state)
                return False
            node.keys.insert(idx, key)
            node.values.insert(idx, state)
            self.size += 1
            return True

        child_idx = idx + 1 if found else idx
        child = node.children[child_idx]
        inserted = self._insert_nonfull_or_update(child, key, state, distinct_only)
        if inserted and len(child.keys) >= self.order:
            self._split_child(node, child_idx)
        return inserted

    def _split_child(self, parent: _BTreeNode, child_idx: int) -> None:
        child = parent.children[child_idx]
        mid = len(child.keys) // 2
        sibling = _BTreeNode(leaf=child.leaf)

        if child.leaf:
            sibling.keys = child.keys[mid:]
            sibling.values = child.values[mid:]
            child.keys = child.keys[:mid]
            child.values = child.values[:mid]
            sep_key = sibling.keys[0]
        else:
            sep_key = child.keys[mid]
            sibling.keys = child.keys[mid + 1 :]
            sibling.children = child.children[mid + 1 :]
            child.keys = child.keys[:mid]
            child.children = child.children[: mid + 1]

        parent.keys.insert(child_idx, sep_key)
        parent.children.insert(child_idx + 1, sibling)

    def items_sorted(self) -> List[Tuple[KeyType, AggState]]:
        out: List[Tuple[KeyType, AggState]] = []
        self._collect_in_order(self.root, out)
        return out

    def _collect_in_order(self, node: _BTreeNode, out: List[Tuple[KeyType, AggState]]) -> None:
        if node.leaf:
            for k, v in zip(node.keys, node.values):
                out.append((k, v))
            return
        for child in node.children:
            self._collect_in_order(child, out)

    def clear(self) -> None:
        self.root = _BTreeNode(leaf=True)
        self.size = 0

    def evict_less_than(self, threshold_key: Optional[KeyType]) -> List[Tuple[KeyType, AggState]]:
        """Sliding-window eviction: extract all keys < threshold_key (or all if None)."""
        all_items = self.items_sorted()
        if threshold_key is None:
            self.clear()
            return all_items

        evicted: List[Tuple[KeyType, AggState]] = []
        remaining: List[Tuple[KeyType, AggState]] = []
        for k, v in all_items:
            if self.comp.compare(k, threshold_key) < 0:
                evicted.append((k, v))
            else:
                remaining.append((k, v))

        if evicted:
            self.clear()
            for k, v in remaining:
                self.upsert_state(k, v)
        return evicted
