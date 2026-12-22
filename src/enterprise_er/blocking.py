"""Multi-pass O(N) Blocking / Indexing for 100M+ scale Entity Resolution.

Avoids O(N^2) Cartesian comparisons by partitioning records into small inverted-index
blocks across multiple orthogonal blocking passes (phonetic, postcode, SSN-fragment, LSH).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from enterprise_er.config import BlockingConfig
from enterprise_er.normalize import NormalizedRecord


@dataclass
class BlockingStats:
    total_records: int
    cartesian_pairs: int
    candidate_pairs: int
    pair_reduction_ratio: float
    passes_used: list[str]


class MultiPassBlocker:
    """In-memory inverted index supporting batch blocking and O(1) online record lookup."""

    def __init__(self, config: BlockingConfig) -> None:
        self.config = config
        self.index: dict[tuple[str, str], list[int]] = defaultdict(list)

    def _keys_for_record(self, rec: NormalizedRecord) -> list[tuple[str, str]]:
        keys: list[tuple[str, str]] = []
        for bpass in self.config.enabled_passes:
            parts = [rec.blocking_value(f) for f in bpass.fields]
            if all(parts):
                keys.append((bpass.name, "|".join(parts)))
        return keys

    def build_index(self, records: list[NormalizedRecord]) -> None:
        self.index.clear()
        for idx, rec in enumerate(records):
            for key in self._keys_for_record(rec):
                bucket = self.index[key]
                if len(bucket) < self.config.max_block_size:
                    bucket.append(idx)

    def query_candidates(self, rec: NormalizedRecord) -> set[int]:
        """O(1)-amortized lookup of candidate record indices for an incoming record."""
        cands: set[int] = set()
        for key in self._keys_for_record(rec):
            cands.update(self.index.get(key, ()))
        return cands

    def generate_candidate_pairs(
        self,
        records: list[NormalizedRecord],
    ) -> tuple[set[tuple[int, int]], BlockingStats]:
        """Generate deduplicated candidate index pairs (i < j) across all blocking passes."""
        self.build_index(records)
        pairs: set[tuple[int, int]] = set()
        for bucket in self.index.values():
            n = len(bucket)
            if n < 2:
                continue
            for a in range(n):
                ia = bucket[a]
                for b in range(a + 1, n):
                    ib = bucket[b]
                    pairs.add((ia, ib) if ia < ib else (ib, ia))

        n_rec = len(records)
        cartesian = n_rec * (n_rec - 1) // 2
        reduction = 1.0 - (len(pairs) / cartesian) if cartesian > 0 else 1.0
        stats = BlockingStats(
            total_records=n_rec,
            cartesian_pairs=cartesian,
            candidate_pairs=len(pairs),
            pair_reduction_ratio=reduction,
            passes_used=[p.name for p in self.config.enabled_passes],
        )
        return pairs, stats
