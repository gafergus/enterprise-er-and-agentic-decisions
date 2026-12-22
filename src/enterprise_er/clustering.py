"""Graph Clustering (Constrained Correlation Clustering), Golden Record Survivorship & Lineage."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any

from enterprise_er.config import ERConfig
from enterprise_er.data_febrl import PatientRecord
from enterprise_er.normalize import NormalizedRecord
from enterprise_er.scoring import PairScore, score_pair


@dataclass
class GoldenCluster:
    golden_id: str
    member_rec_ids: list[str]
    golden_record: dict[str, str]
    merge_edges: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _select_survivor(values: list[str]) -> str:
    non_empty = [v.strip() for v in values if v and v.strip()]
    if not non_empty:
        return ""
    counts = Counter(non_empty)
    # Most frequent, tie-broken by longest (most complete) string
    return sorted(counts.items(), key=lambda kv: (kv[1], len(kv[0]), kv[0]), reverse=True)[0][0]


def build_golden_record(members: list[PatientRecord]) -> dict[str, str]:
    fields = (
        "given_name", "surname", "street_number", "address_1",
        "address_2", "suburb", "postcode", "state", "date_of_birth", "soc_sec_id",
    )
    return {f: _select_survivor([getattr(m, f) for m in members]) for f in fields}


def cluster_records(
    raw_records: list[PatientRecord],
    norm_records: list[NormalizedRecord],
    matched_edges: list[tuple[int, int, PairScore]],
    config: ERConfig,
) -> tuple[list[GoldenCluster], dict[str, str]]:
    """Cluster matched pairs into Golden Entities with optional anti-chain-merge guard.

    Returns:
        (clusters, rec_id_to_golden_id)
    """
    n = len(raw_records)
    # Sort edges highest-confidence first (greedy constrained agglomerative clustering)
    sorted_edges = sorted(matched_edges, key=lambda e: e[2].probability, reverse=True)

    parent = list(range(n))
    comp_members: dict[int, list[int]] = {i: [i] for i in range(n)}
    comp_edges: dict[int, list[dict[str, Any]]] = defaultdict(list)

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j, ps in sorted_edges:
        ri, rj = find(i), find(j)
        if ri == rj:
            comp_edges[ri].append(
                {"a": ps.rec_id_a, "b": ps.rec_id_b, "prob": ps.probability, "rules": ps.rules_fired}
            )
            continue

        # Anti-chain-merge constraint: verify no hard-conflict veto exists between components
        if config.clustering.prevent_transitive_chain_merges:
            conflict = False
            for mi in comp_members[ri]:
                for mj in comp_members[rj]:
                    check = score_pair(norm_records[mi], norm_records[mj], config)
                    if "HARD_VETO_SSN_AND_DOB_CONFLICT" in check.rules_fired:
                        conflict = True
                        break
                    if check.probability < config.clustering.min_internal_edge_score:
                        conflict = True
                        break
                if conflict:
                    break
            if conflict:
                continue

        # Merge smaller component into larger
        if len(comp_members[ri]) < len(comp_members[rj]):
            ri, rj = rj, ri
        parent[rj] = ri
        comp_members[ri].extend(comp_members[rj])
        del comp_members[rj]
        comp_edges[ri].extend(comp_edges.pop(rj, []))
        comp_edges[ri].append(
            {"a": ps.rec_id_a, "b": ps.rec_id_b, "prob": ps.probability, "rules": ps.rules_fired}
        )

    clusters: list[GoldenCluster] = []
    rec_to_golden: dict[str, str] = {}
    for cid, (root, idxs) in enumerate(sorted(comp_members.items()), start=1):
        gid = f"EMPI-{cid:06d}"
        members = [raw_records[k] for k in sorted(idxs)]
        member_ids = [m.rec_id for m in members]
        for mid in member_ids:
            rec_to_golden[mid] = gid
        clusters.append(
            GoldenCluster(
                golden_id=gid,
                member_rec_ids=member_ids,
                golden_record=build_golden_record(members),
                merge_edges=comp_edges.get(root, []),
            )
        )

    return clusters, rec_to_golden
