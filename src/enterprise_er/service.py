"""Single Point of Access: Unified EntityResolutionService powering both REST API and MCP."""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from enterprise_er.blocking import BlockingStats, MultiPassBlocker
from enterprise_er.clustering import GoldenCluster, cluster_records
from enterprise_er.config import ERConfig, load_config
from enterprise_er.data_febrl import PatientRecord, load_febrl_dataset
from enterprise_er.normalize import NormalizedRecord, normalize_record
from enterprise_er.scoring import PairScore, score_pair


class EntityResolutionService:
    """High-throughput in-memory ER service backed by compiled `er_config.yaml`."""

    def __init__(self, config: ERConfig) -> None:
        self.config = config
        self.raw_records: list[PatientRecord] = []
        self.norm_records: list[NormalizedRecord] = []
        self.blocker = MultiPassBlocker(config.blocking)
        self.clusters: dict[str, GoldenCluster] = {}
        self.rec_to_golden: dict[str, str] = {}
        self.gray_zone_queue: list[PairScore] = []
        self.blocking_stats: BlockingStats | None = None
        self.last_build_seconds: float = 0.0
        self.dataset_source: str = ""

    @classmethod
    def from_febrl(
        cls,
        config_path: str | Path = "config/er_config.yaml",
        max_records: int = 800,
        allow_network: bool = True,
    ) -> "EntityResolutionService":
        cfg = load_config(config_path)
        svc = cls(cfg)
        records, src = load_febrl_dataset(max_records=max_records, allow_network=allow_network)
        svc.dataset_source = src
        svc.index_batch(records)
        return svc

    def index_batch(self, records: list[PatientRecord]) -> dict[str, Any]:
        """Run full high-throughput batch ER: normalize -> block -> score -> cluster -> survive."""
        t0 = time.perf_counter()
        self.raw_records = list(records)
        self.norm_records = [normalize_record(r) for r in self.raw_records]
        cand_pairs, stats = self.blocker.generate_candidate_pairs(self.norm_records)
        self.blocking_stats = stats

        matched_edges: list[tuple[int, int, PairScore]] = []
        self.gray_zone_queue = []

        for i, j in cand_pairs:
            ps = score_pair(self.norm_records[i], self.norm_records[j], self.config)
            if ps.decision == "AUTO_MERGE":
                matched_edges.append((i, j, ps))
            elif ps.decision == "GRAY_ZONE":
                self.gray_zone_queue.append(ps)

        cluster_list, rec_to_gid = cluster_records(
            self.raw_records, self.norm_records, matched_edges, self.config
        )
        self.clusters = {c.golden_id: c for c in cluster_list}
        self.rec_to_golden = rec_to_gid
        self.last_build_seconds = time.perf_counter() - t0
        return self.stats()

    def resolve_incoming(self, record: dict[str, Any]) -> dict[str, Any]:
        """Resolve a single incoming patient record in O(1)-amortized time via blocking index."""
        t0 = time.perf_counter()
        rec = PatientRecord(
            rec_id=str(record.get("rec_id", "incoming-0")),
            given_name=str(record.get("given_name", "")),
            surname=str(record.get("surname", "")),
            street_number=str(record.get("street_number", "")),
            address_1=str(record.get("address_1", "")),
            address_2=str(record.get("address_2", "")),
            suburb=str(record.get("suburb", "")),
            postcode=str(record.get("postcode", "")),
            state=str(record.get("state", "")),
            date_of_birth=str(record.get("date_of_birth", "")),
            soc_sec_id=str(record.get("soc_sec_id", "")),
        )
        norm = normalize_record(rec)
        cand_indices = self.blocker.query_candidates(norm)

        scored: list[dict[str, Any]] = []
        for idx in cand_indices:
            ps = score_pair(norm, self.norm_records[idx], self.config)
            if ps.decision != "AUTO_REJECT":
                gid = self.rec_to_golden.get(self.raw_records[idx].rec_id, "")
                scored.append(
                    {
                        "candidate_rec_id": self.raw_records[idx].rec_id,
                        "golden_id": gid,
                        "probability": ps.probability,
                        "decision": ps.decision,
                        "rules_fired": ps.rules_fired,
                        "fellegi_sunter_llr": ps.fellegi_sunter_llr,
                        "fuzzy_score": ps.fuzzy_score,
                        "field_similarities": ps.field_similarities,
                    }
                )

        scored.sort(key=lambda m: m["probability"], reverse=True)
        top = scored[0] if scored else None
        action = top["decision"] if top else "CREATE_NEW_GOLDEN_ENTITY"
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "config_hash": self.config.content_hash(),
            "action": action,
            "candidates_checked": len(cand_indices),
            "latency_ms": round(elapsed_ms, 3),
            "best_match": top,
            "top_matches": scored[:5],
        }

    def score_two_records(self, rec_a: dict[str, Any], rec_b: dict[str, Any]) -> dict[str, Any]:
        pa = PatientRecord(
            rec_id=str(rec_a.get("rec_id", "A")),
            given_name=str(rec_a.get("given_name", "")),
            surname=str(rec_a.get("surname", "")),
            street_number=str(rec_a.get("street_number", "")),
            address_1=str(rec_a.get("address_1", "")),
            address_2=str(rec_a.get("address_2", "")),
            suburb=str(rec_a.get("suburb", "")),
            postcode=str(rec_a.get("postcode", "")),
            state=str(rec_a.get("state", "")),
            date_of_birth=str(rec_a.get("date_of_birth", "")),
            soc_sec_id=str(rec_a.get("soc_sec_id", "")),
        )
        pb = PatientRecord(
            rec_id=str(rec_b.get("rec_id", "B")),
            given_name=str(rec_b.get("given_name", "")),
            surname=str(rec_b.get("surname", "")),
            street_number=str(rec_b.get("street_number", "")),
            address_1=str(rec_b.get("address_1", "")),
            address_2=str(rec_b.get("address_2", "")),
            suburb=str(rec_b.get("suburb", "")),
            postcode=str(rec_b.get("postcode", "")),
            state=str(rec_b.get("state", "")),
            date_of_birth=str(rec_b.get("date_of_birth", "")),
            soc_sec_id=str(rec_b.get("soc_sec_id", "")),
        )
        ps = score_pair(normalize_record(pa), normalize_record(pb), self.config)
        return asdict(ps)

    def get_cluster(self, golden_id: str) -> dict[str, Any] | None:
        cluster = self.clusters.get(golden_id)
        return cluster.to_dict() if cluster else None

    def get_lineage(self, rec_id: str) -> dict[str, Any] | None:
        gid = self.rec_to_golden.get(rec_id)
        if not gid:
            return None
        cluster = self.clusters[gid]
        return {
            "rec_id": rec_id,
            "golden_id": gid,
            "cluster_size": len(cluster.member_rec_ids),
            "member_rec_ids": cluster.member_rec_ids,
            "merge_edges": cluster.merge_edges,
            "golden_record": cluster.golden_record,
        }

    def stats(self) -> dict[str, Any]:
        return {
            "config_version": self.config.version,
            "config_hash": self.config.content_hash(),
            "dataset_source": self.dataset_source,
            "total_records": len(self.raw_records),
            "golden_entities": len(self.clusters),
            "gray_zone_pairs": len(self.gray_zone_queue),
            "build_seconds": round(self.last_build_seconds, 4),
            "records_per_sec": round(len(self.raw_records) / max(1e-6, self.last_build_seconds), 1),
            "blocking": asdict(self.blocking_stats) if self.blocking_stats else None,
            "llm_calls_in_production": 0,
        }
