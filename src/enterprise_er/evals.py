"""Progressive Evaluation & Safety-Layer Ablation Harness for Healthcare ER.

Implements:
- Progressive v0 (rules-only) -> v1 (multi-pass blocking + 3-engine scorer) -> v2 (+ anti-chain-merge clustering)
- Exact Precision, Recall, F1, False-Merge (Overlay) Rate, Pair Reduction Ratio, Throughput (rec/s)
- Paired McNemar significance test (v2 vs v0)
- Ablation study switching each blocking pass and scoring engine off in turn
- Hash-chained eval audit trail (`runs/er_eval_trail.jsonl`)
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from enterprise_er.blocking import MultiPassBlocker
from enterprise_er.clustering import cluster_records
from enterprise_er.config import BlockingPassConfig, ERConfig, load_config
from enterprise_er.data_febrl import PatientRecord, load_febrl_dataset
from enterprise_er.normalize import normalize_record
from enterprise_er.scoring import score_pair


def _ground_truth_pairs(records: list[PatientRecord]) -> set[tuple[str, str]]:
    by_ent: dict[str, list[str]] = {}
    for r in records:
        if r.entity_id:
            by_ent.setdefault(r.entity_id, []).append(r.rec_id)
    pairs: set[tuple[str, str]] = set()
    for ids in by_ent.values():
        ids = sorted(ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pairs.add((ids[i], ids[j]))
    return pairs


def _predicted_pairs(rec_to_golden: dict[str, str]) -> set[tuple[str, str]]:
    by_g: dict[str, list[str]] = {}
    for rid, gid in rec_to_golden.items():
        by_g.setdefault(gid, []).append(rid)
    pairs: set[tuple[str, str]] = set()
    for ids in by_g.values():
        ids = sorted(ids)
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pairs.add((ids[i], ids[j]))
    return pairs


def mcnemar_p_value(b: int, c: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum binomial tail P(X <= k) * 2
    tail = sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1))
    return min(1.0, 2.0 * tail)


def evaluate_config(records: list[PatientRecord], cfg: ERConfig, label: str) -> tuple[dict[str, Any], set[tuple[str, str]]]:
    t0 = time.perf_counter()
    norm = [normalize_record(r) for r in records]
    blocker = MultiPassBlocker(cfg.blocking)
    cand_pairs, bstats = blocker.generate_candidate_pairs(norm)

    matched_edges = []
    gray_count = 0
    for i, j in cand_pairs:
        ps = score_pair(norm[i], norm[j], cfg)
        if ps.decision == "AUTO_MERGE":
            matched_edges.append((i, j, ps))
        elif ps.decision == "GRAY_ZONE":
            gray_count += 1

    clusters, rec_to_gid = cluster_records(records, norm, matched_edges, cfg)
    elapsed = time.perf_counter() - t0

    gt = _ground_truth_pairs(records)
    pred = _predicted_pairs(rec_to_gid)
    tp = len(gt & pred)
    fp = len(pred - gt)
    fn = len(gt - pred)

    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    f1 = 2 * precision * recall / max(1e-9, precision + recall)
    false_merge_rate = fp / max(1, len(pred))

    result = {
        "label": label,
        "config_hash": cfg.content_hash(),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "false_merge_rate": round(false_merge_rate, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "gray_zone": gray_count,
        "pair_reduction": round(bstats.pair_reduction_ratio, 5),
        "rec_per_sec": round(len(records) / max(1e-6, elapsed), 1),
        "clusters": len(clusters),
    }
    return result, pred


def append_eval_trail(record: dict[str, Any], trail_path: Path = Path("runs/er_eval_trail.jsonl")) -> None:
    trail_path.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = "GENESIS"
    if trail_path.exists():
        lines = [ln for ln in trail_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if lines:
            prev_hash = json.loads(lines[-1])["entry_hash"]
    entry = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "prev_hash": prev_hash,
        "payload": record,
    }
    canonical = json.dumps(entry, sort_keys=True, separators=(",", ":"))
    entry["entry_hash"] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    with trail_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def run_progressive_eval(max_records: int = 800) -> list[dict[str, Any]]:
    records, src = load_febrl_dataset(max_records=max_records)
    base_cfg = load_config("config/er_config.yaml")

    # v0: Single-pass blocking + exact rules only
    cfg_v0 = copy.deepcopy(base_cfg)
    cfg_v0.version = "0.1.0-baseline"
    cfg_v0.blocking.enabled_passes = [
        BlockingPassConfig(name="phonetic_surname_dob_year", fields=["surname_soundex", "dob_year"])
    ]
    cfg_v0.fuzzy.enabled = False
    cfg_v0.fellegi_sunter.enabled = False
    cfg_v0.clustering.prevent_transitive_chain_merges = False

    # v1: Multi-pass blocking + 3-engine scorer (no anti-chain-merge guard)
    cfg_v1 = copy.deepcopy(base_cfg)
    cfg_v1.version = "1.0.0-3engine"
    cfg_v1.clustering.prevent_transitive_chain_merges = False

    # v2: Full compiled production config (+ anti-chain-merge constrained clustering)
    cfg_v2 = copy.deepcopy(base_cfg)
    cfg_v2.version = "2.0.0-production"

    print(f"=== Healthcare ER Progressive Evaluation ({src}, {len(records)} records) ===")
    results = []
    preds = {}
    for lbl, c in [("er-v0 (rules baseline)", cfg_v0), ("er-v1 (multi-block+3eng)", cfg_v1), ("er-v2 (full+constrained)", cfg_v2)]:
        res, pred = evaluate_config(records, c, lbl)
        results.append(res)
        preds[lbl] = pred
        append_eval_trail(res)
        print(
            f"  {lbl:26s} | P={res['precision']:.4f} R={res['recall']:.4f} F1={res['f1']:.4f} | "
            f"OverlayRate={res['false_merge_rate']:.4f} | PairRed={res['pair_reduction']:.2%} | {res['rec_per_sec']:.0f} rec/s"
        )

    gt = _ground_truth_pairs(records)
    p0 = preds["er-v0 (rules baseline)"]
    p2 = preds["er-v2 (full+constrained)"]
    # Discordant pairs on true positives
    b = len((gt & p2) - p0)  # v2 right, v0 wrong
    c = len((gt & p0) - p2)  # v0 right, v2 wrong
    pval = mcnemar_p_value(b, c)
    print(f"\nPaired McNemar (v2 vs v0 on true matches): v2_only={b}, v0_only={c}, p={pval:.2e}")
    return results


def run_ablation(max_records: int = 800) -> list[dict[str, Any]]:
    records, src = load_febrl_dataset(max_records=max_records)
    base_cfg = load_config("config/er_config.yaml")

    variants: list[tuple[str, ERConfig]] = [("Full (none switched off)", copy.deepcopy(base_cfg))]

    no_rules = copy.deepcopy(base_cfg)
    no_rules.rules.enabled = False
    variants.append(("Without Rules Engine", no_rules))

    no_fuzzy = copy.deepcopy(base_cfg)
    no_fuzzy.fuzzy.enabled = False
    variants.append(("Without Fuzzy Engine", no_fuzzy))

    no_fs = copy.deepcopy(base_cfg)
    no_fs.fellegi_sunter.enabled = False
    variants.append(("Without Fellegi-Sunter", no_fs))

    no_lsh = copy.deepcopy(base_cfg)
    no_lsh.blocking.enabled_passes = [p for p in no_lsh.blocking.enabled_passes if p.name != "lsh_name_address"]
    variants.append(("Without LSH Blocking", no_lsh))

    print(f"=== Healthcare ER Layer Ablation ({src}, {len(records)} records) ===")
    rows = []
    for lbl, cfg in variants:
        res, _ = evaluate_config(records, cfg, lbl)
        rows.append(res)
        print(
            f"  {lbl:26s} | P={res['precision']:.4f} R={res['recall']:.4f} F1={res['f1']:.4f} | "
            f"OverlayRate={res['false_merge_rate']:.4f}"
        )
    return rows


def main() -> None:
    p = argparse.ArgumentParser(description="Healthcare ER Progressive Evals & Ablation.")
    p.add_argument("--mode", choices=["progressive", "ablation"], default="progressive")
    p.add_argument("--max-records", type=int, default=800)
    args = p.parse_args()
    if args.mode == "progressive":
        run_progressive_eval(args.max_records)
    else:
        run_ablation(args.max_records)


if __name__ == "__main__":
    main()
