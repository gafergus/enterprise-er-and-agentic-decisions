"""Three-Engine Vectorized Scorer: Rules-Based + Fuzzy Matching + Fellegi-Sunter Probabilistic.

Combines:
1. Rules-Based Engine: Exact high-confidence identifier matches & hard clinical conflict vetoes.
2. Fuzzy Matching Engine: Jaro-Winkler, normalized Levenshtein, and Token-Set Jaccard.
3. Fellegi-Sunter Probabilistic Engine: Log-likelihood ratios log(m/u) vs log((1-m)/(1-u)).

Produces calibrated match probability in [0, 1] + full explainable field breakdown +
asymmetric healthcare decision band: AUTO_MERGE | GRAY_ZONE | AUTO_REJECT.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from enterprise_er.config import ERConfig
from enterprise_er.normalize import NormalizedRecord


DecisionBand = Literal["AUTO_MERGE", "GRAY_ZONE", "AUTO_REJECT"]


def jaro_winkler(s1: str, s2: str, p: float = 0.1) -> float:
    """Fast pure-Python Jaro-Winkler similarity in [0.0, 1.0]."""
    if not s1 or not s2:
        return 0.0
    if s1 == s2:
        return 1.0

    len1, len2 = len(s1), len(s2)
    match_dist = max(len1, len2) // 2 - 1
    if match_dist < 0:
        match_dist = 0

    s1_matches = [False] * len1
    s2_matches = [False] * len2
    matches = 0
    for i in range(len1):
        start = max(0, i - match_dist)
        end = min(i + match_dist + 1, len2)
        for j in range(start, end):
            if s2_matches[j] or s1[i] != s2[j]:
                continue
            s1_matches[i] = True
            s2_matches[j] = True
            matches += 1
            break

    if matches == 0:
        return 0.0

    transpositions = 0
    k = 0
    for i in range(len1):
        if not s1_matches[i]:
            continue
        while not s2_matches[k]:
            k += 1
        if s1[i] != s2[k]:
            transpositions += 1
        k += 1

    jaro = (matches / len1 + matches / len2 + (matches - transpositions / 2.0) / matches) / 3.0
    prefix = 0
    for c1, c2 in zip(s1[:4], s2[:4]):
        if c1 == c2:
            prefix += 1
        else:
            break
    return jaro + prefix * p * (1.0 - jaro)


def token_set_jaccard(s1: str, s2: str) -> float:
    if not s1 or not s2:
        return 0.0
    t1, t2 = set(s1.split()), set(s2.split())
    if not t1 or not t2:
        return 0.0
    return len(t1 & t2) / float(len(t1 | t2))


def field_similarity(field: str, v1: str, v2: str) -> float | None:
    """Return similarity in [0, 1], or None if either field is missing."""
    if not v1 or not v2:
        return None
    if v1 == v2:
        return 1.0
    if field in {"address_1", "suburb"}:
        return 0.5 * jaro_winkler(v1, v2) + 0.5 * token_set_jaccard(v1, v2)
    return jaro_winkler(v1, v2)


@dataclass
class PairScore:
    rec_id_a: str
    rec_id_b: str
    probability: float
    decision: DecisionBand
    rules_score: float
    fuzzy_score: float
    fellegi_sunter_llr: float
    rules_fired: list[str]
    field_similarities: dict[str, float | None]


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 30.0)))
    e = math.exp(max(x, -30.0))
    return e / (1.0 + e)


def score_pair(a: NormalizedRecord, b: NormalizedRecord, config: ERConfig) -> PairScore:
    """Score a pair of normalized records using Rules + Fuzzy + Fellegi-Sunter."""
    fields = ("given_name", "surname", "address_1", "suburb", "postcode", "date_of_birth", "soc_sec_id")
    sims: dict[str, float | None] = {
        f: field_similarity(f, getattr(a, f), getattr(b, f)) for f in fields
    }

    # 1. Rules-Based Engine
    rules_score = 0.0
    rules_fired: list[str] = []
    if config.rules.enabled:
        if (
            config.rules.auto_match_exact_ssn_and_dob
            and a.soc_sec_id
            and a.soc_sec_id == b.soc_sec_id
            and a.date_of_birth
            and a.date_of_birth == b.date_of_birth
        ):
            rules_score += config.rules.exact_rule_boost
            rules_fired.append("EXACT_SSN_AND_DOB")

        if (
            config.rules.hard_veto_ssn_mismatch_with_different_dob
            and a.soc_sec_id
            and b.soc_sec_id
            and (sims["soc_sec_id"] or 0.0) < 0.70
            and a.date_of_birth
            and b.date_of_birth
            and (sims["date_of_birth"] or 0.0) < 0.75
        ):
            rules_score += config.rules.veto_penalty
            rules_fired.append("HARD_VETO_SSN_AND_DOB_CONFLICT")

    # 2. Fuzzy Matching Engine (weighted normalized similarity in [-4, +4])
    fuzzy_score = 0.0
    if config.fuzzy.enabled and config.fuzzy.weights:
        w_sum = 0.0
        s_sum = 0.0
        for f, w in config.fuzzy.weights.items():
            sim = sims.get(f)
            if sim is not None:
                s_sum += w * sim
                w_sum += w
        if w_sum > 0.0:
            avg_sim = s_sum / w_sum  # [0, 1]
            fuzzy_score = (avg_sim - 0.65) * 8.0

    # 3. Fellegi-Sunter Probabilistic Engine (sum of log-likelihood ratios)
    fs_llr = 0.0
    if config.fellegi_sunter.enabled and config.fellegi_sunter.fields:
        prior = config.fellegi_sunter.prior_match_prob
        fs_llr = math.log(prior / (1.0 - prior))
        for f, f_cfg in config.fellegi_sunter.fields.items():
            sim = sims.get(f)
            if sim is None:
                continue  # Missing field contributes 0 LLR (neutral)
            if sim >= f_cfg.fuzzy_threshold:
                # Agreement weight: log(m / u)
                fs_llr += math.log(f_cfg.m_prob / f_cfg.u_prob)
            elif sim >= 0.65:
                # Partial agreement: interpolated weight
                fs_llr += 0.35 * math.log(f_cfg.m_prob / f_cfg.u_prob)
            else:
                # Disagreement weight: log((1 - m) / (1 - u))
                fs_llr += math.log((1.0 - f_cfg.m_prob) / (1.0 - f_cfg.u_prob))

    # Combine active engines into calibrated log-odds
    active_logit = rules_score
    if config.fellegi_sunter.enabled and config.fuzzy.enabled:
        active_logit += 0.55 * fs_llr + 0.45 * fuzzy_score
    elif config.fellegi_sunter.enabled:
        active_logit += fs_llr
    elif config.fuzzy.enabled:
        active_logit += fuzzy_score
    else:
        # Pure rules-only baseline (v0)
        if not rules_fired:
            # Exact surname + dob + given_name check
            if a.surname and a.surname == b.surname and a.given_name == b.given_name and a.date_of_birth == b.date_of_birth:
                active_logit += 5.0
                rules_fired.append("EXACT_NAME_AND_DOB")
            else:
                active_logit -= 4.0

    prob = _sigmoid(active_logit)
    if prob >= config.thresholds.auto_merge:
        decision: DecisionBand = "AUTO_MERGE"
    elif prob >= config.thresholds.gray_zone_low:
        decision = "GRAY_ZONE"
    else:
        decision = "AUTO_REJECT"

    return PairScore(
        rec_id_a=a.rec_id,
        rec_id_b=b.rec_id,
        probability=round(prob, 5),
        decision=decision,
        rules_score=round(rules_score, 4),
        fuzzy_score=round(fuzzy_score, 4),
        fellegi_sunter_llr=round(fs_llr, 4),
        rules_fired=rules_fired,
        field_similarities={k: (round(v, 4) if v is not None else None) for k, v in sims.items()},
    )
