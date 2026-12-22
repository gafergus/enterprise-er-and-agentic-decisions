"""Versioned, schema-validated Entity Resolution configuration (compiled offline, run deterministically)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class BlockingPassConfig(BaseModel):
    name: str
    fields: list[str]


class BlockingConfig(BaseModel):
    enabled_passes: list[BlockingPassConfig] = Field(default_factory=list)
    max_block_size: int = 250


class RulesConfig(BaseModel):
    enabled: bool = True
    auto_match_exact_ssn_and_dob: bool = True
    hard_veto_ssn_mismatch_with_different_dob: bool = True
    veto_penalty: float = -8.0
    exact_rule_boost: float = 6.5


class FuzzyConfig(BaseModel):
    enabled: bool = True
    weights: dict[str, float] = Field(default_factory=dict)


class FellegiSunterField(BaseModel):
    m_prob: float = Field(gt=0.0, lt=1.0)
    u_prob: float = Field(gt=0.0, lt=1.0)
    fuzzy_threshold: float = Field(ge=0.0, le=1.0, default=0.85)


class FellegiSunterConfig(BaseModel):
    enabled: bool = True
    prior_match_prob: float = 0.001
    fields: dict[str, FellegiSunterField] = Field(default_factory=dict)


class ThresholdsConfig(BaseModel):
    auto_merge: float = Field(ge=0.0, le=1.0, default=0.72)
    gray_zone_low: float = Field(ge=0.0, le=1.0, default=0.42)


class ClusteringConfig(BaseModel):
    prevent_transitive_chain_merges: bool = True
    min_internal_edge_score: float = 0.48
    survivorship_strategy: str = "most_complete_then_frequent"


class ERConfig(BaseModel):
    version: str = "2.0.0"
    compiled_by: str = "offline-llm-config-compiler"
    domain: str = "healthcare-patient-empi-febrl"
    description: str = ""
    blocking: BlockingConfig = Field(default_factory=BlockingConfig)
    rules: RulesConfig = Field(default_factory=RulesConfig)
    fuzzy: FuzzyConfig = Field(default_factory=FuzzyConfig)
    fellegi_sunter: FellegiSunterConfig = Field(default_factory=FellegiSunterConfig)
    thresholds: ThresholdsConfig = Field(default_factory=ThresholdsConfig)
    clustering: ClusteringConfig = Field(default_factory=ClusteringConfig)

    def content_hash(self) -> str:
        canonical = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(), sort_keys=False)


def load_config(path: str | Path = "config/er_config.yaml") -> ERConfig:
    data: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return ERConfig.model_validate(data)
