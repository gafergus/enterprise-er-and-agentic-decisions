"""Unit & integration tests for enterprise-er-and-agentic-decisions."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from enterprise_er.api import app
from enterprise_er.config import load_config
from enterprise_er.data_febrl import generate_febrl_synthetic_fallback
from enterprise_er.evals import evaluate_config
from enterprise_er.mcp_server import ERMCPServer
from enterprise_er.offline_compiler import compile_er_config
from enterprise_er.service import EntityResolutionService


def test_offline_compiler_and_config_hash(tmp_path: Path) -> None:
    recs = generate_febrl_synthetic_fallback(n_entities=80, seed=7)
    out_yaml = tmp_path / "er_config.yaml"
    out_man = tmp_path / "manifest.json"
    cfg, manifest = compile_er_config(recs, output_path=out_yaml, manifest_path=out_man)
    assert out_yaml.exists()
    assert out_man.exists()
    reloaded = load_config(out_yaml)
    assert reloaded.content_hash() == cfg.content_hash()
    assert manifest["hard_negatives_generated"] > 0


def test_high_precision_low_overlay_on_febrl() -> None:
    recs = generate_febrl_synthetic_fallback(n_entities=150, seed=42)
    cfg = load_config("config/er_config.yaml")
    res, _ = evaluate_config(recs, cfg, "test-run")
    assert res["precision"] >= 0.95
    assert res["recall"] >= 0.85
    assert res["false_merge_rate"] <= 0.05
    assert res["pair_reduction"] >= 0.95


def test_mcp_server_jsonrpc_roundtrip() -> None:
    recs = generate_febrl_synthetic_fallback(n_entities=60, seed=11)
    cfg = load_config("config/er_config.yaml")
    svc = EntityResolutionService(cfg)
    svc.index_batch(recs)
    server = ERMCPServer(svc)

    init_resp = server.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "enterprise-er-mcp"

    tools_resp = server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = [t["name"] for t in tools_resp["result"]["tools"]]
    assert "resolve_patient_record" in tool_names
    assert "score_record_pair" in tool_names

    stats_resp = server.handle_request(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "get_engine_stats", "arguments": {}}}
    )
    assert stats_resp["result"]["structuredContent"]["llm_calls_in_production"] == 0

    first = recs[0]
    res_resp = server.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "resolve_patient_record",
                "arguments": {
                    "given_name": first.given_name,
                    "surname": first.surname,
                    "date_of_birth": first.date_of_birth,
                    "postcode": first.postcode,
                    "soc_sec_id": first.soc_sec_id,
                },
            },
        }
    )
    assert res_resp["result"]["structuredContent"]["action"] == "AUTO_MERGE"


def test_fastapi_single_point_of_access() -> None:
    client = TestClient(app)
    ui = client.get("/")
    assert ui.status_code == 200
    assert "Enterprise Healthcare Entity Resolution Console" in ui.text

    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["llm_calls_in_production"] == 0

    s = client.get("/stats")
    assert s.status_code == 200
    assert s.json()["golden_entities"] > 0
