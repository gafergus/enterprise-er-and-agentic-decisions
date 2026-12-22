"""End-to-End System Integration Demo: External Clinical Intake App Calling the ER MCP Server.

Spawns `enterprise_er.mcp_server` as a real subprocess over stdio JSON-RPC 2.0,
discovers tools via `tools/list`, resolves incoming noisy patient records, inspects
the canonical Golden Record cluster, and demonstrates deterministic routing without
any LLM calls on the hot path.
"""

from __future__ import annotations

import json
import subprocess
import sys
from typing import Any


class SimpleMCPClient:
    """Minimal JSON-RPC 2.0 stdio MCP client showing how any system integrates an MCP server."""

    def __init__(self, cmd: list[str]) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._id = 0

    def call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._id += 1
        req = {"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}}
        assert self.proc.stdin and self.proc.stdout
        self.proc.stdin.write(json.dumps(req) + "\n")
        self.proc.stdin.flush()
        raw = self.proc.stdout.readline()
        return json.loads(raw)

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self.call("tools/call", {"name": name, "arguments": arguments or {}})
        return resp["result"]["structuredContent"]

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        self.proc.wait(timeout=5)


def run_demo() -> None:
    print("=== Healthcare Intake System <-> Enterprise ER MCP Server Demo ===")
    client = SimpleMCPClient([sys.executable, "-m", "enterprise_er.mcp_server"])
    try:
        init = client.call("initialize", {"clientInfo": {"name": "ehr-intake-orchestrator", "version": "1.0"}})
        print(f"1. Connected to MCP server: {init['result']['serverInfo']}")

        tools = client.call("tools/list")["result"]["tools"]
        print(f"2. Discovered {len(tools)} MCP tools: {[t['name'] for t in tools]}")

        stats = client.call_tool("get_engine_stats")
        print(
            f"3. ER Engine Ready: {stats['total_records']} records -> {stats['golden_entities']} golden entities | "
            f"pair reduction={stats['blocking']['pair_reduction_ratio']:.2%} | "
            f"config_hash={stats['config_hash']} | llm_calls={stats['llm_calls_in_production']}"
        )

        # Grab a real cluster to simulate a messy incoming EHR registration with typos
        sample_cluster = client.call_tool("get_golden_cluster", {"golden_id": "EMPI-000001"})
        g = sample_cluster["golden_record"]
        noisy_record = {
            "rec_id": "ehr-live-9991",
            "given_name": g["given_name"][:-1] if len(g["given_name"]) > 3 else g["given_name"],
            "surname": g["surname"],
            "address_1": g["address_1"],
            "suburb": g["suburb"],
            "postcode": g["postcode"],
            "state": g["state"],
            "date_of_birth": g["date_of_birth"],
            "soc_sec_id": "",  # Missing SSN at ER intake desk
        }
        print(f"\n4. Resolving noisy incoming EHR record (missing SSN + name typo): {noisy_record['given_name']} {noisy_record['surname']}")
        res = client.call_tool("resolve_patient_record", noisy_record)
        print(
            f"   -> Action: {res['action']} | Checked {res['candidates_checked']} blocked candidates in {res['latency_ms']} ms"
        )
        if res["best_match"]:
            bm = res["best_match"]
            print(
                f"   -> Matched Golden ID: {bm['golden_id']} | prob={bm['probability']} | "
                f"FS_LLR={bm['fellegi_sunter_llr']} | fuzzy={bm['fuzzy_score']}"
            )
    finally:
        client.close()


if __name__ == "__main__":
    run_demo()
