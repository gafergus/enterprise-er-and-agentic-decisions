"""Single Point of Access — MCP Server (JSON-RPC 2.0 over stdio) for Healthcare ER.

Exposes the exact same deterministic EntityResolutionService as the REST API to any
MCP-compatible host (Antigravity, Claude Code, Codex, or custom orchestrators):

Tools:
  - resolve_patient_record: O(1)-blocked resolution returning AUTO_MERGE / GRAY_ZONE / CREATE_NEW
  - score_record_pair:      Explainable 3-engine score (Rules + Fuzzy + Fellegi-Sunter LLR)
  - get_golden_cluster:     Inspect canonical golden record & member lineage by EMPI ID
  - get_merge_lineage:      Trace which rules & edges merged a raw rec_id into a golden entity
  - get_engine_stats:       Throughput, blocking pair reduction, config hash, zero-LLM guarantee
"""

from __future__ import annotations

import json
import sys
from typing import Any

from enterprise_er.service import EntityResolutionService


MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "resolve_patient_record",
        "description": "Resolve an incoming patient record against the EMPI index in O(1)-blocked time (zero LLM calls).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "given_name": {"type": "string"},
                "surname": {"type": "string"},
                "street_number": {"type": "string"},
                "address_1": {"type": "string"},
                "suburb": {"type": "string"},
                "postcode": {"type": "string"},
                "state": {"type": "string"},
                "date_of_birth": {"type": "string"},
                "soc_sec_id": {"type": "string"},
            },
            "required": ["given_name", "surname"],
        },
    },
    {
        "name": "score_record_pair",
        "description": "Compute explainable Rules + Fuzzy + Fellegi-Sunter score between two patient records.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "record_a": {"type": "object"},
                "record_b": {"type": "object"},
            },
            "required": ["record_a", "record_b"],
        },
    },
    {
        "name": "get_golden_cluster",
        "description": "Retrieve canonical Golden Record and member IDs for an EMPI golden_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"golden_id": {"type": "string"}},
            "required": ["golden_id"],
        },
    },
    {
        "name": "get_merge_lineage",
        "description": "Retrieve full audit lineage for a raw source rec_id.",
        "inputSchema": {
            "type": "object",
            "properties": {"rec_id": {"type": "string"}},
            "required": ["rec_id"],
        },
    },
    {
        "name": "get_engine_stats",
        "description": "Return ER index statistics, config hash, pair reduction ratio, and throughput.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


class ERMCPServer:
    """Zero-dependency JSON-RPC 2.0 MCP server wrapping EntityResolutionService."""

    def __init__(self, service: EntityResolutionService) -> None:
        self.service = service

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any] | None:
        method = req.get("method", "")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "notifications/initialized":
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "enterprise-er-mcp", "version": "2.0.0"},
                },
            }

        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}}

        if method == "tools/call":
            name = params.get("name", "")
            args = params.get("arguments") or {}
            try:
                payload = self._dispatch_tool(name, args)
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                        "structuredContent": payload,
                        "isError": False,
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Tool error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "resolve_patient_record":
            return self.service.resolve_incoming(args)
        if name == "score_record_pair":
            return self.service.score_two_records(args["record_a"], args["record_b"])
        if name == "get_golden_cluster":
            res = self.service.get_cluster(args["golden_id"])
            if res is None:
                raise ValueError(f"Unknown golden_id: {args['golden_id']}")
            return res
        if name == "get_merge_lineage":
            res = self.service.get_lineage(args["rec_id"])
            if res is None:
                raise ValueError(f"Unknown rec_id: {args['rec_id']}")
            return res
        if name == "get_engine_stats":
            return self.service.stats()
        raise ValueError(f"Unknown MCP tool: {name}")

    def serve_stdio(self) -> None:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            resp = self.handle_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()


def main() -> None:
    svc = EntityResolutionService.from_febrl(max_records=600)
    ERMCPServer(svc).serve_stdio()


if __name__ == "__main__":
    main()
