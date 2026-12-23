# Enterprise Healthcare Entity Resolution (100M+ Scale, Non-Agentic Hot Path)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Zero LLM Calls in Production](https://img.shields.io/badge/production_hot_path-0_LLM_calls-brightgreen.svg)](#architecture)
[![Single Access: REST + MCP](https://img.shields.io/badge/interface-FastAPI_%2B_MCP-purple.svg)](#single-point-of-access-rest-api--mcp-server)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

> **Standalone & General-Purpose Framework:** This repository is a **standalone, domain-agnostic** high-throughput Entity Resolution framework (adaptable to customers, suppliers, SKUs, devices, or patients by editing `config/er_config.yaml`). It has **zero dependency** on any other repository. The public **FEBRL** healthcare patient dataset is bundled **strictly as a reproducible, PHI-free test and benchmark dataset**.
>
> **Core Engineering Principle:** Never put an LLM in the hot path of a 100M+ record Entity Resolution pipeline. Use LLMs **offline** to profile data, synthesize hard negatives, and compile a validated production configuration (`er_config.yaml`). Run **production** with deterministic $O(N)$ blocking, vectorized 3-engine scoring (Rules + Fuzzy + Fellegi–Sunter), constrained graph clustering, and expose a **single point of access** via **REST API + MCP Server**.

---

## Live Usage Demos

### 1. Interactive Web Interface (`make serve-web` → `http://127.0.0.1:8000`)

![Enterprise ER Web Interface Demo](assets/web_demo.gif)

> Full HD Web UI recording: [`assets/web_demo.mp4`](assets/web_demo.mp4)

### 2. CLI Evals, Offline Config Compiler & MCP Server (`make eval && make demo-mcp`)

![Enterprise ER CLI & MCP Demo](assets/demo.gif)

> Full HD CLI/MCP recording: [`assets/demo.mp4`](assets/demo.mp4)

---

## Architecture

```mermaid
flowchart TB
    subgraph Offline["OFFLINE BUILD LOOP (LLM Used to Build Software — NEVER in Production)"]
        Sample["Sample FEBRL Healthcare Records"] --> Compiler["Offline LLM Data-Prep & Config Compiler\noffline_compiler.py"]
        Compiler -->|"Validates via Pydantic"| Config["config/er_config.yaml\n+ SHA-256 compile_manifest.json"]
        Compiler --> HardNeg["Hard-Negative Test Suite"]
    end

    subgraph Prod["PRODUCTION HOT PATH (100M+ Scale — ZERO LLM Calls)"]
        Config --> Norm["1. Vectorized Normalization\nSoundex, USPS Streets, DOB, MinHash LSH"]
        Norm --> Block["2. Multi-Pass O(N) Blocking\n>99% Cartesian Pair Reduction"]
        Block --> Score["3. Three-Engine Scorer\nRules + Fuzzy (JW/Jaccard) + Fellegi-Sunter LLR"]
        Score -->|"S >= T_high"| Cluster["4. Constrained Graph Clustering\nAnti-Chain-Merge + Golden Survivorship"]
        Score -->|"T_low <= S < T_high"| Gray["Async Gray-Zone Review Queue"]
    end

    subgraph Access["SINGLE POINT OF ACCESS"]
        Cluster --> Service["EntityResolutionService\n(service.py)"]
        Service --> REST["FastAPI REST API\n/resolve /match-pair /cluster /lineage"]
        Service --> MCP["MCP Server (JSON-RPC 2.0)\nresolve_patient_record · score_record_pair\nget_golden_cluster · get_merge_lineage"]
    end
```

---

## Public Healthcare Dataset: FEBRL

This repository uses the public **FEBRL** (*Freely Extensible Biomedical Record Linkage*) synthetic patient dataset (zero PHI/HIPAA risk), featuring realistic EHR/claims noise: phonetic spelling variations, OCR/keyboard typos, digit transpositions in DOB, missing SSNs, and address drift.

---

## Progressive Improvement Roadmap (`v0` → `v3`)

| Version | What Changed (One Step at a Time) | Goal |
| :--- | :--- | :--- |
| **`er-v0`** | Single-pass blocking + exact deterministic rules baseline | Establish benchmark floor & McNemar baseline |
| **`er-v1`** | Multi-pass $O(N)$ blocking (Soundex + ZIP3 + SSN + MinHash LSH) + **3-Engine Scorer** (Rules + Fuzzy + Fellegi–Sunter) | Maximize recall without blowing up $O(N^2)$ comparisons |
| **`er-v2`** | Constrained anti-chain-merge graph clustering + Offline LLM Config Compiler (`er_config.yaml`) + Asymmetric healthcare thresholds | Drive False-Merge (Patient Overlay) Rate toward 0% |
| **`er-v3`** | Unified **FastAPI REST API + MCP Server** + end-to-end MCP system integration demo | Single point of access for both microservices and AI agents |

---

## Quickstart

```bash
git clone https://github.com/gafergus/enterprise-er-and-agentic-decisions.git
cd enterprise-er-and-agentic-decisions
uv venv && source .venv/bin/activate
uv pip install -e ".[notebooks,dev]"

# 1. Run Offline Config Compiler (generates config/er_config.yaml + manifest)
make compile-config

# 2. Run Progressive v0 -> v1 -> v2 Evals (with Paired McNemar Test & Hash-Chained Trail)
make eval

# 3. Run Layer Ablation (switch off Rules, Fuzzy, Fellegi-Sunter, and LSH one at a time)
make ablation

# 4. Run End-to-End MCP System Integration Demo (EHR Intake App <-> ER MCP Server)
make demo-mcp

# 5. Run Full Pytest Suite
make test
```

---

## Single Point of Access: REST API & MCP Server

### 1. Start the FastAPI REST Service
```bash
make serve-api
# Open http://127.0.0.1:8000/docs
```

### 2. Wire the MCP Server into Antigravity, Claude Code, or Codex
```json
{
  "mcpServers": {
    "enterprise-healthcare-er": {
      "command": "python",
      "args": ["-m", "enterprise_er.mcp_server"]
    }
  }
}
```

### 3. How Another System Consumes the MCP Server
Run `make demo-mcp` (see [`src/enterprise_er/mcp_system_demo.py`](src/enterprise_er/mcp_system_demo.py)) to watch an external EHR intake orchestrator spawn the MCP server over stdio JSON-RPC 2.0, discover its 5 tools, resolve a noisy patient record with a missing SSN and name typo in milliseconds, and inspect the canonical `EMPI-*` golden cluster—with **0 LLM calls in production**.

---

## Interactive Jupyter Notebooks

- [`notebooks/01_febrl_er_walkthrough.ipynb`](notebooks/01_febrl_er_walkthrough.ipynb) — Progressive `v0` → `v1` → `v2` benchmarks, blocking reduction, and safety-layer ablation.
- [`notebooks/02_offline_llm_config_compiler_and_mcp.ipynb`](notebooks/02_offline_llm_config_compiler_and_mcp.ipynb) — Running the Offline Config Compiler and calling the live ER MCP Server from a downstream system.

---

## Companion Repositories in This Series

1. **`enterprise-er-and-agentic-decisions`** *(this repo)* — High-throughput non-agentic Healthcare ER + Offline LLM Config Compiler + REST & MCP.
2. **[`agentic-blueprint`](https://github.com/gafergus/agentic-blueprint)** — Auditable, configurable Agentic B2B Procurement Risk System with Pre-Registered Experimental Evals, Replay, Ablation, `pass^k`, and MCP.
3. **[`business-problems-to-agents`](https://github.com/gafergus/business-problems-to-agents)** — Architectural playbook, production-grade coding agent harnesses for Antigravity, Claude Code, and Codex, plus starter cookbooks.

---

## License

MIT License — Copyright (c) 2026 Glen Ferguson.
