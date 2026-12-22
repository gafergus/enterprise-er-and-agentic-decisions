"""Single Point of Access — FastAPI REST API for the Healthcare Entity Resolution Engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from enterprise_er.service import EntityResolutionService

_UI_PATH = Path(__file__).with_name("web_ui.html")


app = FastAPI(
    title="Enterprise Healthcare Entity Resolution API",
    version="2.0.0",
    description="High-throughput non-agentic EMPI service backed by offline-compiled er_config.yaml.",
)

_SERVICE: EntityResolutionService | None = None


def get_service() -> EntityResolutionService:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = EntityResolutionService.from_febrl(max_records=600)
    return _SERVICE


class PatientInput(BaseModel):
    rec_id: str = "incoming-1"
    given_name: str = ""
    surname: str = ""
    street_number: str = ""
    address_1: str = ""
    address_2: str = ""
    suburb: str = ""
    postcode: str = ""
    state: str = ""
    date_of_birth: str = ""
    soc_sec_id: str = ""


class PairInput(BaseModel):
    record_a: PatientInput
    record_b: PatientInput


@app.get("/", response_class=HTMLResponse)
def web_ui() -> HTMLResponse:
    return HTMLResponse(_UI_PATH.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict[str, Any]:
    svc = get_service()
    return {"status": "ok", "config_hash": svc.config.content_hash(), "llm_calls_in_production": 0}


@app.get("/stats")
def stats() -> dict[str, Any]:
    return get_service().stats()


@app.post("/resolve")
def resolve(record: PatientInput) -> dict[str, Any]:
    return get_service().resolve_incoming(record.model_dump())


@app.post("/match-pair")
def match_pair(pair: PairInput) -> dict[str, Any]:
    return get_service().score_two_records(pair.record_a.model_dump(), pair.record_b.model_dump())


@app.get("/cluster/{golden_id}")
def get_cluster(golden_id: str) -> dict[str, Any]:
    result = get_service().get_cluster(golden_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Golden cluster {golden_id} not found")
    return result


@app.get("/lineage/{rec_id}")
def get_lineage(rec_id: str) -> dict[str, Any]:
    result = get_service().get_lineage(rec_id)
    if result is None:
        raise HTTPException(status_code=404, detail=f"Record {rec_id} not found")
    return result
