"""Thin HubSpot CRM API wrapper (used by crm_tools.py and seed_data.py)."""
import os
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

BASE_URL = "https://api.hubapi.com"
_TOKEN = os.getenv("HUBSPOT_TOKEN")
if not _TOKEN:
    raise RuntimeError("HUBSPOT_TOKEN is missing. Add it to the .env file.")

_client = httpx.Client(
    base_url=BASE_URL,
    headers={"Authorization": f"Bearer {_TOKEN}"},
    timeout=30,
)

# HubSpot-defined association type IDs
CONTACT_TO_COMPANY = 1
DEAL_TO_CONTACT = 3
DEAL_TO_COMPANY = 5


def _request(method: str, path: str, **kwargs) -> dict:
    """Call HubSpot, retrying briefly on rate limits (429)."""
    r = None
    for attempt in range(3):
        r = _client.request(method, path, **kwargs)
        if r.status_code == 429:
            time.sleep(2 * (attempt + 1))
            continue
        break
    if r.status_code >= 400:
        raise RuntimeError(f"HubSpot {r.status_code} on {method} {path}: {r.text[:500]}")
    return r.json() if r.content else {}


# ---------- deal pipeline ----------
_pipeline_cache: dict = {}


def _pipeline(index: int = 0) -> dict:
    if index not in _pipeline_cache:
        data = _request("GET", "/crm/v3/pipelines/deals")
        _pipeline_cache[index] = data["results"][index]
    return _pipeline_cache[index]


def get_pipeline_id(pipeline_index: int = 0) -> str:
    return _pipeline(pipeline_index)["id"]


def get_deal_stages(pipeline_index: int = 0) -> list[dict]:
    """Stages in order: [{'id': ..., 'label': ...}]."""
    stages = sorted(_pipeline(pipeline_index)["stages"], key=lambda s: s["displayOrder"])
    return [{"id": s["id"], "label": s["label"]} for s in stages]


def stage_label(stage_id: str | None) -> str:
    for s in get_deal_stages():
        if s["id"] == stage_id:
            return s["label"]
    return stage_id or ""


# ---------- generic CRM objects ----------
def assoc(to_id: str, type_id: int) -> dict:
    return {
        "to": {"id": to_id},
        "types": [{"associationCategory": "HUBSPOT_DEFINED", "associationTypeId": type_id}],
    }


def create_object(object_type: str, properties: dict, associations: list | None = None) -> dict:
    """object_type: 'contacts', 'companies' or 'deals'."""
    body: dict = {"properties": properties}
    if associations:
        body["associations"] = associations
    return _request("POST", f"/crm/v3/objects/{object_type}", json=body)


def update_object(object_type: str, object_id: str, properties: dict) -> dict:
    return _request("PATCH", f"/crm/v3/objects/{object_type}/{object_id}", json={"properties": properties})


def get_object(object_type: str, object_id: str, properties: list | None = None,
               associations: list | None = None) -> dict:
    params = {}
    if properties:
        params["properties"] = ",".join(properties)
    if associations:
        params["associations"] = ",".join(associations)
    return _request("GET", f"/crm/v3/objects/{object_type}/{object_id}", params=params)


def search(object_type: str, filter_groups: list | None = None, properties: list | None = None,
           sorts: list | None = None, limit: int = 10) -> dict:
    """filter_groups are OR'd together; filters inside one group are AND'd."""
    body: dict = {"limit": limit}
    if filter_groups:
        body["filterGroups"] = filter_groups
    if properties:
        body["properties"] = properties
    if sorts:
        body["sorts"] = sorts
    return _request("POST", f"/crm/v3/objects/{object_type}/search", json=body)


def find_one(object_type: str, prop: str, value: str, properties: list | None = None) -> dict | None:
    data = search(
        object_type,
        [{"filters": [{"propertyName": prop, "operator": "EQ", "value": value}]}],
        properties,
        limit=1,
    )
    results = data.get("results", [])
    return results[0] if results else None


def list_all(object_type: str, properties: list, max_records: int = 1000) -> list[dict]:
    """Page through every record of a type (fine for demo-sized data)."""
    out: list[dict] = []
    after = None
    while len(out) < max_records:
        params = {"limit": 100, "properties": ",".join(properties)}
        if after:
            params["after"] = after
        data = _request("GET", f"/crm/v3/objects/{object_type}", params=params)
        out.extend(data.get("results", []))
        after = data.get("paging", {}).get("next", {}).get("after")
        if not after:
            break
    return out
