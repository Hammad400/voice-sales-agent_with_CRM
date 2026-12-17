"""CRM logic for the sales agent: plain Python functions around HubSpot.

mcp_server.py exposes these as MCP tools. Keeping them as normal functions
lets you test them directly (see test_tools.py).
Every function returns small, trimmed data so the LLM stays accurate.

What is new in this version
---------------------------
* get_contact_stats / list_contacts  -> "how many contacts do I have?" now has a real answer.
* get_followup_contacts              -> ranks ALL contacts by urgency x deal importance
                                        (overdue close dates, silence, never contacted, deal value).
* get_contact_context                -> everything needed to personalise an email: role, company,
                                        deals, dated CRM notes, communication preferences.
* create_lead                        -> reuses a company found by NAME or EMAIL DOMAIN (HubSpot
                                        auto-creates a company from the email domain, which is what
                                        produced the duplicate company), and verifies the contact
                                        really exists before reporting success.
"""
import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import hubspot_client as hs

LEAD_STAGES = ["lead", "marketingqualifiedlead", "salesqualifiedlead"]
CLOSED_STAGES = ["closedwon", "closedlost"]
CONTACT_PROPS = ["firstname", "lastname", "email", "phone", "jobtitle", "lifecyclestage", "createdate",
                 "notes_last_contacted", "company", "city", "country", "hs_lead_status"]
DEAL_PROPS = ["dealname", "amount", "dealstage", "closedate", "hs_priority", "dealtype", "description"]
COMPANY_PROPS = ["name", "domain", "industry", "city", "country", "numberofemployees", "description"]

LIFECYCLE_LABELS = {
    "subscriber": "Subscriber", "lead": "Lead", "marketingqualifiedlead": "Marketing qualified lead",
    "salesqualifiedlead": "Sales qualified lead", "opportunity": "Opportunity", "customer": "Customer",
    "evangelist": "Evangelist", "other": "Other",
}
LIFECYCLE_RANK = {"opportunity": 0, "salesqualifiedlead": 1, "marketingqualifiedlead": 2, "lead": 3}
FREE_MAIL = {"gmail.com", "googlemail.com", "yahoo.com", "outlook.com", "hotmail.com", "live.com",
             "icloud.com", "me.com", "aol.com", "proton.me", "protonmail.com", "gmx.com", "yandex.com"}

# Spoken words -> your pipeline's stage IDs. Edit to match how you talk.
STAGE_ALIASES = {
    "negotiation": "decisionmakerboughtin",
    "negotiating": "decisionmakerboughtin",
    "proposal": "presentationscheduled",
    "demo": "presentationscheduled",
    "qualified": "qualifiedtobuy",
    "contract": "contractsent",
    "won": "closedwon",
    "closedwon": "closedwon",
    "lost": "closedlost",
    "closedlost": "closedlost",
    "new": "appointmentscheduled",
}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _norm(s) -> str:
    return re.sub(r"[^a-z0-9]", "", str(s or "").lower())


def _num(v) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def _money(v):
    n = _num(v)
    return int(n) if n == int(n) else round(n, 2)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _parse_dt(v):
    """HubSpot returns ISO strings or epoch-millisecond strings. Returns an aware datetime or None."""
    if not v:
        return None
    s = str(v).strip()
    try:
        if s.isdigit():
            return datetime.fromtimestamp(int(s) / 1000, tz=timezone.utc)
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _days_since(dt):
    return max(0, (_now() - dt).days) if dt else None


def _clean_text(text: str) -> str:
    """HubSpot notes can contain HTML. Return plain text on one line."""
    t = re.sub(r"<[^>]+>", " ", text or "")
    return re.sub(r"\s+", " ", html.unescape(t)).strip()


def _industry(v: str) -> str:
    return (v or "").replace("_", " ").lower().strip()


def _call(fn, *args, **kwargs):
    """Call HubSpot, waiting briefly and retrying when it answers with a rate limit."""
    for attempt in range(3):
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001
            if "429" in str(e) or "rate limit" in str(e).lower():
                time.sleep(1.2 * (attempt + 1))
                continue
            raise
    return fn(*args, **kwargs)


def _pmap(fn, items, workers: int = 4) -> list:
    items = list(items)
    if not items:
        return []
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as ex:
        return list(ex.map(fn, items))


_STAGE_IDS: list | None = None


def _stage_rank(stage_id: str) -> int:
    global _STAGE_IDS
    if _STAGE_IDS is None:
        try:
            _STAGE_IDS = [s["id"] for s in hs.get_deal_stages()]
        except Exception:  # noqa: BLE001
            _STAGE_IDS = []
    return _STAGE_IDS.index(stage_id) if stage_id in _STAGE_IDS else 0


def _contact(r: dict) -> dict:
    p = r.get("properties", {})
    first = (p.get("firstname") or "").strip()
    last = (p.get("lastname") or "").strip()
    name = " ".join(x for x in [first, last] if x) or p.get("email") or "Unknown"
    return {
        "id": r["id"],
        "name": name,
        "first_name": first,
        "email": p.get("email") or "",
        "phone": p.get("phone") or "",
        "job_title": p.get("jobtitle") or "",
        "company": p.get("company") or "",
        "lifecycle_stage": p.get("lifecyclestage") or "",
        "created": (p.get("createdate") or "")[:10],
    }


def _deal(r: dict) -> dict:
    p = r.get("properties", {})
    d = {
        "id": r["id"],
        "name": p.get("dealname") or "",
        "amount": _money(p.get("amount")),
        "stage": hs.stage_label(p.get("dealstage")),
        "close_date": (p.get("closedate") or "")[:10],
    }
    if p.get("hs_priority"):
        d["priority"] = p["hs_priority"]
    return d


def _deal_ctx(r: dict) -> dict:
    """Deal plus the derived fields the email writer and the ranking need."""
    d = _deal(r)
    p = r.get("properties", {})
    stage_id = p.get("dealstage") or ""
    cd = _parse_dt(p.get("closedate"))
    days_to_close = (cd.date() - _now().date()).days if cd else None
    is_open = stage_id not in CLOSED_STAGES
    d.update({
        "stage_id": stage_id,
        "is_open": is_open,
        "days_to_close": days_to_close,
        "overdue": bool(is_open and days_to_close is not None and days_to_close < 0),
        "type": p.get("dealtype") or "",
        "description": p.get("description") or "",
    })
    return d


def resolve_stage(name: str) -> dict:
    """Turn a spoken stage name into {'id', 'label'} of the real pipeline stage."""
    stages = hs.get_deal_stages()
    n = _norm(name)
    for s in stages:
        if n in (_norm(s["id"]), _norm(s["label"])):
            return s
    alias = STAGE_ALIASES.get(n)
    if alias:
        for s in stages:
            if s["id"] == alias:
                return s
    for s in stages:
        if n and n in _norm(s["label"]):
            return s
    raise ValueError(f"Unknown stage '{name}'. Valid stages: {', '.join(s['label'] for s in stages)}")


def _lead_filter(extra: list | None = None) -> dict:
    filters = [{"propertyName": "lifecyclestage", "operator": "IN", "values": LEAD_STAGES}]
    return {"filters": filters + (extra or [])}


_COMPANY_OF: dict = {}


def _company_of(contact_id: str) -> str:
    """Company name of a contact through its association (cached)."""
    if contact_id in _COMPANY_OF:
        return _COMPANY_OF[contact_id]
    name = ""
    try:
        r = _call(hs.get_object, "contacts", contact_id, ["firstname"], associations=["companies"])
        ids = r.get("associations", {}).get("companies", {}).get("results", [])
        if ids:
            name = _call(hs.get_object, "companies", ids[0]["id"], ["name"])["properties"].get("name") or ""
    except Exception:  # noqa: BLE001
        pass
    _COMPANY_OF[contact_id] = name
    return name


# --------------------------------------------------------------------------- #
# read tools
# --------------------------------------------------------------------------- #
def get_new_leads(limit: int = 5) -> list[dict]:
    """Show the newest leads (contacts in an early lifecycle stage), newest first."""
    data = hs.search(
        "contacts", [_lead_filter()], CONTACT_PROPS,
        sorts=[{"propertyName": "createdate", "direction": "DESCENDING"}], limit=limit,
    )
    return [_contact(r) for r in data.get("results", [])]


def get_contact_stats() -> dict:
    """How many contacts and companies exist in HubSpot, with a breakdown by lifecycle stage and a duplicate-company check. Use this for any 'how many contacts' question."""
    contacts = hs.list_all("contacts", ["lifecyclestage", "email", "createdate"])
    companies = hs.list_all("companies", ["name", "domain"])
    by_stage: dict = {}
    with_email = recent = 0
    week_ago = _now() - timedelta(days=7)
    for r in contacts:
        p = r.get("properties", {})
        label = LIFECYCLE_LABELS.get(p.get("lifecyclestage") or "", (p.get("lifecyclestage") or "No stage"))
        by_stage[label] = by_stage.get(label, 0) + 1
        with_email += 1 if p.get("email") else 0
        dt = _parse_dt(p.get("createdate"))
        recent += 1 if dt and dt >= week_ago else 0
    seen: dict = {}
    for c in companies:
        p = c.get("properties", {})
        for key in {_norm(p.get("name")), _norm(p.get("domain"))} - {""}:
            seen.setdefault(key, set()).add(p.get("name") or p.get("domain") or c["id"])
    dupes = sorted({" / ".join(sorted(names)) for names in seen.values() if len(names) > 1})
    out = {
        "total_contacts": len(contacts),
        "contacts_with_email": with_email,
        "added_last_7_days": recent,
        "by_lifecycle_stage": by_stage,
        "total_companies": len(companies),
    }
    if dupes:
        out["possible_duplicate_companies"] = dupes[:5]
    return out


def list_contacts(limit: int = 10, company: str = "", lifecycle_stage: str = "") -> list[dict]:
    """List contacts with their job title and company, newest first. Optional filters: company (part of its name) and lifecycle_stage (lead, opportunity, customer...)."""
    rows = hs.list_all("contacts", CONTACT_PROPS)
    rows.sort(key=lambda r: r.get("properties", {}).get("createdate") or "", reverse=True)
    want = _norm(lifecycle_stage)
    out = []
    for r in rows:
        stage = r.get("properties", {}).get("lifecyclestage") or ""
        if want and want not in _norm(stage) and want not in _norm(LIFECYCLE_LABELS.get(stage, "")):
            continue
        c = _contact(r)
        if not c["company"]:
            c["company"] = _company_of(c["id"])
        if company and _norm(company) not in _norm(c["company"]):
            continue
        out.append(c)
        if len(out) >= max(1, int(limit)):
            break
    return out


def get_followup_leads(days: int = 7, limit: int = 5) -> list[dict]:
    """Leads that need follow-up: never contacted, or not contacted in the last N days. (Older, simpler version.)"""
    cutoff = str(int((time.time() - days * 86400) * 1000))
    groups = [
        _lead_filter([{"propertyName": "notes_last_contacted", "operator": "NOT_HAS_PROPERTY"}]),
        _lead_filter([{"propertyName": "notes_last_contacted", "operator": "LT", "value": cutoff}]),
    ]
    data = hs.search(
        "contacts", groups, CONTACT_PROPS,
        sorts=[{"propertyName": "createdate", "direction": "ASCENDING"}], limit=limit,
    )
    out = []
    for r in data.get("results", []):
        c = _contact(r)
        c["last_contacted"] = (r["properties"].get("notes_last_contacted") or "never")[:10]
        out.append(c)
    return out


def get_high_value_deals(min_amount: int = 50000, limit: int = 5) -> list[dict]:
    """Open deals worth at least min_amount, biggest first."""
    group = {"filters": [
        {"propertyName": "amount", "operator": "GTE", "value": str(min_amount)},
        {"propertyName": "dealstage", "operator": "NOT_IN", "values": CLOSED_STAGES},
    ]}
    data = hs.search(
        "deals", [group], DEAL_PROPS,
        sorts=[{"propertyName": "amount", "direction": "DESCENDING"}], limit=limit,
    )
    return [_deal(r) for r in data.get("results", [])]


def get_pipeline_summary() -> dict:
    """Total value and count of open deals, per stage, plus closed-won totals."""
    deals = hs.list_all("deals", DEAL_PROPS)
    stages = hs.get_deal_stages()
    by_stage = {s["id"]: {"stage": s["label"], "count": 0, "value": 0.0} for s in stages}
    open_value = won_value = 0.0
    open_count = won_count = 0
    for d in deals:
        p = d["properties"]
        sid, amt = p.get("dealstage"), _num(p.get("amount"))
        if sid in by_stage:
            by_stage[sid]["count"] += 1
            by_stage[sid]["value"] += amt
        if sid == "closedwon":
            won_value += amt
            won_count += 1
        elif sid != "closedlost":
            open_value += amt
            open_count += 1
    return {
        "open_pipeline_value": _money(open_value),
        "open_deal_count": open_count,
        "closed_won_value": _money(won_value),
        "closed_won_count": won_count,
        "by_stage": [
            {"stage": v["stage"], "count": v["count"], "value": _money(v["value"])}
            for v in by_stage.values() if v["count"]
        ],
    }


def get_sales_summary(hours: int = 24) -> dict:
    """Quick sales summary: pipeline totals, biggest open deal, contact count, deals past their close date, and new records in the last N hours."""
    since = str(int((time.time() - hours * 3600) * 1000))
    new_filter = [{"filters": [{"propertyName": "createdate", "operator": "GTE", "value": since}]}]
    new_contacts = hs.search("contacts", new_filter, ["createdate"], limit=1).get("total", 0)
    new_deals = hs.search("deals", new_filter, ["createdate"], limit=1).get("total", 0)
    top = get_high_value_deals(min_amount=0, limit=1)
    summary = get_pipeline_summary()
    summary.update({
        "window_hours": hours,
        "new_contacts": new_contacts,
        "new_deals": new_deals,
        "biggest_open_deal": top[0] if top else None,
    })
    try:
        summary["total_contacts"] = len(hs.list_all("contacts", ["email"]))
        today = _now().date()
        overdue = []
        for d in hs.list_all("deals", DEAL_PROPS):
            p = d["properties"]
            cd = _parse_dt(p.get("closedate"))
            if cd and p.get("dealstage") not in CLOSED_STAGES and cd.date() < today:
                overdue.append({"name": p.get("dealname"), "amount": _money(p.get("amount")),
                                "days_overdue": (today - cd.date()).days})
        if overdue:
            summary["deals_past_close_date"] = sorted(overdue, key=lambda x: -x["days_overdue"])[:3]
    except Exception:  # noqa: BLE001
        pass
    return summary


def find_deals(query: str, limit: int = 5) -> list[dict]:
    """Find deals by (part of) their name, e.g. 'Northwind' or 'ERP'. Use this to get a deal_id."""
    stop = {"the", "deal", "deals", "with", "for", "and", "company", "that", "this"}
    words = [w for w in re.findall(r"[A-Za-z0-9]+", query) if len(w) > 2 and w.lower() not in stop]
    words = words or re.findall(r"[A-Za-z0-9]+", query)
    results: list[dict] = []
    try:
        groups = [{"filters": [{"propertyName": "dealname", "operator": "CONTAINS_TOKEN", "value": f"*{w}*"}]}
                  for w in words[:5]]
        results = hs.search("deals", groups, DEAL_PROPS, limit=25).get("results", []) if groups else []
    except RuntimeError:
        results = []
    if not results:  # fallback: filter in Python (fine for demo-sized data)
        low = [w.lower() for w in words]
        results = [r for r in hs.list_all("deals", DEAL_PROPS)
                   if any(w in (r["properties"].get("dealname") or "").lower() for w in low)]
    low = [w.lower() for w in words]
    results.sort(key=lambda r: -sum(w in (r["properties"].get("dealname") or "").lower() for w in low))
    return [_deal(r) for r in results[:limit]]


def find_contacts(query: str, limit: int = 5) -> list[dict]:
    """Find contacts by name, email, phone or company, e.g. 'mahaz' or 'Brian Halligan'. Use this to get a contact_id."""
    results: list[dict] = []
    try:
        results = hs.search("contacts", None, CONTACT_PROPS, query=query, limit=limit).get("results", [])
    except RuntimeError:
        results = []
    if not results:  # fallback for records HubSpot has not indexed yet (fine for demo-sized data)
        words = [w.lower() for w in re.findall(r"[A-Za-z0-9@.+]+", query) if len(w) > 1]
        for r in hs.list_all("contacts", CONTACT_PROPS):
            p = r["properties"]
            hay = " ".join(str(p.get(k) or "") for k in ("firstname", "lastname", "email", "phone", "company")).lower()
            if words and any(w in hay for w in words):
                results.append(r)
    out = []
    for r in results[:limit]:
        c = _contact(r)
        if not c["company"]:
            c["company"] = _company_of(c["id"])
        out.append(c)
    return out


# --------------------------------------------------------------------------- #
# rich context (used for personalised emails and contact briefs)
# --------------------------------------------------------------------------- #
_CTX_CACHE: dict = {}
_CTX_TTL = 45  # seconds


def _situation(deals: list[dict], last_days) -> str:
    open_deals = [d for d in deals if d["is_open"]]
    if open_deals:
        top = max(open_deals, key=lambda d: d["amount"] or 0)
        if top["overdue"]:
            return "overdue_deal"
        if last_days is None or last_days >= 14:
            return "stale_deal"
        return "active_deal"
    if any(d["stage_id"] == "closedwon" for d in deals):
        return "customer"
    if any(d["stage_id"] == "closedlost" for d in deals):
        return "revisit"
    return "new_lead" if last_days is None else "nurture"


def _contact_notes(links: dict) -> tuple[list[dict], str]:
    """Return (activity notes newest first, communication-preference text)."""
    ids = [a["id"] for a in links.get("notes", {}).get("results", [])][:12]

    def one(nid):
        try:
            r = _call(hs.get_object, "notes", nid, ["hs_note_body", "hs_timestamp"])
        except Exception:  # noqa: BLE001
            return None
        p = r.get("properties", {})
        dt = _parse_dt(p.get("hs_timestamp"))
        return {"date": dt.strftime("%Y-%m-%d") if dt else "", "days_ago": _days_since(dt),
                "text": _clean_text(p.get("hs_note_body"))[:500]}

    notes = [n for n in _pmap(one, ids, workers=3) if n and n["text"]]
    notes.sort(key=lambda n: n["days_ago"] if n["days_ago"] is not None else 99999)
    profile = ""
    activity = []
    for n in notes:
        if n["text"].lower().startswith("profile:"):
            profile = profile or n["text"].split(":", 1)[1].strip()
        else:
            activity.append(n)
    return activity, profile


def get_contact_context(contact_id: str, fresh: bool = False) -> dict:
    """Everything needed to write to a contact: the person, their company, their deals, dated CRM notes and communication preferences."""
    contact_id = str(contact_id)
    hit = _CTX_CACHE.get(contact_id)
    if hit and not fresh and time.time() - hit[0] < _CTX_TTL:
        return hit[1]
    try:
        r = _call(hs.get_object, "contacts", contact_id, CONTACT_PROPS, associations=["companies", "deals", "notes"])
    except Exception:  # noqa: BLE001
        r = _call(hs.get_object, "contacts", contact_id, CONTACT_PROPS, associations=["companies", "deals"])
    contact = _contact(r)
    props = r.get("properties", {})
    links = r.get("associations", {})

    company_info: dict = {}
    comp = links.get("companies", {}).get("results", [])
    if comp:
        cp = _call(hs.get_object, "companies", comp[0]["id"], COMPANY_PROPS).get("properties", {})
        company_info = {
            "id": comp[0]["id"], "name": cp.get("name") or "", "domain": cp.get("domain") or "",
            "industry": _industry(cp.get("industry")), "city": cp.get("city") or "",
            "country": cp.get("country") or "", "employees": cp.get("numberofemployees") or "",
            "description": (cp.get("description") or "").strip(),
        }
    company = company_info.get("name") or contact.get("company") or ""
    if not contact["company"]:
        contact["company"] = company

    def one_deal(a):
        try:
            return _deal_ctx(_call(hs.get_object, "deals", a["id"], DEAL_PROPS))
        except Exception:  # noqa: BLE001
            return None

    deals = [d for d in _pmap(one_deal, links.get("deals", {}).get("results", [])[:6], workers=3) if d]
    activity, profile = _contact_notes(links)

    days_list = [n["days_ago"] for n in activity if n["days_ago"] is not None]
    lc = _days_since(_parse_dt(props.get("notes_last_contacted")))
    if lc is not None:
        days_list.append(lc)
    last_days = min(days_list) if days_list else None
    open_deals = [d for d in deals if d["is_open"]]
    primary = max(open_deals, key=lambda d: d["amount"] or 0) if open_deals else None

    ctx = {
        "contact": contact,
        "company": company,
        "company_info": company_info,
        "deals": deals,
        "primary_deal": primary,
        "notes": activity[:4],
        "profile": profile,
        "last_activity_days": last_days,
        "last_activity_date": activity[0]["date"] if activity else "",
        "situation": _situation(deals, last_days),
    }
    _CTX_CACHE[contact_id] = (time.time(), ctx)
    return ctx


def get_contact_brief(contact_id: str) -> dict:
    """Short brief on one contact: role, company, open deals, last activity, recent notes and how they like to be contacted. Get contact_id from find_contacts first."""
    ctx = get_contact_context(contact_id)
    c, info = ctx["contact"], ctx["company_info"]
    return {
        "name": c["name"], "job_title": c["job_title"], "email": c["email"], "phone": c["phone"],
        "company": ctx["company"], "industry": info.get("industry", ""), "city": info.get("city", ""),
        "situation": ctx["situation"],
        "last_activity_days": ctx["last_activity_days"] if ctx["last_activity_days"] is not None else "never",
        "open_deals": [{"name": d["name"], "amount": d["amount"], "stage": d["stage"],
                        "close_date": d["close_date"], "overdue": d["overdue"]}
                       for d in ctx["deals"] if d["is_open"]],
        "recent_notes": [f"{n['date']}: {n['text'][:180]}" for n in ctx["notes"][:3]],
        "how_they_like_to_be_contacted": ctx["profile"],
    }


def _open_value(ctx: dict) -> float:
    return sum(d["amount"] or 0 for d in ctx["deals"] if d["is_open"])


def _followup_score(ctx: dict, days: int) -> tuple[float, list[str]]:
    """urgency (silence, overdue, closing soon) multiplied by importance (value, stage, priority)."""
    last = ctx["last_activity_days"]
    top = ctx.get("primary_deal")
    urgency = 0.0
    why: list[str] = []
    if top:
        why.append(f"open deal {top['name']} ({int(top['amount'] or 0):,})")
    if last is None:
        urgency += 50 if top else 30
        why.append("never contacted")
    elif last >= days:
        urgency += min(last, 30) * 1.5
        why.append(f"no contact for {last} days")
    if top and top["overdue"]:
        urgency += 30
        why.append(f"close date passed {abs(top['days_to_close'])} days ago")
    elif top and top["days_to_close"] is not None and top["days_to_close"] <= 14:
        urgency += 10
        why.append(f"closes in {top['days_to_close']} days")
    importance = 1 + min(_open_value(ctx), 150000) / 150000
    if top:
        importance += 0.1 * min(_stage_rank(top["stage_id"]), 5)
        importance += 0.2 if (top.get("priority") or "").lower() == "high" else 0
    return urgency * importance, why


def get_followup_contacts(limit: int = 3, days: int = 7) -> list[dict]:
    """Rank the contacts who most need a follow-up right now (deal past its close date, silent for N days or more, never contacted, big open deal) and explain why. Use for 'who needs a follow-up'."""
    limit = max(1, min(int(limit), 10))
    rows = [r for r in hs.list_all("contacts", CONTACT_PROPS) if r.get("properties", {}).get("email")]
    rows.sort(key=lambda r: LIFECYCLE_RANK.get(r["properties"].get("lifecyclestage"), 4))
    rows = rows[: int(os.getenv("FOLLOWUP_SCAN", "12"))]

    def safe(r):
        try:
            return get_contact_context(r["id"])
        except Exception:  # noqa: BLE001
            return None

    scored = []
    for ctx in _pmap(safe, rows, workers=3):
        if ctx:
            score, why = _followup_score(ctx, int(days))
            scored.append((score, ctx, why))
    scored.sort(key=lambda t: (-t[0], -_open_value(t[1])))
    out = []
    for score, ctx, why in scored[:limit]:
        c = ctx["contact"]
        out.append({
            "id": c["id"], "name": c["name"], "job_title": c["job_title"], "company": ctx["company"],
            "email": c["email"], "open_deal_value": int(_open_value(ctx)),
            "last_activity_days": ctx["last_activity_days"] if ctx["last_activity_days"] is not None else "never",
            "reason": "; ".join(why) or "no urgent trigger, recently active",
            "priority_score": round(score),
        })
    return out


def get_deal_details(deal_id: str) -> dict:
    """Full details of one deal with its contacts and company."""
    r = hs.get_object("deals", deal_id, DEAL_PROPS, associations=["contacts", "companies"])
    deal = _deal(r)
    links = r.get("associations", {})
    contacts = []
    for a in links.get("contacts", {}).get("results", [])[:3]:
        contacts.append(_contact(hs.get_object("contacts", a["id"], CONTACT_PROPS)))
    company = ""
    comp_links = links.get("companies", {}).get("results", [])
    if comp_links:
        company = hs.get_object("companies", comp_links[0]["id"], ["name"])["properties"].get("name") or ""
    deal.update({"company": company, "contacts": contacts})
    return deal


# --------------------------------------------------------------------------- #
# write tools (the agent asks the user to confirm these first)
# --------------------------------------------------------------------------- #
_COMPANY_CACHE: dict = {}   # remembers companies made in this session: HubSpot's search index lags a few seconds


def _tidy(s: str) -> str:
    s = re.sub(r"\s+", " ", (s or "").strip(" \t\"'"))
    return s.title() if s and s == s.lower() else s


def create_lead(company_name: str, first_name: str = "", last_name: str = "", email: str = "",
                phone: str = "", job_title: str = "") -> dict:
    """WRITE ACTION. Create a new lead: a contact (lifecycle stage 'lead') linked to a company. Reuses the company if it already exists (by name or email domain), otherwise creates it. Needs the company name; person name, email, phone and job title are optional."""
    company_name, first_name, last_name = _tidy(company_name), _tidy(first_name), _tidy(last_name)
    email = (email or "").strip().lower()
    if not company_name:
        raise ValueError("A company name is required. Ask the user which company this person works for.")
    if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise ValueError(f"'{email}' is not a valid email address. Ask the user for a correct one.")
    if email:
        existing = hs.find_one("contacts", "email", email)
        if existing:
            return {"created": False, "reason": "A contact with this email already exists.",
                    "contact": _contact(existing)}

    # 1. Find or create the company. A company domain lets HubSpot's automatic company
    #    association reuse it instead of creating a second one from the email domain.
    domain = ""
    if email:
        d = email.split("@", 1)[1]
        domain = "" if d in FREE_MAIL else d
    company_id = _COMPANY_CACHE.get(_norm(company_name)) or (_COMPANY_CACHE.get(domain) if domain else None)
    existed = bool(company_id)
    if not company_id:
        found = hs.find_one("companies", "name", company_name)
        if not found and domain:
            found = hs.find_one("companies", "domain", domain)
        if found:
            company_id, existed = found["id"], True
    if not company_id:
        cprops = {"name": company_name}
        if domain:
            cprops["domain"] = domain
        company_id = hs.create_object("companies", cprops)["id"]
    _COMPANY_CACHE[_norm(company_name)] = company_id
    if domain:
        _COMPANY_CACHE[domain] = company_id

    # 2. Create the contact. Name falls back to a placeholder only when no person was given.
    if not (first_name or last_name):
        first_name, last_name = "New", f"Lead ({company_name})"
    core = {"firstname": first_name, "lastname": last_name, "lifecyclestage": "lead"}
    core = {k: v for k, v in core.items() if v}
    if email:
        core["email"] = email
    full = {**core, "company": company_name, "hs_lead_status": "NEW"}
    if phone:
        full["phone"] = phone
    if job_title:
        full["jobtitle"] = job_title
    links = [hs.assoc(company_id, hs.CONTACT_TO_COMPANY)]
    try:
        c = hs.create_object("contacts", full, links)
    except RuntimeError:
        c = hs.create_object("contacts", core, links)   # retry without the optional properties
    contact_id = c["id"]

    # 3. Verify instead of assuming.
    linked = True
    try:
        chk = hs.get_object("contacts", contact_id, ["firstname", "lastname", "email"], associations=["companies"])
        linked = bool(chk.get("associations", {}).get("companies", {}).get("results"))
    except Exception:  # noqa: BLE001
        pass
    return {
        "created": True, "contact_id": contact_id, "contact_name": f"{first_name} {last_name}".strip(),
        "email": email, "company": company_name, "company_existed": existed,
        "linked_to_company": linked,
        "where_to_find": "HubSpot, Contacts, All contacts (not the 'My contacts' view)",
    }


def update_contact(contact_id: str, phone: str = "", email: str = "", first_name: str = "",
                   last_name: str = "", job_title: str = "") -> dict:
    """WRITE ACTION. Update details of an existing contact (phone, email, first name, last name, job title). Get contact_id from find_contacts first. Only the fields you pass are changed."""
    props = {"phone": phone, "email": email, "firstname": first_name,
             "lastname": last_name, "jobtitle": job_title}
    props = {k: v for k, v in props.items() if v}
    if not props:
        raise ValueError("Nothing to update: give at least one field to change.")
    if "email" in props and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", props["email"]):
        raise ValueError(f"'{props['email']}' is not a valid email address.")
    hs.update_object("contacts", contact_id, props)
    _CTX_CACHE.pop(str(contact_id), None)
    return {"updated": True, "contact": _contact(hs.get_object("contacts", contact_id, CONTACT_PROPS)),
            "fields_changed": sorted(props)}


def update_deal_stage(deal_id: str, new_stage: str) -> dict:
    """WRITE ACTION. Move a deal to a new pipeline stage (for example 'negotiation', 'contract sent', 'closed won')."""
    deal = hs.get_object("deals", deal_id, DEAL_PROPS)
    old = _deal(deal)
    stage = resolve_stage(new_stage)
    hs.update_object("deals", deal_id, {"dealstage": stage["id"]})
    _CTX_CACHE.clear()
    return {"updated": True, "deal_id": deal_id, "deal_name": old["name"],
            "old_stage": old["stage"], "new_stage": stage["label"]}


ALL_TOOLS = [
    get_sales_summary, get_pipeline_summary, get_contact_stats, list_contacts, get_new_leads,
    get_followup_contacts, get_high_value_deals, find_deals, find_contacts, get_contact_brief,
    get_deal_details, create_lead, update_contact, update_deal_stage,
]
WRITE_TOOL_NAMES = {"create_lead", "update_contact", "update_deal_stage"}
