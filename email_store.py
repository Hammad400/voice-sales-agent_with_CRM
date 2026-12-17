"""Email drafts and the SIMULATED outbox. No email server is ever contacted.

Drafts live in outbox/drafts.json so that the MCP server (a separate process), the agent
and the Gradio app all see the same data. "Sending" only marks the draft as sent and
saves a standard .eml file in outbox/sent/ that you can open in Outlook or Thunderbird.

Each draft also stores `facts` (the CRM details it was personalised with) and `method`
("ai", "template" or "edited"). Drafts created by the old generic version have no `method`;
the email tools rewrite those automatically.
"""
import json
import os
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

HERE = Path(__file__).resolve().parent
OUTBOX = HERE / "outbox"
SENT_DIR = OUTBOX / "sent"
DRAFTS_FILE = OUTBOX / "drafts.json"

SENDER_NAME = os.getenv("SENDER_NAME", "Sales Team")
SENDER_EMAIL = os.getenv("SENDER_EMAIL", "sales.demo@example.com")


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M")


def _load() -> dict:
    try:
        return json.loads(DRAFTS_FILE.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {"next_id": 1, "drafts": {}}


def _save(data: dict):
    OUTBOX.mkdir(exist_ok=True)
    DRAFTS_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------- drafts ----------
def create_draft(contact: dict, subject: str, body: str, reason: str = "", company: str = "",
                 draft_id: str = "", meta: dict | None = None) -> dict:
    """Create a new draft, or update an existing unsent one when draft_id is given.

    meta may hold {"facts": [...], "method": "ai" | "template" | "edited"}.
    """
    meta = meta or {}
    data = _load()
    existing = data["drafts"].get(draft_id) if draft_id else None
    if existing and existing["status"] == "draft":
        existing.update({"subject": subject, "body": body, "updated_at": _now(), "rev": existing.get("rev", 1) + 1})
        if reason:
            existing["reason"] = reason
        existing.update(meta)
        _save(data)
        return existing
    new_id = f"D-{data['next_id']:04d}"
    data["next_id"] += 1
    draft = {
        "id": new_id, "status": "draft", "contact_id": str(contact.get("id", "")),
        "to_name": contact.get("name", ""), "to_email": contact.get("email", ""),
        "company": company, "subject": subject, "body": body, "reason": reason,
        "facts": meta.get("facts", []), "method": meta.get("method", ""),
        "created_at": _now(), "updated_at": _now(), "sent_at": "", "rev": 1,
    }
    data["drafts"][new_id] = draft
    _save(data)
    return draft


def find_pending_for_contact(contact_id: str) -> dict | None:
    for d in _load()["drafts"].values():
        if d["contact_id"] == str(contact_id) and d["status"] == "draft":
            return d
    return None


def get_draft(draft_id: str) -> dict | None:
    return _load()["drafts"].get(draft_id)


def list_drafts(status: str | None = None) -> list[dict]:
    items = list(_load()["drafts"].values())
    if status:
        items = [d for d in items if d["status"] == status]
    return sorted(items, key=lambda d: d["id"], reverse=True)


def discard_draft(draft_id: str) -> dict:
    data = _load()
    d = data["drafts"].get(draft_id)
    if not d:
        raise ValueError(f"No draft with id {draft_id}.")
    if d["status"] != "draft":
        raise ValueError(f"Draft {draft_id} is already {d['status']}.")
    d["status"] = "discarded"
    d["updated_at"] = _now()
    d["rev"] = d.get("rev", 1) + 1
    _save(data)
    return d


# ---------- simulated send ----------
def send_simulated(draft_id: str) -> dict:
    """Pretend to send: mark as sent and save an .eml copy. Nothing leaves this computer."""
    data = _load()
    d = data["drafts"].get(draft_id)
    if not d:
        raise ValueError(f"No draft with id {draft_id}.")
    if d["status"] != "draft":
        raise ValueError(f"Draft {draft_id} is already {d['status']}.")
    if not d["to_email"]:
        raise ValueError("This contact has no email address, so the draft cannot be sent.")
    msg = EmailMessage()
    msg["From"] = f"{SENDER_NAME} <{SENDER_EMAIL}>"
    msg["To"] = f"{d['to_name']} <{d['to_email']}>" if d["to_name"] else d["to_email"]
    msg["Subject"] = d["subject"]
    msg["X-Demo-Mode"] = "simulated - not delivered"
    msg.set_content(d["body"])
    SENT_DIR.mkdir(parents=True, exist_ok=True)
    path = SENT_DIR / f"{draft_id}.eml"
    path.write_bytes(bytes(msg))
    d["status"] = "sent"
    d["sent_at"] = _now()
    d["updated_at"] = d["sent_at"]
    d["rev"] = d.get("rev", 1) + 1
    _save(data)
    return d


# ---------- compatibility ----------
def build_followup_text(contact: dict, company: str, deals: list[dict]) -> tuple[str, str]:
    """Old entry point (subject, body) kept for existing tests. Personalised drafts now come
    from email_writer.compose(), which receives the full CRM context."""
    import email_writer
    open_deals = [d for d in deals if (d.get("stage") or "").lower() not in ("closed won", "closed lost")]
    top = max(open_deals, key=lambda d: d.get("amount") or 0) if open_deals else None
    if top:
        top = {**top, "is_open": True}
    ctx = {"contact": contact, "company": company, "company_info": {}, "deals": deals, "primary_deal": top,
           "notes": [], "profile": "", "last_activity_days": None,
           "situation": "stale_deal" if top else "new_lead"}
    return email_writer.template_email(ctx)
