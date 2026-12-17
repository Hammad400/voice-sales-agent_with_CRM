"""Email tools for the agent. Drafts are stored locally; sending is SIMULATED (no mail server).

Every draft is written from the CRM context of the person (role, company, deals, dated notes,
communication preferences) by email_writer, so no two drafts look alike.
"""
import crm_tools
import email_store as store
import email_writer as writer


def _brief(d: dict) -> dict:
    return {"draft_id": d["id"], "to": f"{d['to_name']} <{d['to_email']}>", "subject": d["subject"],
            "status": d["status"], "reason": d.get("reason", ""),
            "personalised_with": d.get("facts", []), "written_by": d.get("method") or "legacy"}


def _make_draft(ctx: dict, draft_id: str = "", instruction: str = "") -> tuple[dict, dict]:
    out = writer.compose(ctx, instruction)
    d = store.create_draft(ctx["contact"], out["subject"], out["body"], out["reason"], ctx.get("company", ""),
                           draft_id=draft_id, meta={"facts": out["facts"], "method": out["method"]})
    return d, out


def draft_followup_email(contact_id: str, instruction: str = "") -> dict:
    """Prepare a personalised follow-up email DRAFT for one contact (get contact_id from find_contacts first). Optional instruction such as 'short' or 'more formal'. The draft is saved for review and is NOT sent."""
    ctx = crm_tools.get_contact_context(contact_id)
    contact = ctx["contact"]
    if not contact.get("email"):
        raise ValueError(f"{contact.get('name')} has no email address in HubSpot, so no email can be drafted.")
    existing = store.find_pending_for_contact(contact_id)
    if existing and existing.get("method") and not instruction:
        return {"already_drafted": True, **_brief(existing), "body": existing["body"]}
    d, out = _make_draft(ctx, existing["id"] if existing else "", instruction)   # legacy generic drafts are rewritten
    return {**_brief(d), "body": d["body"], **({"note": out["note"]} if out.get("note") else {})}


def draft_followup_emails(limit: int = 3, days: int = 7) -> dict:
    """Find the contacts who most need a follow-up (deal past its close date, silent for N days or more, never contacted, big open deal) and prepare a personalised DRAFT email for each. Drafts are saved for review and are NOT sent."""
    ranked = crm_tools.get_followup_contacts(limit=limit, days=days)
    drafts = []
    for item in ranked:
        ctx = crm_tools.get_contact_context(item["id"])
        existing = store.find_pending_for_contact(item["id"])
        if existing and existing.get("method"):
            drafts.append({**_brief(existing), "note": "draft already existed"})
            continue
        d, _ = _make_draft(ctx, existing["id"] if existing else "")
        drafts.append({**_brief(d), "why_this_contact": item["reason"]})
    return {"drafts": drafts, "note": "Drafts are saved for review. Nothing has been sent."}


def redraft_email(draft_id: str, instruction: str) -> dict:
    """Rewrite an existing unsent draft from fresh CRM context following an instruction, for example 'shorter', 'more formal', 'friendlier', 'longer', or 'mention the revised quote'. Keeps the same draft_id."""
    d = store.get_draft(draft_id)
    if not d:
        raise ValueError(f"No draft with id {draft_id}.")
    if d["status"] != "draft":
        raise ValueError(f"Draft {draft_id} is already {d['status']}.")
    ctx = crm_tools.get_contact_context(d["contact_id"], fresh=True)
    new, out = _make_draft(ctx, draft_id, instruction)
    return {**_brief(new), "body": new["body"], **({"note": out["note"]} if out.get("note") else {})}


def save_email_draft(contact_id: str, subject: str, body: str, draft_id: str = "") -> dict:
    """Save exact email text given by the user as a DRAFT. Pass draft_id to update an existing draft. NOT sent."""
    ctx = crm_tools.get_contact_context(contact_id)
    contact = ctx["contact"]
    if not contact.get("email"):
        raise ValueError(f"{contact.get('name')} has no email address in HubSpot.")
    d = store.create_draft(contact, subject.strip(), body.strip(), "", ctx["company"],
                           draft_id=draft_id, meta={"method": "edited"})
    return {**_brief(d), "body": d["body"]}


def list_email_drafts() -> list[dict]:
    """List the email drafts that are waiting to be sent."""
    return [_brief(d) for d in store.list_drafts("draft")]


def discard_email_draft(draft_id: str) -> dict:
    """Discard (delete) an unsent email draft."""
    return _brief(store.discard_draft(draft_id))


def send_email(draft_id: str) -> dict:
    """WRITE ACTION. Send a prepared email draft. No mail server is connected, so this is a SIMULATED send: the draft is marked as sent and saved to the outbox folder."""
    d = store.send_simulated(draft_id)
    return {"sent": True, "simulated": True, "to": f"{d['to_name']} <{d['to_email']}>",
            "subject": d["subject"], "note": "Simulated send: saved in the outbox folder, nothing was delivered."}


ALL_TOOLS = [draft_followup_email, draft_followup_emails, redraft_email, save_email_draft,
             list_email_drafts, discard_email_draft, send_email]
