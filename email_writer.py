"""Writes PERSONALISED follow-up emails from CRM context.

Input  : the context dict from crm_tools.get_contact_context (person, company, deals,
         dated notes, communication preferences, situation).
Output : subject, body, the reason for the email and the list of facts it was built from.

Two writers share the same facts:
  1. AI writer       - Gemini or Ollama gets the facts plus strict rules and returns JSON.
  2. Template writer - deterministic, no LLM. Used when the AI writer is off, unreachable,
                       or returns something unsafe (invented numbers, placeholders, no greeting...).

.env settings
  EMAIL_WRITER   auto (default) | ollama | gemini | template
                 auto = Gemini when LLM_PROVIDER=gemini and a key exists, otherwise Ollama.
  EMAIL_MODEL    optional Ollama model just for emails (default: OLLAMA_MODEL, then qwen3:8b)
  EMAIL_TIMEOUT  seconds to wait for the model (default 60)
  SENDER_NAME, SENDER_TITLE, SENDER_COMPANY   used in the signature
"""
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:  # python-dotenv is optional here
    pass


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def signature() -> str:
    lines = [os.getenv("SENDER_NAME", "Sales Team")]
    tail = ", ".join(x for x in [os.getenv("SENDER_TITLE", ""), os.getenv("SENDER_COMPANY", "")] if x)
    if tail:
        lines.append(tail)
    return "\n".join(lines)


def _lower_first(s: str) -> str:
    return s[:1].lower() + s[1:] if s else s


def _strip_end(s: str) -> str:
    return (s or "").strip().rstrip(".;:, ")


def _short_deal(name: str) -> str:
    n = (name or "").strip()
    return n.split(" - ", 1)[1].strip() if " - " in n else n


def _a_an(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _fmt_date(iso: str) -> str:
    try:
        dt = datetime.strptime(iso, "%Y-%m-%d")
        return f"{dt.strftime('%b')} {dt.day}"
    except (TypeError, ValueError):
        return ""


def _first_name(ctx: dict) -> str:
    c = ctx.get("contact", {})
    first = (c.get("first_name") or "").strip()
    if first and first.lower() != "new":
        return first
    return "there"


def _company(ctx: dict) -> str:
    return ctx.get("company") or (ctx.get("contact") or {}).get("company") or ""


# --------------------------------------------------------------------------- #
# reading the CRM notes
# --------------------------------------------------------------------------- #
STEP_RE = re.compile(r"next steps?\s*:?\s*(.+?)(?:\.\s|\.$|$)", re.I)
ASK_FOR_RE = re.compile(
    r"\b(?:asked|asks|requested)(?: us)? for\s+(.+?)(?:[.;]|\s+(?:but|so)\s|\s+and (?:is|are|will|wants)\s|$)", re.I)
ASK_TO_RE = re.compile(r"\basked us to\s+(.+?)(?:[.;]|$)", re.I)


def note_hit(ctx: dict):
    """Newest open item found in the notes: ('step'|'ask_for'|'ask_to', text) or None."""
    for n in ctx.get("notes", []):
        text = n.get("text", "")
        m = STEP_RE.search(text)
        if m and len(m.group(1).split()) >= 2:
            return ("step", _strip_end(m.group(1)))
        m = ASK_FOR_RE.search(text)
        if m:
            return ("ask_for", _strip_end(m.group(1)))
        m = ASK_TO_RE.search(text)
        if m:
            return ("ask_to", _strip_end(m.group(1)))
    return None


def _prefs(ctx: dict) -> dict:
    text = (ctx.get("profile") or "").lower()
    return {"short": bool(re.search(r"\b(short|brief|concise|under (?:five|5) lines)\b", text)),
            "raw": ctx.get("profile") or ""}


def _style(instruction: str, prefs: dict) -> dict:
    t = (instruction or "").lower()
    longer = bool(re.search(r"longer|more detail|detailed|expand", t))
    shorter = bool(re.search(r"short|brief|concise|tighter|trim|less text", t))
    formal = bool(re.search(r"formal|professional", t))
    friendly = bool(re.search(r"friendly|casual|warm|informal", t))
    return {"short": (prefs["short"] or shorter) and not longer, "formal": formal and not friendly,
            "matched": longer or shorter or formal or friendly}


ROLE_LINES = [
    (r"procure|purchas|buyer|supply",
     "Since pricing, terms and delivery reliability matter most in your role, I will keep the next steps focused on those."),
    (r"\bcfo\b|financ|controller",
     "I can also put together a one-page summary of the expected return and payback so it is easy to review."),
    (r"\bit\b|technolog|\bcto\b|engineer|\bdevops\b",
     "I can share the technical and security details your team needs for the review."),
    (r"operat|logistic|distribution|fleet|warehouse",
     "I will keep the plan practical, with a focus on timing and the day-to-day impact on your team."),
    (r"market|brand|growth",
     "I can share a few examples of how similar teams approach this."),
    (r"export|trade|customs",
     "I can walk through how this handles your export documentation."),
    (r"\bceo\b|founder|owner|managing director|president",
     "I will keep this brief and focused on outcomes."),
]

STAGE_LINES = {
    "appointment scheduled": "I would like to confirm the details of our upcoming meeting.",
    "qualified to buy": "I would like to understand your requirements so we can suggest the right solution.",
    "presentation scheduled": "Do you have any questions about the presentation?",
    "decision maker bought-in": "Is there anything you need from us to move towards a decision?",
    "contract sent": "Have you had a chance to review the contract, and do you have any questions?",
}


def _role_line(title: str) -> str:
    t = (title or "").lower()
    for pattern, line in ROLE_LINES:
        if re.search(pattern, t):
            return line
    return ""


def _deal_of(ctx: dict, stage_id: str):
    matches = [d for d in ctx.get("deals", []) if d.get("stage_id") == stage_id]
    return matches[0] if matches else None


# --------------------------------------------------------------------------- #
# template writer (no LLM)
# --------------------------------------------------------------------------- #
def _subject(ctx: dict, first: str) -> str:
    sit, co = ctx.get("situation", "new_lead"), _company(ctx)
    deal = ctx.get("primary_deal")
    topic = _short_deal(deal["name"]) if deal else ""
    if sit == "active_deal":
        return f"{topic}: next steps"
    if sit == "stale_deal":
        return f"Checking in on {topic}"
    if sit == "overdue_deal":
        return f"{topic}: where do we stand?"
    if sit == "customer":
        won = _deal_of(ctx, "closedwon")
        return f"How is {_short_deal(won['name'])} going at {co}?" if won and co else f"How is everything going at {co}?"
    if sit == "revisit":
        lost = _deal_of(ctx, "closedlost")
        return f"Reconnecting about {_short_deal(lost['name'])}" if lost else f"Reconnecting with {co}"
    if sit == "nurture":
        return f"Following up on our conversation, {first}" if first != "there" else "Following up on our conversation"
    industry = (ctx.get("company_info") or {}).get("industry")
    if industry and co:
        return f"Introduction: working with {industry} teams like {co}"
    return f"Introduction from {os.getenv('SENDER_COMPANY') or os.getenv('SENDER_NAME', 'our team')}"


def template_email(ctx: dict, instruction: str = "") -> tuple[str, str]:
    first, co = _first_name(ctx), _company(ctx)
    info = ctx.get("company_info") or {}
    title = (ctx.get("contact") or {}).get("job_title", "")
    sit, days = ctx.get("situation", "new_lead"), ctx.get("last_activity_days")
    deal = ctx.get("primary_deal")
    topic = _short_deal(deal["name"]) if deal else ""
    prefs = _prefs(ctx)
    st = _style(instruction, prefs)
    hit = note_hit(ctx)
    when = _fmt_date(ctx.get("last_activity_date", ""))

    # opener: what this email is about, and why now
    if sit == "overdue_deal":
        gap = f"It has been {days} days since we last spoke and I" if days is not None else "I"
        opener = f"I wanted to check in on {topic}. {gap} want to make sure we are still on track."
    elif sit == "stale_deal":
        opener = (f"It has been {days} days since we last spoke about {topic}, so I wanted to check in and see where things stand."
                  if days is not None else f"I wanted to reach out about {topic} and see how I can help move it forward.")
    elif sit == "active_deal":
        opener = (f"Thank you for your time on {when}. " if when else "Thank you for your time recently. ") + \
                 f"I wanted to follow up on our {topic} discussion."
    elif sit == "customer":
        won = _deal_of(ctx, "closedwon")
        what = _short_deal(won["name"]) if won else "our work together"
        opener = f"I hope things are going well at {co or 'your end'}. Since we wrapped up {what}, I wanted to check how it is working for you."
    elif sit == "revisit":
        lost = _deal_of(ctx, "closedlost")
        what = _short_deal(lost["name"]) if lost else "our last discussion"
        opener = f"It has been a while since we spoke about {what}. Plans change, so I wanted to reconnect and hear what you are focused on now."
    elif sit == "nurture":
        opener = "I wanted to follow up on our recent conversation" + (f" on {when}" if when else "") + " and see how I can help."
    else:
        industry, city = info.get("industry"), info.get("city")
        about = f"{co}, {_a_an(industry)} {industry} business" + (f" based in {city}" if city else "") if industry and co else (co or "your company")
        opener = f"I am reaching out to introduce myself. I came across {about}, and I would like to learn more about what you are working on."
        if title:
            opener += f" As {title}, you seemed like the right person to speak to."

    # middle: the open item from the notes, else the stage, plus a role-aware line
    middle = []
    if hit:
        kind, text = hit
        if kind == "step":
            middle.append(f"I am ready to {_lower_first(text)}, and can get that over to you shortly.")
        elif kind == "ask_for":
            middle.append(f"I also wanted to follow up on your request for {_lower_first(text)}.")
        else:
            middle.append(f"I also wanted to follow up on your request that we {_lower_first(text)}.")
    elif deal and deal.get("is_open"):
        middle.append(STAGE_LINES.get((deal.get("stage") or "").lower(),
                                      "I would like to understand what you need next from us."))
    role = _role_line(title)
    if role and sit not in ("new_lead",):
        middle.append(role)

    # call to action
    if sit in ("new_lead", "nurture", "revisit"):
        cta = "Would you be open to a short call this week to see whether we can help?"
    elif st["short"]:
        cta = "Do you have 10 minutes for a quick call this week?"
    else:
        cta = "Would you have 15 minutes this week for a quick call to agree on the next steps?"

    middle = middle[:1] if st["short"] else middle
    paragraphs = [opener + (" " + middle[0] if middle else "")]
    if len(middle) > 1:
        paragraphs.append(" ".join(middle[1:]))
    paragraphs.append(cta)
    greeting = f"Dear {first}," if st["formal"] else f"Hi {first},"
    close = "Kind regards," if st["formal"] else "Best regards,"
    body = greeting + "\n\n" + "\n\n".join(paragraphs) + f"\n\n{close}\n{signature()}"
    return _subject(ctx, first), body


# --------------------------------------------------------------------------- #
# facts + reason (shown next to every draft)
# --------------------------------------------------------------------------- #
def facts_used(ctx: dict, hit=None) -> list[str]:
    facts = []
    c, info, deal = ctx.get("contact", {}), ctx.get("company_info") or {}, ctx.get("primary_deal")
    if c.get("job_title"):
        facts.append(f"Role: {c['job_title']}")
    if _company(ctx):
        facts.append("Company: " + _company(ctx) + (f" ({info['industry']})" if info.get("industry") else ""))
    if deal:
        facts.append(f"Deal: {_short_deal(deal['name'])} ({deal.get('stage', '')})")
    days = ctx.get("last_activity_days")
    facts.append("Never contacted" if days is None else f"Last activity: {days} days ago")
    if hit:
        label = {"step": "Next step", "ask_for": "They asked for", "ask_to": "They asked us to"}[hit[0]]
        text = hit[1] if len(hit[1]) <= 55 else hit[1][:52].rsplit(" ", 1)[0] + "..."
        facts.append(f"{label}: {text}")
    if _prefs(ctx)["short"]:
        facts.append("Prefers short emails")
    return facts


def reason(ctx: dict, hit=None) -> str:
    deal, days = ctx.get("primary_deal"), ctx.get("last_activity_days")
    bits = []
    if deal:
        bits.append(f"open deal {deal['name']} ({int(deal.get('amount') or 0):,})")
        if deal.get("overdue"):
            bits.append(f"close date passed {abs(deal['days_to_close'])} days ago")
    bits.append("never contacted" if days is None else f"last activity {days} days ago")
    if hit and hit[0] == "step":
        bits.append(f"next step: {hit[1][:50]}")
    return "; ".join(bits)


# --------------------------------------------------------------------------- #
# AI writer
# --------------------------------------------------------------------------- #
SITUATION_TEXT = {
    "new_lead": "A new lead we have never contacted. This is a first introduction.",
    "nurture": "We have talked before but there is no open deal. Keep the conversation going.",
    "active_deal": "An open deal with recent contact. Follow up on the latest conversation.",
    "stale_deal": "An open deal that has gone quiet. Re-engage warmly.",
    "overdue_deal": "An open deal that is past its planned close date. Check in and ask where things stand.",
    "customer": "An existing customer. Check in on how things are going.",
    "revisit": "A deal we lost earlier. Reconnect without pressure.",
}


def _payload(ctx: dict, instruction: str) -> dict:
    info, deal = ctx.get("company_info") or {}, ctx.get("primary_deal")
    c = ctx.get("contact", {})
    return {
        "recipient": {"first_name": _first_name(ctx), "job_title": c.get("job_title") or None},
        "company": {"name": _company(ctx) or None, "industry": info.get("industry") or None,
                    "city": info.get("city") or None, "about": info.get("description") or None},
        "situation": SITUATION_TEXT.get(ctx.get("situation"), SITUATION_TEXT["new_lead"]),
        "days_since_last_contact": ctx.get("last_activity_days"),
        "deal": ({"topic": _short_deal(deal["name"]), "what_it_covers": deal.get("description") or None}
                 if deal else None),
        "recent_notes_newest_first": [{"days_ago": n["days_ago"], "note": n["text"][:350]}
                                      for n in ctx.get("notes", [])[:3]],
        "how_they_like_to_be_contacted": ctx.get("profile") or None,
    }


def _prompt(ctx: dict, instruction: str) -> str:
    st = _style(instruction, _prefs(ctx))
    length = "at most 60 words" if st["short"] else "between 80 and 130 words"
    extra = f"\nExtra instruction from the user: {instruction}" if instruction else ""
    return (
        f"Write ONE sales follow-up email from {os.getenv('SENDER_NAME', 'Sales Team')}"
        f"{' at ' + os.getenv('SENDER_COMPANY') if os.getenv('SENDER_COMPANY') else ''}.\n"
        "Rules:\n"
        "- Use ONLY the facts in CONTEXT. Never invent products, prices, discounts, meetings, deadlines or results.\n"
        "- Do not mention internal CRM data: deal amounts, priority, pipeline stages, lead status.\n"
        "- Do not reveal anything a competitor said or any internal opinion in the notes.\n"
        "- Refer naturally to the most recent conversation or open item from the notes in the first two sentences.\n"
        "- Match the recipient's role and communication preferences. Warm, specific and human. No buzzwords, "
        "no 'I hope this email finds you well'.\n"
        f"- Length: {length}. Plain text, short paragraphs.\n"
        "- End with one clear, low-friction call to action (a short call).\n"
        f"- Start with a greeting using the first name and end with this signature:\n{signature()}\n"
        'Return ONLY a JSON object with the keys "subject" and "body".'
        f"{extra}\n\nCONTEXT:\n{json.dumps(_payload(ctx, instruction), ensure_ascii=False)}"
    )


def _text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def _gemini_key():
    for k, v in os.environ.items():
        if k.lower() == "gemini_api_key" and v.strip():
            return v.strip()
    return None


def _invoke_llm(prompt: str) -> str:
    mode = os.getenv("EMAIL_WRITER", "auto").lower()
    provider = mode if mode in ("ollama", "gemini") else os.getenv("LLM_PROVIDER", "ollama").lower()
    timeout = float(os.getenv("EMAIL_TIMEOUT", "60"))
    if provider == "gemini" and _gemini_key():
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
            model = ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite"),
                                           google_api_key=_gemini_key(), max_retries=0, timeout=timeout,
                                           temperature=0.4)
            return _text(model.invoke(prompt).content)
        except Exception as e:  # noqa: BLE001
            if mode == "gemini":
                raise
            print(f"[email_writer] Gemini failed ({str(e)[:120]}), trying Ollama", file=sys.stderr)
    from langchain_ollama import ChatOllama
    kwargs = dict(model=os.getenv("EMAIL_MODEL") or os.getenv("OLLAMA_MODEL", "qwen3:8b"),
                  temperature=0.4, num_ctx=4096, num_predict=500, format="json")
    if os.getenv("OLLAMA_BASE_URL"):
        kwargs["base_url"] = os.getenv("OLLAMA_BASE_URL")
    try:
        model = ChatOllama(**kwargs, reasoning=False, client_kwargs={"timeout": timeout})
    except TypeError:
        model = ChatOllama(**kwargs)
    return _text(model.invoke(prompt).content)


def _validate(raw: str, ctx: dict):
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(raw[start:end + 1])
    except ValueError:
        return None
    subject = re.sub(r"^subject:\s*", "", str(obj.get("subject", "")).strip().strip('"'), flags=re.I)
    body = str(obj.get("body", "")).replace("\\n", "\n").strip()
    if not subject or len(subject) > 90 or not body:
        return None
    words = len(body.split())
    if words < 25 or words > 230:
        return None
    first = _first_name(ctx)
    if first != "there" and first.lower() not in body.lower()[:80]:
        return None
    if re.search(r"[\[\]{}]|<[^>]+>|\bCONTEXT\b|as an ai", body, re.I):
        return None
    for d in ctx.get("deals", []):   # never leak internal deal values
        amt = int(d.get("amount") or 0)
        if amt >= 1000 and (f"{amt:,}" in body or str(amt) in body or re.search(rf"\b{amt // 1000}\s?k\b", body, re.I)):
            return None
    if os.getenv("SENDER_NAME", "Sales Team").lower() not in body.lower():
        body = body.rstrip() + f"\n\nBest regards,\n{signature()}"
    return subject, body


def ai_email(ctx: dict, instruction: str = ""):
    """Returns (subject, body) from the LLM, or raises / returns None when it cannot be trusted."""
    return _validate(_invoke_llm(_prompt(ctx, instruction)), ctx)


# --------------------------------------------------------------------------- #
# public entry point
# --------------------------------------------------------------------------- #
def compose(ctx: dict, instruction: str = "") -> dict:
    instruction = (instruction or "").strip()
    hit = note_hit(ctx)
    result, method = None, "template"
    if os.getenv("EMAIL_WRITER", "auto").lower() != "template":
        try:
            result = ai_email(ctx, instruction)
            if result:
                method = "ai"
            else:
                print("[email_writer] AI draft failed the safety checks, using the template", file=sys.stderr)
        except Exception as e:  # noqa: BLE001
            print(f"[email_writer] AI writer unavailable, using the template: {str(e)[:160]}", file=sys.stderr)
    if not result:
        result = template_email(ctx, instruction)
    subject, body = result
    out = {"subject": subject, "body": body, "method": method,
           "reason": reason(ctx, hit), "facts": facts_used(ctx, hit)}
    if method == "template" and instruction and not _style(instruction, _prefs(ctx))["matched"]:
        out["note"] = ("The AI writer is not available, so only length and tone changes can be applied "
                       "automatically. Ask for shorter, longer, more formal or friendlier, or give the exact text.")
    return out
