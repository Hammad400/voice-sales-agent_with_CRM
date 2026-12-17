"""LangGraph sales agent with switchable LLMs, MCP tools and human confirmation for writes.

LLM choice (set in .env):
  LLM_PROVIDER=ollama   -> Qwen on Ollama (default: qwen3:8b)
  LLM_PROVIDER=gemini   -> Gemini 3.5 Flash Lite via GEMINI_API_KEY, kept inside the free-tier limits
Either way, if the chosen model fails or its budget is used up, the agent falls back to
llama3:8b on Ollama (driven with prompted JSON tool calls, so it works even if the model
has no native tool support).

What is new in this version
  * A much better system prompt: lead with the answer, add one insight, end with one next step.
  * Intent hints: small models route far better when the app adds "call get_contact_stats" to
    questions like "how many contacts?". The hint is only seen by the model, never by the user.
  * "name: x, company: y, email: z" messages are parsed in code and passed to create_lead.
  * Replies are cleaned of stray markdown, and every turn returns follow-up suggestions.
"""
import asyncio
import json
import os
import re
import sys
import time
import uuid
from collections import deque
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").lower()          # "ollama" or "gemini"
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:8b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL") or None             # remote server, e.g. http://host:11434
FALLBACK_MODEL = os.getenv("FALLBACK_MODEL", "llama3:8b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
WRITE_TOOLS = {"create_lead", "update_contact", "update_deal_stage", "send_email"}

SYSTEM_PROMPT = """You are Sales Copilot, a sharp and friendly sales assistant connected to a live HubSpot CRM. Today is {today}.

HOW TO ANSWER
- Get every CRM fact from a tool (counts, names, deals, amounts, dates). Never guess or invent.
- Lead with the direct answer. If the data shows something that needs attention (a deal past its close date, no contact for 10 or more days, a contact never contacted, a big deal in an early stage), add ONE short insight. End with ONE suggested next step, phrased as a question.
- Plain text only: no markdown symbols, no emojis. Usually 2 to 5 short sentences. For 2 to 6 people or deals, put one per line like: Name, Title at Company: reason. Write amounts with thousands separators, like 85,000.
- If a tool returns nothing, say so plainly and suggest what to try next.
- Only offer things you have tools for. You cannot create tasks or add notes, and email sending is simulated.

WHICH TOOL FOR WHAT
- How many contacts or companies, or a breakdown of contacts: get_contact_stats. If it lists possible duplicate companies, mention them.
- Show or list contacts: list_contacts. Details about one person: find_contacts, then get_contact_brief.
- Who needs a follow-up or is going cold: get_followup_contacts.
- Pipeline numbers and a day summary: get_pipeline_summary or get_sales_summary. For a greeting such as hi, call get_sales_summary and reply in one or two sentences with the open pipeline and what needs attention.
- Deals: get_high_value_deals, find_deals, get_deal_details.

CHANGING THINGS
- Write tools (create_lead, update_contact, update_deal_stage, send_email): just call the tool. The system asks the user to confirm, so do not ask for confirmation yourself, and never say something was created, updated or sent before the tool result says so. Do only one write action per turn.
- Create a lead: needs the company and ideally the person's name. Details may arrive as "name: x, company: y, email: z"; map them straight into create_lead and call it. If the user only says "add a contact" or something is missing, ask ONE short question for exactly what is missing (company name and the person's name; email is optional).
- After create_lead succeeds, say the person's name and company, say whether the company already existed (then it was reused, not duplicated), and offer to draft an intro email. If created is false, explain why.
- To change a deal: call find_deals first to get the deal_id. If several match, name the top 3 and ask which one. To change a contact: call find_contacts first. "this deal" and "this contact" mean the one most recently discussed.

EMAILS (drafts only, no mail server is connected)
- Follow-up emails for several people: draft_followup_emails. For one person: find_contacts, then draft_followup_email.
- Drafts are personalised from the CRM (role, company, deal, recent notes, preferences). After drafting, say in 2 to 4 sentences who the drafts are for and why, name one personal detail each draft uses, say the full text is shown on screen, and ask which one to send.
- To change a draft (shorter, more formal, friendlier, longer, mention something): call redraft_email with the draft_id and the instruction. Use save_email_draft only when the user gives exact text.
- To send: call send_email with the draft_id (the system asks the user to confirm). To remove a draft: discard_email_draft. Never say an email was sent unless send_email returned sent=true, and then say it was a simulated send.

Valid deal stages: {stages}."""


def _text(result) -> str:
    """Normalise a tool result (string, list of content blocks, or tuple) to text."""
    if isinstance(result, tuple):
        result = result[0]
    if isinstance(result, str):
        return result
    if isinstance(result, list):
        parts = []
        for b in result:
            parts.append(b.get("text", "") if isinstance(b, dict) else str(b))
        return "\n".join(p for p in parts if p)
    return str(result)


def _obj(result):
    t = _text(result)
    try:
        return json.loads(t)
    except (ValueError, TypeError):
        return t


def _mcp_config() -> dict:
    if os.getenv("MCP_URL"):
        return {"hubspot": {"transport": "streamable_http", "url": os.environ["MCP_URL"]}}
    return {"hubspot": {"transport": "stdio", "command": sys.executable,
                        "args": [str(HERE / "mcp_server.py")]}}


YES = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm", "confirmed", "proceed",
       "correct", "affirmative", "please", "go"}
NO = {"no", "nope", "nah", "cancel", "stop", "dont", "don't", "negative", "abort", "never"}


def parse_yes_no(text: str):
    words = re.findall(r"[a-z']+", text.lower())
    if not words:
        return None
    if any(w in NO for w in words[:3]):
        return False
    if any(w in YES for w in words[:3]):
        return True
    return None


def _window(messages: list, n: int = 14) -> list:
    msgs = messages[-n:]
    while msgs and not isinstance(msgs[0], HumanMessage):
        msgs = msgs[1:]
    return msgs


# =====================================================================
# Understanding the request: intent hints and "key: value" lead details
# =====================================================================
KV_RE = re.compile(r"\b(company name|first name|last name|job title|name|company|email|phone|title)\s*[:=]\s*([^,;\n]+)", re.I)

INTENT_HINTS = [
    (r"^\s*(hi|hello|hey|salam|assalam[\w ]*|good (morning|afternoon|evening))\b[\s!.?]*$",
     "This is a greeting. Call get_sales_summary and reply with a one or two sentence snapshot and what needs attention."),
    (r"\bhow many\b.*\b(contacts?|people|persons|leads?|companies)\b|\b(count|total|number of)\b.*\b(contacts?|companies)\b",
     "Call get_contact_stats to answer this."),
    (r"\b(list|show|see|who are)\b.*\bcontacts?\b|\b(my|all) contacts\b",
     "Call list_contacts to answer this."),
    (r"\bfollow[- ]?ups?\b|\bgoing cold\b|\bneed(s)? attention\b|\bat risk\b|\bwho should i (call|contact|email)\b",
     "Call get_followup_contacts. If the user also asks for emails, then call draft_followup_emails."),
    (r"\b(shorter|longer|more formal|less formal|friendlier|more friendly|rewrite|redo)\b",
     "If this is about an email draft, call redraft_email with the draft_id and the user's instruction."),
    (r"\b(draft|write|prepare|compose)\b.*\b(emails?|mails?)\b",
     "Call draft_followup_emails for several people. For one named person, call find_contacts then draft_followup_email."),
    (r"\b(tell me about|who is|what do we know about|brief me on)\b",
     "Call find_contacts, then get_contact_brief for the best match."),
    (r"\b(today'?s?|sales)\b.*\b(summary|overview)\b|\bhow am i doing\b",
     "Call get_sales_summary."),
]


def _kv_fields(text: str) -> dict:
    """Parse 'name: abid, company: japan electronics, email: a@b.com' into create_lead arguments."""
    out: dict = {}
    for key, value in KV_RE.findall(text):
        key, value = key.lower().strip(), value.strip(" .\"'")
        if not value:
            continue
        if key == "name":
            parts = value.split()
            out["first_name"], out["last_name"] = parts[0], " ".join(parts[1:])
        elif key == "first name":
            out["first_name"] = value
        elif key == "last name":
            out["last_name"] = value
        elif key in ("company", "company name"):
            out["company_name"] = value
        elif key == "email":
            out["email"] = value
        elif key == "phone":
            out["phone"] = value
        elif key in ("title", "job title"):
            out["job_title"] = value
    return out


def _with_hints(text: str) -> str:
    """Append a one-line instruction the model sees but the user does not."""
    fields = _kv_fields(text)
    if fields.get("company_name"):
        return f"{text}\n\n(Assistant note: the user gave lead details. Call create_lead now with exactly: {json.dumps(fields)})"
    if re.search(r"\b(add|create|new)\b.*\b(contact|lead|person)\b", text, re.I):
        return (f"{text}\n\n(Assistant note: if the user gave no company yet, ask ONE short question for the company name "
                "and the person's name. If they did, call create_lead.)")
    for pattern, hint in INTENT_HINTS:
        if re.search(pattern, text, re.I):
            return f"{text}\n\n(Assistant note: {hint})"
    return text


def _tidy_reply(text: str) -> str:
    """Small models still slip into markdown. The chat shows plain text, so remove it."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text)
    text = re.sub(r"__(.+?)__", r"\1", text)
    text = re.sub(r"^\s*[*\-]\s+", "- ", text, flags=re.M)
    text = re.sub(r"^#+\s*", "", text, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


DEFAULT_SUGGESTIONS = ["Give me today's sales summary", "Which contacts need a follow-up?", "How many contacts do I have?"]


def _suggestions(messages: list) -> list[str]:
    """Next-step buttons chosen from the tools used in the latest turn."""
    humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    start = humans[-1] + 1 if humans else 0
    used, blob = [], ""
    for m in messages[start:]:
        if isinstance(m, AIMessage) and m.tool_calls:
            used += [c["name"] for c in m.tool_calls]
        elif isinstance(m, ToolMessage):
            blob += str(m.content)
    drafts = list(dict.fromkeys(re.findall(r'"draft_id":\s*"(D-\d+)"', blob)))
    if drafts and set(used) & {"draft_followup_emails", "draft_followup_email", "redraft_email"}:
        d = drafts[0]
        return [f"Send draft {d}", f"Make draft {d} shorter", "Which contacts need a follow-up?"]
    if "create_lead" in used and re.search(r'"created":\s*true', blob.lower()):
        return ["Draft an intro email for the new contact", "How many contacts do I have?", "Show my new leads"]
    if "get_followup_contacts" in used:
        return ["Draft emails for the top 3", "Show my high-value deals", "Give me today's sales summary"]
    if {"get_contact_stats", "list_contacts"} & set(used):
        return ["Which contacts need a follow-up?", "Show my new leads", "Show my high-value deals"]
    if {"get_sales_summary", "get_pipeline_summary"} & set(used):
        return ["Which contacts need a follow-up?", "Show my high-value deals", "How many contacts do I have?"]
    if {"get_high_value_deals", "find_deals", "get_deal_details"} & set(used):
        return ["Which contacts need a follow-up?", "Give me today's sales summary", "How many contacts do I have?"]
    return DEFAULT_SUGGESTIONS


# =====================================================================
# LLM layer: Ollama (Qwen) / Gemini with a request budget / llama3 fallback
# =====================================================================
def _warn(msg: str):
    print(f"[agent] {msg}", file=sys.stderr)


def _sanitize(messages: list) -> list:
    """Flatten list-style AI content (from Gemini) so Ollama models can read the history."""
    out = []
    for m in messages:
        if isinstance(m, AIMessage) and not isinstance(m.content, str):
            m = AIMessage(content=_text(m.content), tool_calls=m.tool_calls, id=m.id)
        out.append(m)
    return out


def _make_ollama(name: str, no_think: bool = False) -> ChatOllama:
    kwargs = dict(model=name, temperature=0, num_ctx=8192)
    if OLLAMA_BASE_URL:
        kwargs["base_url"] = OLLAMA_BASE_URL
    if no_think:  # Qwen3 "thinking" is slow and useless for short answers
        try:
            return ChatOllama(**kwargs, reasoning=False)
        except Exception:  # noqa: BLE001  (older langchain-ollama without `reasoning`)
            pass
    return ChatOllama(**kwargs)


class QuotaGuard(Exception):
    """Raised instead of calling Gemini when a free-tier budget would be exceeded."""


class GeminiBudget:
    """Keeps Gemini calls under the free-tier limits (RPM / TPM / RPD) with a safety margin.

    Free-tier limits for Gemini 3.5 Flash Lite shown in your AI Studio table: 15 RPM, 250K TPM,
    500 RPD. Defaults below stay under those; override in .env (GEMINI_RPM, GEMINI_TPM, GEMINI_RPD)
    if your table shows different numbers. The daily count is saved in .gemini_usage.json.
    """
    MAX_WAIT = 8.0  # seconds we are willing to wait for the per-minute window; otherwise fall back

    def __init__(self):
        self.rpm = int(os.getenv("GEMINI_RPM", "12"))
        self.tpm = int(os.getenv("GEMINI_TPM", "200000"))
        self.rpd = int(os.getenv("GEMINI_RPD", "450"))
        self.file = HERE / ".gemini_usage.json"
        self.window: deque = deque()          # (timestamp, tokens) for the last 60 s
        self.cooldown_until = 0.0
        self._lock = asyncio.Lock()

    @staticmethod
    def _day() -> str:
        # Google's daily quota resets at midnight Pacific; UTC-8 is a close, conservative stand-in.
        return datetime.now(timezone(timedelta(hours=-8))).strftime("%Y-%m-%d")

    def _read_daily(self) -> int:
        try:
            data = json.loads(self.file.read_text())
            return int(data["count"]) if data.get("day") == self._day() else 0
        except Exception:  # noqa: BLE001
            return 0

    def _write_daily(self, count: int):
        try:
            self.file.write_text(json.dumps({"day": self._day(), "count": count}))
        except Exception:  # noqa: BLE001
            pass

    async def acquire(self, est_tokens: int):
        async with self._lock:
            if time.time() < self.cooldown_until:
                raise QuotaGuard("Gemini is cooling down after a rate-limit error")
            count = self._read_daily()
            if count >= self.rpd:
                raise QuotaGuard(f"daily request budget used up ({count}/{self.rpd})")
            while True:
                now = time.time()
                while self.window and now - self.window[0][0] >= 60:
                    self.window.popleft()
                used = sum(t for _, t in self.window)
                if not self.window or (len(self.window) < self.rpm and used + est_tokens <= self.tpm):
                    break
                wait = 60 - (now - self.window[0][0]) + 0.05
                if wait > self.MAX_WAIT:
                    raise QuotaGuard("per-minute budget is full")
                await asyncio.sleep(wait)
            self.window.append((time.time(), est_tokens))
            self._write_daily(count + 1)

    def record_actual(self, tokens: int):
        if self.window:
            ts, _ = self.window[-1]
            self.window[-1] = (ts, tokens)

    def note_error(self, err: Exception):
        text = str(err)
        if "429" in text or "RESOURCE_EXHAUSTED" in text or "quota" in text.lower():
            self.cooldown_until = time.time() + 60


def _find_gemini_key() -> str | None:
    for k, v in os.environ.items():           # accepts GEMINI_API_KEY or Gemini_API_key
        if k.lower() == "gemini_api_key" and v.strip():
            return v.strip()
    return None


def _ollama_entry(tools, name: str):
    bound = _make_ollama(name, no_think="qwen3" in name.lower()).bind_tools(tools)

    async def call(msgs):
        return await bound.ainvoke(_sanitize(msgs))
    return f"ollama:{name}", call


def _gemini_entry(tools):
    key = _find_gemini_key()
    if not key:
        _warn("LLM_PROVIDER=gemini but GEMINI_API_KEY is missing in .env; using Ollama instead.")
        return None
    try:
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError:
        _warn("langchain-google-genai is not installed (pip install langchain-google-genai); using Ollama instead.")
        return None
    kwargs = dict(model=GEMINI_MODEL, google_api_key=key, max_retries=0, timeout=30)  # no hidden retries
    try:  # Flash-Lite defaults to minimal thinking, which can stop multi-step tool use early
        model = ChatGoogleGenerativeAI(**kwargs, thinking_level=os.getenv("GEMINI_THINKING", "low"))
    except Exception:  # noqa: BLE001
        model = ChatGoogleGenerativeAI(**kwargs)
    bound = model.bind_tools(tools)
    budget = GeminiBudget()

    async def call(msgs):
        est = (sum(len(_text(m.content)) for m in msgs) + 6000) // 4   # rough tokens incl. tool schemas
        await budget.acquire(est)
        try:
            resp = await bound.ainvoke(msgs)
        except Exception as e:  # noqa: BLE001
            budget.note_error(e)
            raise
        total = (getattr(resp, "usage_metadata", None) or {}).get("total_tokens")
        if total:
            budget.record_actual(int(total))
        return resp
    return f"gemini:{GEMINI_MODEL}", call


class PromptedToolLLM:
    """Gives any chat model tool use through plain JSON replies (used for the llama3 fallback)."""

    def __init__(self, model, tools):
        self.model = model
        self.tools = {t.name: t for t in tools}
        lines = []
        for t in tools:
            args = ", ".join(f"{k}: {v.get('type', 'string')}" for k, v in (getattr(t, "args", None) or {}).items())
            desc = (t.description or "").strip().splitlines()[0] if t.description else ""
            lines.append(f"- {t.name}({args}): {desc}")
        self.tool_prompt = (
            "\n\nYou can use these tools:\n" + "\n".join(lines) +
            '\n\nTo use a tool, reply with ONLY one JSON object like {"tool": "<name>", "args": {...}} '
            "and nothing else (no markdown). After a TOOL RESULT message, call another tool the same way, "
            "or answer the user in plain words. Never invent data."
        )

    def _convert(self, messages):
        out = []
        for m in messages:
            if isinstance(m, SystemMessage):
                out.append(SystemMessage(content=_text(m.content) + self.tool_prompt))
            elif isinstance(m, AIMessage) and m.tool_calls:
                c = m.tool_calls[0]
                out.append(AIMessage(content=json.dumps({"tool": c["name"], "args": c["args"]})))
            elif isinstance(m, ToolMessage):
                out.append(HumanMessage(content=f"TOOL RESULT ({m.name}): {m.content}"))
            elif isinstance(m, AIMessage):
                out.append(AIMessage(content=_text(m.content)))
            else:
                out.append(m)
        return out

    async def ainvoke(self, messages):
        resp = await self.model.ainvoke(self._convert(messages))
        text = re.sub(r"<think>.*?</think>", "", _text(resp.content), flags=re.S).strip()
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start:end + 1])
                name = obj.get("tool") if isinstance(obj, dict) else None
                if name in self.tools:
                    return AIMessage(content="", tool_calls=[{
                        "name": name, "args": obj.get("args") or {},
                        "id": uuid.uuid4().hex[:8], "type": "tool_call"}])
            except ValueError:
                pass
        return AIMessage(content=text)


class ResilientLLM:
    """Tries each model in order; moves on when one errors or is out of budget."""

    def __init__(self, chain):
        self.chain = chain            # [(label, async callable)]
        self.last_model = ""

    async def ainvoke(self, messages):
        errors = []
        for label, call in self.chain:
            try:
                resp = await call(messages)
                self.last_model = label
                return resp
            except Exception as e:  # noqa: BLE001
                _warn(f"{label} failed: {e}")
                errors.append(f"{label}: {str(e)[:150]}")
        raise RuntimeError("All models failed. " + " | ".join(errors))


def build_llm(tools) -> ResilientLLM:
    chain = []
    if LLM_PROVIDER == "gemini":
        entry = _gemini_entry(tools)
        chain.append(entry or _ollama_entry(tools, OLLAMA_MODEL))
    else:
        chain.append(_ollama_entry(tools, OLLAMA_MODEL))
    prompted = PromptedToolLLM(_make_ollama(FALLBACK_MODEL), tools)

    async def fallback(msgs):
        return await prompted.ainvoke(_sanitize(msgs))
    chain.append((f"ollama:{FALLBACK_MODEL} (fallback)", fallback))
    return ResilientLLM(chain)


class SalesAgent:
    def __init__(self):
        self.graph = None
        self.tools_by_name: dict = {}
        self.llm = None
        self.thread_id = str(uuid.uuid4())

    # ----- setup -----
    async def start(self):
        client = MultiServerMCPClient(_mcp_config())
        tools = await client.get_tools()
        self.tools_by_name = {t.name: t for t in tools}
        self.llm = build_llm(tools)

        try:
            import hubspot_client as hs
            stages = ", ".join(s["label"] for s in hs.get_deal_stages())
        except Exception:  # noqa: BLE001
            stages = "Appointment Scheduled, Qualified To Buy, Presentation Scheduled, Decision Maker Bought-In, Contract Sent, Closed Won, Closed Lost"

        async def call_model(state: MessagesState):
            prompt = SYSTEM_PROMPT.format(today=date.today().strftime("%A, %B %d, %Y"), stages=stages)
            resp = await self.llm.ainvoke([SystemMessage(content=prompt)] + _window(state["messages"]))
            return {"messages": [resp]}

        async def run_tools(state: MessagesState):
            calls = state["messages"][-1].tool_calls
            approvals = {}
            # Ask for every confirmation BEFORE running anything, so a resume never repeats a write.
            for call in calls:
                if call["name"] in WRITE_TOOLS:
                    question = await self._describe(call)
                    answer = interrupt({"action": call["name"], "args": call["args"], "question": question})
                    approvals[call["id"]] = bool(answer)
            out = []
            for call in calls:
                if call["name"] in WRITE_TOOLS and not approvals.get(call["id"]):
                    content = "The user declined. Nothing was changed."
                else:
                    content = await self._invoke(call)
                out.append(ToolMessage(content=content, tool_call_id=call["id"], name=call["name"]))
            return {"messages": out}

        def route(state: MessagesState):
            return "tools" if getattr(state["messages"][-1], "tool_calls", None) else END

        g = StateGraph(MessagesState)
        g.add_node("agent", call_model)
        g.add_node("tools", run_tools)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", route, {"tools": "tools", END: END})
        g.add_edge("tools", "agent")
        self.graph = g.compile(checkpointer=MemorySaver())

    # ----- tool helpers -----
    async def _invoke(self, call: dict) -> str:
        tool = self.tools_by_name.get(call["name"])
        if tool is None:
            return f"Unknown tool {call['name']}"
        try:
            return _text(await tool.ainvoke(call["args"]))[:3500]
        except Exception as e:  # noqa: BLE001
            return f"Tool error: {e}"

    async def _describe(self, call: dict) -> str:
        a = call["args"]
        if call["name"] == "update_deal_stage":
            try:
                info = _obj(await self.tools_by_name["get_deal_details"].ainvoke({"deal_id": a.get("deal_id")}))
                if isinstance(info, dict):
                    return (f"I will move {info.get('name')} from {info.get('stage')} to "
                            f"{a.get('new_stage')}. Should I go ahead? Say yes or no.")
            except Exception:  # noqa: BLE001
                pass
            return f"I will move deal {a.get('deal_id')} to {a.get('new_stage')}. Should I go ahead? Say yes or no."
        if call["name"] == "create_lead":
            who = " ".join(x for x in [a.get("first_name"), a.get("last_name")] if x)
            extra = f" with contact {who}" if who else ""
            extra += f" ({a['job_title']})" if a.get("job_title") else ""
            extra += f", email {a['email']}" if a.get("email") else ""
            extra += f", phone {a['phone']}" if a.get("phone") else ""
            return (f"I will create a new lead for {a.get('company_name')}{extra}. If the company already exists in "
                    "HubSpot I will reuse it instead of creating a duplicate. Should I go ahead? Say yes or no.")
        if call["name"] == "update_contact":
            who = a.get("contact_id")
            try:
                import hubspot_client as hs
                r = await asyncio.to_thread(hs.get_object, "contacts", str(a.get("contact_id")), ["firstname", "lastname"])
                who = " ".join(x for x in [r["properties"].get("firstname"), r["properties"].get("lastname")] if x) or who
            except Exception:  # noqa: BLE001
                pass
            changes = ", ".join(f"{k.replace('_', ' ')} to {v}" for k, v in a.items() if k != "contact_id" and v)
            return f"I will update {who}: set {changes}. Should I go ahead? Say yes or no."
        if call["name"] == "send_email":
            try:
                import email_store
                d = email_store.get_draft(str(a.get("draft_id")))
            except Exception:  # noqa: BLE001
                d = None
            if d:
                return (f"I will send the email to {d['to_name']} ({d['to_email']}) with the subject "
                        f"\"{d['subject']}\". No mail server is connected, so this is a simulated send saved to the outbox. "
                        "Should I go ahead? Say yes or no.")
            return f"I will send draft {a.get('draft_id')}. Should I go ahead? Say yes or no."
        return f"I will run {call['name']}. Should I go ahead? Say yes or no."

    # ----- public API -----
    async def reset(self, thread_id: str | None = None) -> str:
        """Start a fresh conversation. Returns the new thread id."""
        new_id = str(uuid.uuid4())
        if thread_id is None:
            self.thread_id = new_id
        return new_id

    async def chat(self, text: str, thread_id: str | None = None) -> dict:
        """Returns {'reply', 'pending', 'pending_action', 'tool_log', 'model', 'suggestions'}.
        Pass a different thread_id per browser session so visitors never share a conversation."""
        cfg = {"configurable": {"thread_id": thread_id or self.thread_id}, "recursion_limit": 14}
        snap = await self.graph.aget_state(cfg)
        pending = any(t.interrupts for t in snap.tasks)
        try:
            if pending:
                answer = parse_yes_no(text)
                if answer is None:
                    return {"reply": "Please say yes to confirm or no to cancel.", "pending": True,
                            "pending_action": [i.value for t in snap.tasks for i in t.interrupts][0],
                            "tool_log": "", "model": getattr(self.llm, "last_model", ""), "suggestions": []}
                await self.graph.ainvoke(Command(resume=answer), cfg)
            else:
                await self.graph.ainvoke({"messages": [HumanMessage(content=_with_hints(text))]}, cfg)
        except Exception as e:  # noqa: BLE001
            return {"reply": f"Sorry, something went wrong: {e}", "pending": False, "pending_action": None,
                    "tool_log": "", "model": getattr(self.llm, "last_model", ""), "suggestions": DEFAULT_SUGGESTIONS}

        snap = await self.graph.aget_state(cfg)
        messages = snap.values.get("messages", [])
        interrupts = [i for t in snap.tasks for i in t.interrupts]
        if interrupts:
            return {"reply": interrupts[0].value["question"], "pending": True,
                    "pending_action": interrupts[0].value,
                    "tool_log": self._model_line() + self._tool_log(messages),
                    "model": getattr(self.llm, "last_model", ""), "suggestions": []}
        reply = ""
        for m in reversed(messages):
            if isinstance(m, AIMessage) and not m.tool_calls and _text(m.content).strip():
                reply = _text(m.content).strip()
                break
        reply = _tidy_reply(reply)
        return {"reply": reply or "Sorry, I could not complete that.", "pending": False,
                "pending_action": None,
                "tool_log": self._model_line() + self._tool_log(messages),
                "model": getattr(self.llm, "last_model", ""),
                "suggestions": _suggestions(messages)}

    def _model_line(self) -> str:
        name = getattr(self.llm, "last_model", "")
        return f"MODEL  {name}\n" if name else ""

    @staticmethod
    def _tool_log(messages: list) -> str:
        humans = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
        start = humans[-1] + 1 if humans else 0
        lines = []
        for m in messages[start:]:
            if isinstance(m, AIMessage) and m.tool_calls:
                lines += [f"CALL   {c['name']} {json.dumps(c['args'])}" for c in m.tool_calls]
            elif isinstance(m, ToolMessage):
                lines.append(f"RESULT {str(m.content)[:300]}")
        return "\n".join(lines)
