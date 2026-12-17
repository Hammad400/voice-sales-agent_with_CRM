"""Sales Copilot: Gradio interface for the HubSpot sales agent with personalised email drafts.

Run:  python app.py   then open http://127.0.0.1:7860
Every browser session gets its own conversation. Emails are drafts; sending is simulated.

What is new in this version
  * Each email draft shows the CRM facts it was personalised with.
  * Suggested next-step buttons under the chat (they change with every answer).
  * A Contacts card next to the pipeline numbers.
"""
import asyncio
import html
import inspect
import os
import uuid
from datetime import datetime

import gradio as gr

import crm_tools
import email_store as store
from agent import DEFAULT_SUGGESTIONS, SalesAgent

agent = SalesAgent()
_start_lock = asyncio.Lock()
GR_MAJOR = int(gr.__version__.split(".")[0])
PROVIDER_HINT = os.getenv("LLM_PROVIDER", "ollama").lower()
N_SUGGEST = 3

# =====================================================================
# Look and feel
# =====================================================================
THEME = gr.themes.Soft(
    primary_hue="indigo", secondary_hue="violet", neutral_hue="slate",
    font=["Inter", "Segoe UI", "ui-sans-serif", "system-ui", "sans-serif"],   # system fonts only: no Google Fonts request
)

CSS = """
.gradio-container {max-width: 1320px !important; margin: 0 auto !important;}
footer {display: none !important;}
:root {--ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --card:#ffffff; --soft:#f8fafc;
       --brand:#4f46e5; --brand2:#7c3aed; --ok:#16a34a; --warn:#d97706;}
.dark {--ink:#e5e7eb; --muted:#94a3b8; --line:#334155; --card:#111827; --soft:#0b1220;}

/* hero */
.hero {display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap;
       padding:20px 24px; border-radius:18px; color:#fff;
       background:linear-gradient(120deg,#4338ca 0%,#7c3aed 55%,#db2777 120%);
       box-shadow:0 10px 30px rgba(79,70,229,.25);}
.hero-left {display:flex; align-items:center; gap:14px;}
.logo {width:46px; height:46px; border-radius:14px; background:rgba(255,255,255,.18);
       display:flex; align-items:center; justify-content:center; font-size:24px;}
.hero h1 {margin:0; font-size:24px; font-weight:750; letter-spacing:-.3px; color:#fff;}
.hero p {margin:2px 0 0; font-size:13px; opacity:.85; color:#fff;}
.chips {display:flex; gap:8px; flex-wrap:wrap;}
.hchip {background:rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.28); color:#fff;
        padding:5px 12px; border-radius:999px; font-size:12px; font-weight:600; backdrop-filter:blur(4px);}

/* KPI cards */
.kpis {display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin:14px 0 6px;}
.kpi {background:var(--card); border:1px solid var(--line); border-radius:14px; padding:14px 16px;
      box-shadow:0 1px 2px rgba(15,23,42,.04);}
.kpi .k-label {font-size:12px; color:var(--muted); font-weight:600; text-transform:uppercase; letter-spacing:.5px;}
.kpi .k-value {font-size:24px; font-weight:750; color:var(--ink); margin-top:4px;}
.kpi .k-sub {font-size:12px; color:var(--muted); margin-top:2px;}
@media (max-width:900px) {.kpis {grid-template-columns:repeat(2,1fr);}}

/* chat */
.chat-wrap {background:var(--soft); border:1px solid var(--line); border-radius:16px; padding:14px;
            height:470px; overflow-y:auto; display:flex; flex-direction:column-reverse; gap:12px;}
.chat-empty {height:470px; display:flex; flex-direction:column; justify-content:center; align-items:center;
             text-align:center; color:var(--muted); background:var(--soft); border:1px dashed var(--line);
             border-radius:16px; padding:24px;}
.chat-empty h3 {margin:6px 0; color:var(--ink); font-size:20px;}
.chat-empty ul {text-align:left; margin:10px 0 0; padding-left:18px; font-size:14px; line-height:1.8;}
.msg {display:flex; gap:10px; align-items:flex-start; max-width:100%;}
.msg.user {flex-direction:row-reverse;}
.avatar {flex:0 0 34px; height:34px; border-radius:50%; display:flex; align-items:center; justify-content:center;
         font-size:16px; background:linear-gradient(135deg,#4f46e5,#7c3aed); color:#fff;}
.msg.user .avatar {background:#e2e8f0; color:#334155;}
.col {display:flex; flex-direction:column; gap:8px; max-width:82%;}
.msg.user .col {align-items:flex-end;}
.bubble {padding:10px 14px; border-radius:16px; font-size:14.5px; line-height:1.55; white-space:pre-wrap;
         word-break:break-word; box-shadow:0 1px 2px rgba(15,23,42,.06);}
.msg.agent .bubble {background:var(--card); border:1px solid var(--line); color:var(--ink); border-top-left-radius:4px;}
.msg.user .bubble {background:linear-gradient(135deg,#4f46e5,#7c3aed); color:#fff; border-top-right-radius:4px;}

/* email cards */
.mail, .bubble, .kpi, .approve, .hero {box-sizing:border-box;} .col {min-width:0;}
.mail {background:var(--card); border:1px solid var(--line); border-left:4px solid var(--brand);
       border-radius:12px; padding:12px 14px; box-shadow:0 2px 8px rgba(15,23,42,.05); width:100%;}
.mail.sent {border-left-color:var(--ok);} .mail.discarded {border-left-color:#94a3b8; opacity:.75;}
.mail-top {display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:8px; flex-wrap:wrap;}
.pill {font-size:11px; font-weight:700; padding:3px 10px; border-radius:999px; letter-spacing:.3px;}
.pill.draft {background:#fef3c7; color:#92400e;} .pill.sent {background:#dcfce7; color:#166534;}
.pill.discarded {background:#e2e8f0; color:#475569;}
.mail-reason {font-size:12px; color:var(--muted);}
.mail-row {font-size:13px; color:var(--ink); margin:2px 0;} .mail-row b {color:var(--muted); display:inline-block; width:62px; font-weight:600;}
.mail-body {overflow-wrap:anywhere; margin-top:8px; padding-top:8px; border-top:1px dashed var(--line); font-size:13.5px; line-height:1.55;
            color:var(--ink); white-space:pre-wrap;}
.mail-facts {margin-top:10px; padding-top:8px; border-top:1px dashed var(--line); display:flex; flex-wrap:wrap; gap:6px; align-items:center;}
.mail-facts-t {font-size:11px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.4px; margin-right:2px;}
.fact {font-size:11.5px; background:var(--soft); border:1px solid var(--line); color:var(--ink); padding:2px 9px; border-radius:999px;}
.mail-id {font-size:11px; color:var(--muted); font-weight:600;}
.empty-note {color:var(--muted); font-size:13.5px; padding:18px; text-align:center; border:1px dashed var(--line); border-radius:12px;}
.panel-scroll {max-height:520px; overflow-y:auto; display:flex; flex-direction:column; gap:10px; padding:2px;}

/* approval banner */
.approve {background:linear-gradient(180deg,#fffbeb,#fef3c7); border:1px solid #fcd34d; border-radius:14px; padding:12px 14px;
          color:#78350f; margin-top:10px;}
.dark .approve {background:#2a2108; border-color:#92400e; color:#fde68a;}
.approve .a-title {font-weight:750; font-size:13px; text-transform:uppercase; letter-spacing:.5px; margin-bottom:4px;}
.approve .a-q {font-size:14.5px; line-height:1.5; margin-bottom:8px;}

/* buttons */
.qchip {border-radius:999px !important; font-size:12.5px !important; padding:4px 12px !important; min-width:0 !important;}
.schip {border-radius:999px !important; font-size:12.5px !important; padding:4px 12px !important; min-width:0 !important;
        border:1px solid var(--brand) !important; color:var(--brand) !important; background:transparent !important;}
.sec-title {font-size:12px; font-weight:700; color:var(--muted); text-transform:uppercase; letter-spacing:.6px; margin:10px 0 2px;}
.dark .pill.draft {background:#422006; color:#fde68a;} .dark .pill.sent {background:#052e16; color:#bbf7d0;}
"""


# =====================================================================
# HTML renderers (all text is escaped)
# =====================================================================
def esc(s) -> str:
    return html.escape(str(s or ""))


def money(v) -> str:
    try:
        return f"{float(v):,.0f}"
    except (TypeError, ValueError):
        return "-"


def render_header(model: str = "") -> str:
    model_txt = model or f"{'Gemini' if PROVIDER_HINT == 'gemini' else 'Ollama'} (starts on first message)"
    return f"""
    <div class="hero">
      <div class="hero-left"><div class="logo">&#10022;</div>
        <div><h1>Sales Copilot</h1><p>AI agent for your HubSpot CRM &middot; personalised follow-up emails &middot; confirmations before every change</p></div></div>
      <div class="chips"><span class="hchip">HubSpot CRM</span><span class="hchip">Model: {esc(model_txt)}</span>
        <span class="hchip">Email: simulated send</span></div>
    </div>"""


def render_kpis(summary: dict | None, stats: dict | None = None) -> str:
    pending = len(store.list_drafts("draft"))
    if summary:
        cards = [("Open pipeline", money(summary.get("open_pipeline_value")), f"{summary.get('open_deal_count', 0)} open deals"),
                 ("Open deals", str(summary.get("open_deal_count", 0)), "in your pipeline"),
                 ("Closed won", money(summary.get("closed_won_value")), f"{summary.get('closed_won_count', 0)} deals won")]
    else:
        cards = [("Open pipeline", "-", "click Refresh"), ("Open deals", "-", ""), ("Closed won", "-", "")]
    if stats:
        cards.append(("Contacts", str(stats.get("total_contacts", 0)), f"{stats.get('total_companies', 0)} companies"))
    else:
        cards.append(("Contacts", "-", ""))
    cards.append(("Drafts waiting", str(pending), "emails to review"))
    return '<div class="kpis">' + "".join(
        f'<div class="kpi"><div class="k-label">{esc(a)}</div><div class="k-value">{esc(b)}</div><div class="k-sub">{esc(c)}</div></div>'
        for a, b, c in cards) + "</div>"


def email_card(d: dict) -> str:
    status = d["status"]
    label = {"draft": f"Draft {d['id']}", "sent": f"Sent (simulated) {d['id']}", "discarded": f"Discarded {d['id']}"}[status]
    reason = f'<span class="mail-reason">{esc(d.get("reason"))}</span>' if d.get("reason") else ""
    facts = d.get("facts") or []
    method = {"ai": "AI-written from CRM context", "template": "Built from CRM facts", "edited": "Edited text"}.get(d.get("method"), "")
    facts_html = ""
    if facts:
        chips = "".join(f'<span class="fact">{esc(f)}</span>' for f in facts[:7])
        title = f"Personalised with" + (f" ({method})" if method else "")
        facts_html = f'<div class="mail-facts"><span class="mail-facts-t">{esc(title)}</span>{chips}</div>'
    return f"""
    <div class="mail {esc(status)}">
      <div class="mail-top"><span class="pill {esc(status)}">{esc(label)}</span>{reason}</div>
      <div class="mail-row"><b>To</b> {esc(d['to_name'])} &lt;{esc(d['to_email'])}&gt;</div>
      <div class="mail-row"><b>Subject</b> {esc(d['subject'])}</div>
      <div class="mail-body">{esc(d['body'])}</div>
      {facts_html}
    </div>"""


def render_chat(msgs: list[dict]) -> str:
    if not msgs:
        return """<div class="chat-empty"><div style="font-size:34px">&#10022;</div><h3>How can I help with your sales today?</h3>
          <div>Ask in plain English. I read live HubSpot data and always ask before changing anything.</div>
          <ul><li>&ldquo;How many contacts do I have?&rdquo;</li><li>&ldquo;Which contacts need a follow-up? Draft the emails.&rdquo;</li>
          <li>&ldquo;What is my total pipeline value?&rdquo;</li><li>&ldquo;Move the Lumen deal to contract sent&rdquo;</li></ul></div>"""
    items = []
    for m in msgs:
        cards = "".join(email_card(d) for d in (store.get_draft(i) for i in m.get("drafts", [])) if d)
        who = "user" if m["role"] == "user" else "agent"
        avatar = "&#128100;" if who == "user" else "&#10022;"
        items.append(f'<div class="msg {who}"><div class="avatar">{avatar}</div><div class="col">'
                     f'<div class="bubble">{esc(m["text"])}</div>{cards}</div></div>')
    return '<div class="chat-wrap">' + "".join(reversed(items)) + "</div>"   # column-reverse keeps newest in view


def render_confirm(pending: dict | None) -> str:
    if not pending:
        return ""
    preview = ""
    if pending.get("action") == "send_email":
        d = store.get_draft(str(pending.get("args", {}).get("draft_id")))
        if d:
            preview = email_card(d)
    return (f'<div class="approve"><div class="a-title">Waiting for your approval</div>'
            f'<div class="a-q">{esc(pending.get("question"))}</div>{preview}</div>')


def render_drafts(status: str) -> str:
    items = store.list_drafts(status)
    if not items:
        msg = ("No drafts yet. Try &ldquo;Which contacts need a follow-up? Draft the emails.&rdquo;" if status == "draft"
               else "Nothing sent yet. Approved emails appear here and are saved as .eml files in the outbox folder.")
        return f'<div class="empty-note">{msg}</div>'
    return '<div class="panel-scroll">' + "".join(email_card(d) for d in items) + "</div>"


# =====================================================================
# Session + agent plumbing
# =====================================================================
def new_session() -> dict:
    return {"thread": str(uuid.uuid4()), "msgs": [], "log": [], "pending": None, "model": "",
            "suggestions": list(DEFAULT_SUGGESTIONS)}


async def ensure_agent():
    async with _start_lock:
        if agent.graph is None:
            await agent.start()


def _suggestion_updates(state: dict) -> list:
    """Show up to N next-step buttons; hide them while an approval is pending."""
    items = [] if state.get("pending") else list(state.get("suggestions") or [])[:N_SUGGEST]
    return [gr.Button(value=items[i], visible=True) if i < len(items) else gr.Button(visible=False)
            for i in range(N_SUGGEST)]


def view(state: dict, audio=None):
    """Everything the screen shows, in the same order as OUT below."""
    pend = state["pending"]
    ids = [d["id"] for d in store.list_drafts("draft")]
    return (
        state,
        render_chat(state["msgs"]),
        render_confirm(pend),
        gr.Row(visible=bool(pend)),
        render_drafts("draft"),
        render_drafts("sent"),
        "\n".join(state["log"][-80:]),
        render_header(state["model"]),
        gr.Dropdown(choices=ids, value=ids[0] if ids else None),
        "",
        audio,
        *_suggestion_updates(state),
    )


async def turn(text: str, state: dict | None, speak_on: bool = False):
    state = state or new_session()
    text = (text or "").strip()
    if not text:
        return view(state)
    await ensure_agent()
    before = {d["id"]: d.get("rev", 1) for d in store.list_drafts()}
    state["msgs"].append({"role": "user", "text": text})
    out = await agent.chat(text, state["thread"])
    after = store.list_drafts()
    changed = [d["id"] for d in after if before.get(d["id"]) != d.get("rev", 1)]
    state["msgs"].append({"role": "agent", "text": out["reply"], "drafts": changed})
    state["pending"] = out["pending_action"] if out["pending"] else None
    state["model"] = out.get("model", "") or state["model"]
    if out.get("suggestions") is not None and not out["pending"]:
        state["suggestions"] = out["suggestions"] or list(DEFAULT_SUGGESTIONS)
    if out["tool_log"]:
        state["log"] += [f"--- {datetime.now().strftime('%H:%M:%S')} ---"] + out["tool_log"].splitlines()
    audio = None
    if speak_on:
        from voice import speak, spoken_part
        audio = await asyncio.to_thread(speak, spoken_part(out["reply"]))
    return view(state, audio)


async def kpi_html(state=None):
    try:
        summary = await asyncio.to_thread(crm_tools.get_pipeline_summary)
    except Exception:  # noqa: BLE001
        summary = None
    try:
        stats = await asyncio.to_thread(crm_tools.get_contact_stats)
    except Exception:  # noqa: BLE001
        stats = None
    return render_kpis(summary, stats)


# =====================================================================
# UI
# =====================================================================
blocks_kwargs = {"title": "Sales Copilot"}
launch_kwargs: dict = {}
(launch_kwargs if GR_MAJOR >= 6 else blocks_kwargs).update(theme=THEME, css=CSS)

QUICK = [
    ("New leads", "Show my new leads"),
    ("Follow-up emails", "Which contacts need a follow-up? Draft emails for the top 3."),
    ("Pipeline value", "What is my total pipeline value?"),
    ("High-value deals", "Show my high-value deals"),
    ("Contacts", "How many contacts do I have?"),
    ("Today's summary", "Give me today's sales summary"),
]

with gr.Blocks(**blocks_kwargs) as demo:
    state = gr.State(None)
    header = gr.HTML(render_header())
    kpis = gr.HTML(render_kpis(None))

    with gr.Row(equal_height=False):
        with gr.Column(scale=7):
            chat = gr.HTML(render_chat([]))
            confirm_html = gr.HTML("")
            with gr.Row(visible=False) as confirm_row:
                approve = gr.Button("Approve", variant="primary")
                reject = gr.Button("Reject", variant="secondary")
            with gr.Row():
                sugg_btns = [gr.Button(value="", visible=False, size="sm", elem_classes="schip") for _ in range(N_SUGGEST)]
            with gr.Row():
                msg = gr.Textbox(placeholder="Ask about leads, deals, contacts, or say: draft follow-up emails", show_label=False,
                                 container=False, scale=9, lines=1, max_lines=3)
                send = gr.Button("Send", variant="primary", scale=1, min_width=90)
            gr.HTML('<div class="sec-title">Quick actions</div>')
            with gr.Row():
                qbtns = [gr.Button(label, size="sm", elem_classes="qchip") for label, _ in QUICK]
            with gr.Accordion("Voice (optional)", open=False):
                audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Record or upload a voice note")
                speak_cb = gr.Checkbox(label="Speak the replies", value=False)
                audio_out = gr.Audio(label="Spoken reply", type="filepath", autoplay=True, interactive=False)

        with gr.Column(scale=4):
            with gr.Tabs():
                with gr.Tab("Email drafts"):
                    drafts_html = gr.HTML(render_drafts("draft"))
                    pick = gr.Dropdown(choices=[], label="Choose a draft", interactive=True)
                    with gr.Row():
                        send_btn = gr.Button("Send selected", variant="primary", size="sm")
                        discard_btn = gr.Button("Discard", size="sm")
                with gr.Tab("Sent (simulated)"):
                    sent_html = gr.HTML(render_drafts("sent"))
                with gr.Tab("Agent activity"):
                    activity = gr.Textbox(label="Tool calls", lines=16, interactive=False)
            with gr.Row():
                refresh_btn = gr.Button("Refresh numbers", size="sm")
                reset_btn = gr.Button("New conversation", size="sm")

    OUT = [state, chat, confirm_html, confirm_row, drafts_html, sent_html, activity, header, pick, msg, audio_out,
           *sugg_btns]

    async def on_send(text, st, speak_on):
        return await turn(text, st, speak_on)

    send.click(on_send, [msg, state, speak_cb], OUT)
    msg.submit(on_send, [msg, state, speak_cb], OUT)

    def make_quick(prompt):
        async def handler(st, speak_on):
            return await turn(prompt, st, speak_on)
        return handler
    for btn, (_, prompt) in zip(qbtns, QUICK):
        btn.click(make_quick(prompt), [state, speak_cb], OUT)

    async def on_suggestion(text, st, speak_on):   # the button's own label is the prompt
        return await turn(text, st, speak_on)
    for sbtn in sugg_btns:
        sbtn.click(on_suggestion, [sbtn, state, speak_cb], OUT)

    async def on_approve(st, speak_on):
        return await turn("yes", st, speak_on)

    async def on_reject(st, speak_on):
        return await turn("no", st, speak_on)

    approve.click(on_approve, [state, speak_cb], OUT).then(kpi_html, [state], kpis)
    reject.click(on_reject, [state, speak_cb], OUT)

    async def on_send_selected(draft_id, st, speak_on):
        if not draft_id:
            st = st or new_session()
            return view(st)
        return await turn(f"Send draft {draft_id}", st, speak_on)
    send_btn.click(on_send_selected, [pick, state, speak_cb], OUT)

    async def on_discard(draft_id, st):
        st = st or new_session()
        if draft_id:
            try:
                store.discard_draft(draft_id)
                st["msgs"].append({"role": "agent", "text": f"Draft {draft_id} was discarded.", "drafts": [draft_id]})
            except ValueError as e:
                st["msgs"].append({"role": "agent", "text": str(e), "drafts": []})
        return view(st)
    discard_btn.click(on_discard, [pick, state], OUT)

    async def on_voice(path, st, speak_on):
        if not path:
            return view(st or new_session())
        st = st or new_session()
        try:
            from voice import transcribe
            heard = await asyncio.to_thread(transcribe, path)
        except Exception as e:  # noqa: BLE001
            st["msgs"].append({"role": "agent", "text": f"I could not transcribe that audio ({e}). You can type your request instead.", "drafts": []})
            return view(st)
        if not heard:
            st["msgs"].append({"role": "agent", "text": "I could not hear any speech in that audio.", "drafts": []})
            return view(st)
        return await turn(heard, st, speak_on)
    audio_in.stop_recording(on_voice, [audio_in, state, speak_cb], OUT)
    audio_in.upload(on_voice, [audio_in, state, speak_cb], OUT)

    async def on_reset(st):
        st = new_session()
        await ensure_agent()
        return view(st)
    reset_btn.click(on_reset, [state], OUT)
    refresh_btn.click(kpi_html, [state], kpis)

    def on_load():
        return view(new_session())
    demo.load(on_load, None, OUT).then(kpi_html, [state], kpis)

if __name__ == "__main__":
    user, pw = os.getenv("GRADIO_USER"), os.getenv("GRADIO_PASS")
    demo.launch(server_name=os.getenv("HOST", "127.0.0.1"), server_port=int(os.getenv("PORT", "7860")),
                auth=(user, pw) if user and pw else None, **launch_kwargs)
