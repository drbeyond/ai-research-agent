import os
import queue
import re
import smtplib
import threading
from email.message import EmailMessage

import streamlit as st
from crewai import Agent, Crew, LLM, Task
from crewai.tools import tool
from fpdf import FPDF
from fpdf.errors import FPDFException

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

# ------------------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM CSS
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Helium Research Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #818CF8, #C084FC);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #94A3B8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    .report-card {
        background-color: #1E293B;
        padding: 2rem;
        border-radius: 12px;
        border: 1px solid #334155;
        line-height: 1.7;
    }
    .stButton>button {
        border-radius: 8px;
        font-weight: 600;
        height: 3rem;
        transition: all 0.2s ease;
    }
    </style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# 2. CREWAI RUNNER WITH LIVE PROGRESS QUEUE & GEMINI FALLBACK
# ------------------------------------------------------------------
PRIMARY_MODEL = "gemini/gemini-helium"
FALLBACK_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.8-flash",
]

URL_PATTERN = re.compile(r"https?://[^\s\)\]>]+")


def build_search_tool(event_queue: queue.Queue):
    """Creates a DuckDuckGo tool that pushes live search events to the UI queue."""

    @tool("DuckDuckGo Search")
    def duckduckgo_search(query: str) -> str:
        """Searches the web using DuckDuckGo and returns relevant titles, URLs, and snippets."""
        event_queue.put({"type": "search_start", "query": query})
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=6))
            if not results:
                event_queue.put({"type": "search_done", "query": query, "count": 0})
                return "No relevant search results found."

            event_queue.put({"type": "search_done", "query": query, "count": len(results)})
            formatted = []
            for r in results:
                formatted.append(
                    f"Title: {r.get('title')}\n"
                    f"URL: {r.get('href')}\n"
                    f"Summary: {r.get('body')}\n"
                )
            return "\n---\n".join(formatted)
        except Exception as e:
            event_queue.put({"type": "search_error", "query": query, "error": str(e)})
            return f"Search encountered an error: {str(e)}"

    return duckduckgo_search


def run_research_crew(
    topic: str,
    tone: str,
    api_key: str,
    model_name: str,
    event_queue: queue.Queue,
):
    """Initializes and runs the single-agent CrewAI researcher."""
    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GOOGLE_API_KEY"] = api_key

    search_tool = build_search_tool(event_queue)
    llm = LLM(model=model_name, api_key=api_key, temperature=0.7)

    researcher = Agent(
        role="Senior Investigative Journalist & Researcher",
        goal=f"Thoroughly research '{topic}' using web search and write a compelling, natural human-sounding report.",
        backstory=(
            "You are a seasoned writer and researcher known for turning complex topics into clear, "
            "engaging articles. You despise generic AI buzzwords. You never use words like 'delve', "
            "'tapestry', 'testament', 'landscape', 'crucial', 'in conclusion', or 'ever-evolving'. "
            "You write with varied sentence lengths, concrete facts, natural transitions, and a clear point of view."
        ),
        tools=[search_tool],
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=5,
    )

    research_task = Task(
        description=(
            f"1. Search DuckDuckGo for the latest facts, stats, and perspectives on: '{topic}'.\n"
            f"2. Cross-check details from at least 3-4 sources.\n"
            f"3. Write a well-structured report in a '{tone}' style.\n"
            f"4. Strict writing rules:\n"
            f"   - Write like a real human journalist—direct, vivid, and grounded.\n"
            f"   - NO AI clichés ('In today's fast-paced world', 'delve into', 'game-changer', 'it is important to note').\n"
            f"   - Avoid robotic bullet-point spam; use flowing paragraphs with clear subheadings.\n"
            f"   - Include a brief 'Sources Referenced' section at the bottom with actual URLs from your search."
        ),
        expected_output="A clean, well-formatted Markdown report ready for publication, with natural human prose and source links.",
        agent=researcher,
    )

    crew = Crew(agents=[researcher], tasks=[research_task], verbose=False)
    return crew.kickoff()


# ------------------------------------------------------------------
# 3. PDF GENERATOR & EMAIL HELPER
# ------------------------------------------------------------------
def _pdf_safe_text(text: str) -> str:
    replacements = {
        "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2026": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _break_long_tokens(text: str, max_token_len: int = 60) -> str:
    """Inserts soft breaks inside overly long unbroken strings (e.g., URLs) for fpdf2."""
    parts = []
    for token in text.split(" "):
        if len(token) > max_token_len:
            chunks = [token[i : i + max_token_len] for i in range(0, len(token), max_token_len)]
            parts.append(" ".join(chunks))
        else:
            parts.append(token)
    return " ".join(parts)


def _safe_multi_cell(pdf: FPDF, h: float, text: str) -> None:
    """Writes a multi_cell safely from the left margin with an FPDFException fallback."""
    pdf.set_x(pdf.l_margin)
    prepared = _break_long_tokens(_pdf_safe_text(text))
    if not prepared.strip():
        return
    try:
        pdf.multi_cell(0, h, prepared)
    except FPDFException:
        pdf.set_x(pdf.l_margin)
        pdf.write(h, prepared.replace("\n", " "))
        pdf.ln(h)


def _extract_urls(text: str) -> list[str]:
    return [u.rstrip(".,;:") for u in URL_PATTERN.findall(text)]


def _render_source_line(pdf: FPDF, line: str, h: float = 6) -> None:
    """Renders a line in the Sources section with clickable http/https links."""
    pdf.set_x(pdf.l_margin)

    normalized = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r"\1 - \2", line)
    normalized = normalized.replace("`", "")
    urls = _extract_urls(normalized)

    if not urls:
        _safe_multi_cell(pdf, h, normalized)
        return

    first_url = urls[0]
    idx = normalized.find(first_url)
    prefix = _pdf_safe_text(normalized[:idx])
    if prefix:
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(30, 41, 59)
        try:
            pdf.write(h, _break_long_tokens(prefix, max_token_len=60))
        except FPDFException:
            pdf.set_x(pdf.l_margin)
            pdf.write(h, prefix.replace("\n", " "))

    for u_idx, raw_url in enumerate(urls):
        safe_url = _pdf_safe_text(raw_url)
        display_url = _break_long_tokens(safe_url, max_token_len=65)
        pdf.set_font("Helvetica", "U", 10.5)
        pdf.set_text_color(37, 99, 235)
        try:
            pdf.write(h, display_url, link=raw_url)
        except FPDFException:
            pdf.set_x(pdf.l_margin)
            pdf.write(h, safe_url[:65], link=raw_url)
        if u_idx < len(urls) - 1:
            pdf.set_text_color(30, 41, 59)
            pdf.write(h, "  ")

    pdf.set_text_color(0, 0, 0)
    pdf.set_font("Helvetica", "", 11)
    pdf.ln(h + 1)


def build_report_pdf(topic: str, model_used: str, report_text: str) -> bytes:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 16)
    _safe_multi_cell(pdf, 9, f"Research Report: {topic}")
    pdf.ln(2)

    pdf.set_font("Helvetica", "I", 10)
    pdf.set_text_color(100, 116, 139)
    _safe_multi_cell(pdf, 6, f"Generated via: {model_used}")
    pdf.set_text_color(0, 0, 0)
    pdf.ln(4)

    in_sources_section = False
    pdf.set_font("Helvetica", "", 11)

    for raw_line in report_text.splitlines():
        line = raw_line.strip()
        if not line:
            pdf.ln(3)
            continue

        if set(line) <= set("-_*="):
            pdf.ln(2)
            continue

        heading_match = re.match(r"^(#{1,4})\s+(.+)$", line)
        if heading_match:
            hashes, heading_text = heading_match.groups()
            clean_heading = re.sub(r"\*\*(.*?)\*\*", r"\1", heading_text).replace("`", "")
            in_sources_section = bool(re.search(r"\b(sources?|references?)\b", clean_heading, re.I))

            size_map = {1: (15, 9), 2: (13, 8), 3: (12, 7), 4: (11, 7)}
            font_size, cell_h = size_map.get(len(hashes), (11, 7))
            pdf.set_font("Helvetica", "B", font_size)
            _safe_multi_cell(pdf, cell_h, clean_heading)
            pdf.set_font("Helvetica", "", 11)
            continue

        if in_sources_section or _extract_urls(line):
            _render_source_line(pdf, line, h=6)
        else:
            line = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", line)
            line = line.replace("`", "")
            clean_line = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            clean_line = re.sub(r"\*(.*?)\*", r"\1", clean_line)
            _safe_multi_cell(pdf, 6, clean_line)

    output = pdf.output()
    return bytes(output) if isinstance(output, (bytearray, bytes)) else output.encode("latin-1")


def send_report_email(
    recipient_email: str,
    topic: str,
    model_used: str,
    report_md: str,
    pdf_bytes: bytes,
    slug: str,
) -> tuple[bool, str]:
    smtp_host = st.secrets.get("SMTP_HOST", "smtp.gmail.com")
    smtp_port = int(st.secrets.get("SMTP_PORT", 587))
    smtp_user = st.secrets.get("SMTP_USER", "")
    smtp_pass = st.secrets.get("SMTP_APP_PASSWORD", "")

    if not (smtp_user and smtp_pass):
        return False, "Missing SMTP_USER or SMTP_APP_PASSWORD in Streamlit Secrets."

    msg = EmailMessage()
    msg["Subject"] = f"Research Report: {topic}"
    msg["From"] = smtp_user
    msg["To"] = recipient_email
    msg.set_content(
        f"Your research report on '{topic}' is ready.\n\n"
        f"Model used: {model_used}\n"
        f"Markdown and PDF versions are attached."
    )
    msg.add_attachment(pdf_bytes, maintype="application", subtype="pdf", filename=f"{slug}_report.pdf")
    msg.add_attachment(report_md.encode("utf-8"), maintype="text", subtype="markdown", filename=f"{slug}_report.md")

    try:
        with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as server:
            server.starttls()
            server.login(smtp_user, smtp_pass)
            server.send_message(msg)
        return True, f"Sent report to {recipient_email}."
    except Exception as exc:
        return False, f"Email failed: {exc}"


# ------------------------------------------------------------------
# 4. SIDEBAR & SESSION STATE
# ------------------------------------------------------------------
st.session_state.setdefault("report_data", None)

with st.sidebar:
    st.header("⚙️ Settings")

    secret_key = ""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret_key = ""

    api_key = st.text_input(
        "Gemini API Key",
        value=secret_key,
        type="password",
        help="Get a key from Google AI Studio (aistudio.google.com).",
    )

    writing_tone = st.selectbox(
        "Report Tone",
        [
            "Conversational & Insightful (Blog/Feature)",
            "Sharp & Analytical (Journalistic/Editorial)",
            "Clear & Approachable (Beginner's Guide)",
            "Executive Brief (Direct & Concise)",
        ],
    )

    send_email_toggle = st.checkbox("Email PDF + Markdown on completion")
    recipient_email = st.text_input(
        "Recipient Email",
        placeholder="name@example.com",
        disabled=not send_email_toggle,
    )

    st.divider()
    st.markdown("**Model Routing**")
    st.caption(f"🟢 Primary: `{PRIMARY_MODEL}`")
    st.caption(f"🟡 Fallbacks: `{' -> '.join(FALLBACK_MODELS)}`")
    st.caption("🌐 Search: DuckDuckGo (Free, no key needed)")
    st.caption("⏱️ Background: GitHub Actions workflow included")

# ------------------------------------------------------------------
# 5. MAIN UI
# ------------------------------------------------------------------
st.markdown('<div class="main-title">Helium Research Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Drop a topic below. Your CrewAI agent searches the live web and writes a crisp, human-style report.</div>',
    unsafe_allow_html=True,
)

col1, col2 = st.columns([4, 1], vertical_alignment="bottom")
with col1:
    topic = st.text_input(
        "What do you want to research?",
        placeholder="e.g., How solid-state batteries are changing electric vehicles in 2026",
    )
with col2:
    start_btn = st.button("🚀 Generate Report", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# 6. EXECUTION WITH LIVE PROGRESS BAR & FALLBACK
# ------------------------------------------------------------------
if start_btn:
    if not api_key:
        st.error("Please enter your **Gemini API Key** in the sidebar (or configure it in Streamlit Cloud Secrets).")
        st.stop()
    if not topic.strip():
        st.warning("Please enter a research topic first.")
        st.stop()
    if send_email_toggle and not recipient_email.strip():
        st.warning("Enter a recipient email address or uncheck email delivery.")
        st.stop()

    model_chain = [PRIMARY_MODEL, *FALLBACK_MODELS]
    fallback_triggers = [
        "429", "quota", "rate", "limit", "resource_exhausted",
        "unavailable", "not found", "not_found", "404", "unsupported", "invalid argument",
    ]

    progress_bar = st.progress(5, text="Preparing research agent...")
    live_feed = st.empty()
    logs = []
    search_count = 0

    def render_logs():
        if logs:
            live_feed.info("\n\n".join(logs[-6:]))

    used_model = None
    result = None

    for idx, candidate_model in enumerate(model_chain):
        event_queue = queue.Queue()
        worker_state = {"done": False, "result": None, "error": None}

        def worker(m=candidate_model, q=event_queue, state=worker_state):
            try:
                state["result"] = run_research_crew(topic, writing_tone, api_key, m, q)
            except Exception as exc:
                state["error"] = exc
            finally:
                state["done"] = True

        base_progress = 15 + idx * 10
        logs.append(f"🤖 Trying **{candidate_model}**...")
        progress_bar.progress(min(base_progress, 40), text=f"Starting with {candidate_model}...")
        render_logs()

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()

        while not worker_state["done"] or not event_queue.empty():
            try:
                event = event_queue.get(timeout=0.25)
                etype = event.get("type")
                if etype == "search_start":
                    search_count += 1
                    q_text = event.get("query", "")
                    pct = min(20 + search_count * 12, 78)
                    logs.append(f"🔎 Search #{search_count}: *{q_text}*")
                    progress_bar.progress(pct, text=f"Searching DuckDuckGo ({search_count})...")
                    render_logs()
                elif etype == "search_done":
                    cnt = event.get("count", 0)
                    logs.append(f"✅ Found {cnt} sources for *{event.get('query', '')}*")
                    render_logs()
                elif etype == "search_error":
                    logs.append(f"⚠️ Search issue: {event.get('error', '')}")
                    render_logs()
            except queue.Empty:
                if thread.is_alive():
                    current_pct = min(78, max(base_progress, 25 + search_count * 10))
                    progress_bar.progress(current_pct, text=f"Researching & drafting with {candidate_model}...")

        thread.join()

        if worker_state["error"] is None:
            result = worker_state["result"]
            used_model = candidate_model
            progress_bar.progress(90, text="Formatting report and building PDF...")
            break

        err = worker_state["error"]
        error_text = str(err).lower()
        is_last = idx == len(model_chain) - 1
        if any(k in error_text for k in fallback_triggers) and not is_last:
            next_model = model_chain[idx + 1]
            logs.append(f"↪️ Switching from **{candidate_model}** to **{next_model}** (limit/availability).")
            progress_bar.progress(min(base_progress + 10, 45), text=f"Fallback to {next_model}...")
            render_logs()
            continue

        progress_bar.progress(100, text="Research failed")
        st.error(f"Error on `{candidate_model}`: {err}")
        st.stop()

    if result:
        report_text = str(result)
        slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")[:35] or "research"
        pdf_bytes = build_report_pdf(topic, used_model, report_text)
        progress_bar.progress(100, text="Complete!")

        email_status = None
        if send_email_toggle:
            ok, msg = send_report_email(recipient_email.strip(), topic, used_model, report_text, pdf_bytes, slug)
            email_status = (ok, msg)

        st.session_state["report_data"] = {
            "topic": topic,
            "model": used_model,
            "search_count": search_count,
            "report_text": report_text,
            "pdf_bytes": pdf_bytes,
            "slug": slug,
            "email_status": email_status,
        }

# ------------------------------------------------------------------
# 7. RENDER PERSISTED REPORT & DOWNLOADS
# ------------------------------------------------------------------
data = st.session_state.get("report_data")
if data:
    st.success(f"Generated using `{data['model']}` ({data['search_count']} DuckDuckGo searches)")
    if data.get("email_status"):
        ok, msg = data["email_status"]
        (st.info if ok else st.warning)(msg)

    st.markdown('<div class="report-card">', unsafe_allow_html=True)
    st.markdown(data["report_text"])
    st.markdown('</div>', unsafe_allow_html=True)

    dl_col1, dl_col2 = st.columns(2)
    with dl_col1:
        st.download_button(
            label="📄 Download Report (.pdf)",
            data=data["pdf_bytes"],
            file_name=f"{data['slug']}_report.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="📥 Download Report (.md)",
            data=data["report_text"],
            file_name=f"{data['slug']}_report.md",
            mime="text/markdown",
            use_container_width=True,
        )
