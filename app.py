import os
import streamlit as st
from duckduckgo_search import DDGS
from crewai import Agent, Task, Crew, LLM
from crewai.tools import tool

# ------------------------------------------------------------------
# 1. PAGE CONFIG & CUSTOM CSS (Beautiful UI)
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
# 2. CUSTOM FREE SEARCH TOOL (DuckDuckGo)
# ------------------------------------------------------------------
@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Searches the web using DuckDuckGo and returns relevant titles, snippets, and URLs."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=6))
        if not results:
            return "No relevant search results found."

        formatted = []
        for r in results:
            formatted.append(
                f"Title: {r.get('title')}\n"
                f"URL: {r.get('href')}\n"
                f"Summary: {r.get('body')}\n"
            )
        return "\n---\n".join(formatted)
    except Exception as e:
        return f"Search encountered an error: {str(e)}"

# ------------------------------------------------------------------
# 3. CREWAI RUNNER WITH AUTOMATIC GEMINI FALLBACK
# ------------------------------------------------------------------
# ------------------------------------------------------------------
# 3. CREWAI RUNNER WITH MULTI-MODEL GEMINI FALLBACK
# ------------------------------------------------------------------
PRIMARY_MODEL = "gemini/gemini-helium"
FALLBACK_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.8-flash",
]

def run_research_crew(topic: str, tone: str, api_key: str, model_name: str):
    """Initializes and runs the single-agent CrewAI researcher."""
    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GOOGLE_API_KEY"] = api_key

    llm = LLM(
        model=model_name,
        api_key=api_key,
        temperature=0.7,
    )
    # ... rest of Agent, Task, Crew unchanged ...

    researcher = Agent(
        role="Senior Investigative Journalist & Researcher",
        goal=f"Thoroughly research '{topic}' using web search and write a compelling, natural human-sounding report.",
        backstory=(
            "You are a seasoned writer and researcher known for turning complex topics into clear, "
            "engaging articles. You despise generic AI buzzwords. You never use words like 'delve', "
            "'tapestry', 'testament', 'landscape', 'crucial', 'in conclusion', or 'ever-evolving'. "
            "You write with varied sentence lengths, concrete facts, natural transitions, and a clear point of view."
        ),
        tools=[duckduckgo_search],
        llm=llm,
        verbose=False,
        allow_delegation=False,
        max_iter=5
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
        agent=researcher
    )

    crew = Crew(
        agents=[researcher],
        tasks=[research_task],
        verbose=False
    )

    return crew.kickoff()

# ------------------------------------------------------------------
# 4. SIDEBAR (API Key & Settings)
# ------------------------------------------------------------------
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
        help="Get a free key from Google AI Studio (aistudio.google.com)."
    )

    writing_tone = st.selectbox(
        "Report Tone",
        [
            "Conversational & Insightful (Blog/Feature)",
            "Sharp & Analytical (Journalistic/Editorial)",
            "Clear & Approachable (Beginner's Guide)",
            "Executive Brief (Direct & Concise)"
        ]
    )

    st.divider()
    st.markdown("**Model Routing**")
    st.caption(f"🟢 Primary: `{PRIMARY_MODEL}`")
    st.caption(f"🟡 Fallback: `{FALLBACK_MODEL}` (auto-switches on limit/errors)")
    st.caption("🌐 Search: DuckDuckGo (Free, no key needed)")

# ------------------------------------------------------------------
# 5. MAIN UI
# ------------------------------------------------------------------
st.markdown('<div class="main-title">Helium Research Agent</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">Drop a topic below. Your CrewAI agent searches the live web and writes a crisp, human-style report.</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns([4, 1], vertical_alignment="bottom")
with col1:
    topic = st.text_input(
        "What do you want to research?",
        placeholder="e.g., How solid-state batteries are changing electric vehicles in 2026"
    )
with col2:
    start_btn = st.button("🚀 Generate Report", type="primary", use_container_width=True)

# ------------------------------------------------------------------
# 6. EXECUTION & FALLBACK LOGIC
# ------------------------------------------------------------------
if start_btn:
    if not api_key:
        st.error("Please enter your **Gemini API Key** in the sidebar (or configure it in Streamlit Cloud Secrets).")
        st.stop()
    if not topic.strip():
        st.warning("Please enter a research topic first.")
        st.stop()

    used_model = PRIMARY_MODEL
    result = None

    with st.status("Working on your report...", expanded=True) as status:
        st.write(f"Searching DuckDuckGo and drafting with **{PRIMARY_MODEL}**...")
        try:
            result = run_research_crew(topic, writing_tone, api_key, PRIMARY_MODEL)
            status.update(label="Report complete!", state="complete", expanded=False)

        except Exception as e:
            error_text = str(e).lower()
            fallback_triggers = [
                "429", "quota", "rate", "limit", "resource_exhausted",
                "unavailable", "not found", "not_found", "unsupported", "invalid argument"
            ]
            if any(k in error_text for k in fallback_triggers):
                st.warning(
                    f"Hit a limit or availability issue on **{PRIMARY_MODEL}**. "
                    f"Automatically switching to **{FALLBACK_MODEL}**..."
                )
                used_model = FALLBACK_MODEL
                try:
                    result = run_research_crew(topic, writing_tone, api_key, FALLBACK_MODEL)
                    status.update(label=f"Report complete (via {FALLBACK_MODEL})!", state="complete", expanded=False)
                except Exception as fallback_err:
                    status.update(label="Failed on both models", state="error")
                    st.error(f"Fallback model also failed: {fallback_err}")
                    st.stop()
            else:
                status.update(label="Something went wrong", state="error")
                st.error(f"Error: {e}")
                st.stop()

    if result:
        report_text = str(result)
        st.success(f"Generated using `{used_model}`")

        st.markdown('<div class="report-card">', unsafe_allow_html=True)
        st.markdown(report_text)
        st.markdown('</div>', unsafe_allow_html=True)

        st.download_button(
            label="📥 Download Report (.md)",
            data=report_text,
            file_name=f"{topic.lower().replace(' ', '_')[:35]}_report.md",
            mime="text/markdown",
            use_container_width=False
        )
