import argparse
import os
import re
import smtplib
from email.message import EmailMessage
from pathlib import Path

from crewai import Agent, Crew, LLM, Task
from crewai.tools import tool
from fpdf import FPDF

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

PRIMARY_MODEL = "gemini/gemini-helium"
FALLBACK_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.8-flash",
]


@tool("DuckDuckGo Search")
def duckduckgo_search(query: str) -> str:
    """Searches the web using DuckDuckGo and returns titles, URLs, and snippets."""
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=6))
        if not results:
            return "No relevant search results found."
        return "\n---\n".join(
            f"Title: {r.get('title')}\nURL: {r.get('href')}\nSummary: {r.get('body')}"
            for r in results
        )
    except Exception as exc:
        return f"Search error: {exc}"


def run_with_fallback(topic: str, tone: str, api_key: str) -> tuple[str, str]:
    os.environ["GEMINI_API_KEY"] = api_key
    os.environ["GOOGLE_API_KEY"] = api_key

    triggers = (
        "429", "quota", "rate", "limit", "resource_exhausted",
        "unavailable", "not found", "not_found", "404", "unsupported", "invalid argument",
    )
    chain = [PRIMARY_MODEL, *FALLBACK_MODELS]
    last_err = None

    for idx, model_name in enumerate(chain):
        try:
            llm = LLM(model=model_name, api_key=api_key, temperature=0.7)
            researcher = Agent(
                role="Senior Investigative Journalist & Researcher",
                goal=f"Research '{topic}' via web search and write a natural, human-style report.",
                backstory=(
                    "Sharp human journalist. Never use 'delve', 'tapestry', 'testament', "
                    "'landscape', 'crucial', 'in conclusion', or 'ever-evolving'."
                ),
                tools=[duckduckgo_search],
                llm=llm,
                verbose=False,
                allow_delegation=False,
                max_iter=5,
            )
            task = Task(
                description=(
                    f"Search DuckDuckGo for recent facts on '{topic}', cross-check 3-4 sources, "
                    f"write in a '{tone}' tone using flowing paragraphs, and include 'Sources Referenced' with URLs."
                ),
                expected_output="Markdown report with natural prose and source URLs.",
                agent=researcher,
            )
            result = Crew(agents=[researcher], tasks=[task], verbose=False).kickoff()
            return str(result), model_name
        except Exception as exc:
            last_err = exc
            msg = str(exc).lower()
            if idx < len(chain) - 1 and any(t in msg for t in triggers):
                continue
            raise

    raise RuntimeError(f"All models failed: {last_err}")


def _pdf_safe(text: str) -> str:
    replacements = {
        "\u2014": "-", "\u2013": "-", "\u2018": "'", "\u2019": "'",
        "\u201c": '"', "\u201d": '"', "\u2022": "-", "\u2026": "...",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text.encode("latin-1", errors="replace").decode("latin-1")


def write_pdf(topic: str, model_used: str, markdown_text: str, out_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 9, _pdf_safe(f"Research Report: {topic}"))
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(0, 6, _pdf_safe(f"Generated via: {model_used}"))
    pdf.ln(4)
    pdf.set_font("Helvetica", "", 11)

    for raw in markdown_text.splitlines():
        line = raw.strip()
        if not line:
            pdf.ln(3)
            continue
        if line.startswith("### "):
            pdf.set_font("Helvetica", "B", 12)
            pdf.multi_cell(0, 7, _pdf_safe(line[4:]))
            pdf.set_font("Helvetica", "", 11)
        elif line.startswith("## "):
            pdf.set_font("Helvetica", "B", 13)
            pdf.multi_cell(0, 8, _pdf_safe(line[3:]))
            pdf.set_font("Helvetica", "", 11)
        elif line.startswith("# "):
            pdf.set_font("Helvetica", "B", 15)
            pdf.multi_cell(0, 9, _pdf_safe(line[2:]))
            pdf.set_font("Helvetica", "", 11)
        else:
            clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            clean = re.sub(r"\*(.*?)\*", r"\1", clean)
            pdf.multi_cell(0, 6, _pdf_safe(clean))

    pdf.output(str(out_path))


def send_email(recipient: str, topic: str, model_used: str, pdf_path: Path, md_path: Path) -> None:
    host = os.environ["SMTP_HOST"]
    port = int(os.environ.get("SMTP_PORT", "587"))
    user = os.environ["SMTP_USER"]
    password = os.environ["SMTP_APP_PASSWORD"]

    msg = EmailMessage()
    msg["Subject"] = f"Research Report: {topic}"
    msg["From"] = user
    msg["To"] = recipient
    msg.set_content(f"Report for '{topic}' is attached (model: {model_used}).")
    msg.add_attachment(pdf_path.read_bytes(), maintype="application", subtype="pdf", filename=pdf_path.name)
    msg.add_attachment(md_path.read_bytes(), maintype="text", subtype="markdown", filename=md_path.name)

    with smtplib.SMTP(host, port, timeout=30) as server:
        server.starttls()
        server.login(user, password)
        server.send_message(msg)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", required=True)
    parser.add_argument("--tone", default="Sharp & Analytical (Journalistic/Editorial)")
    parser.add_argument("--recipient", required=True)
    args = parser.parse_args()

    api_key = os.environ["GEMINI_API_KEY"]
    report_md, used_model = run_with_fallback(args.topic, args.tone, api_key)

    slug = re.sub(r"[^a-z0-9]+", "_", args.topic.lower()).strip("_")[:35] or "research"
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    md_path = out_dir / f"{slug}_report.md"
    pdf_path = out_dir / f"{slug}_report.pdf"

    md_path.write_text(report_md, encoding="utf-8")
    write_pdf(args.topic, used_model, report_md, pdf_path)
    send_email(args.recipient, args.topic, used_model, pdf_path, md_path)
    print(f"Sent {pdf_path} to {args.recipient} using {used_model}")


if __name__ == "__main__":
    main()
