import argparse
import os
import re
import smtplib
from email.message import EmailMessage
from pathlib import Path

from crewai import Agent, Crew, LLM, Task
from crewai.tools import tool
from fpdf import FPDF
from fpdf.errors import FPDFException

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS

PRIMARY_MODEL = "gemini/gemini-helium"
FALLBACK_MODELS = [
    "gemini/gemini-3.5-flash-lite",
    "gemini/gemini-3.8-flash",
]

URL_PATTERN = re.compile(r"https?://[^\s\)\]>]+")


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
    prepared = _break_long_tokens(_pdf_safe(text))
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
    prefix = _pdf_safe(normalized[:idx])
    if prefix:
        pdf.set_font("Helvetica", "", 11)
        pdf.set_text_color(30, 41, 59)
        try:
            pdf.write(h, _break_long_tokens(prefix, max_token_len=60))
        except FPDFException:
            pdf.set_x(pdf.l_margin)
            pdf.write(h, prefix.replace("\n", " "))

    for u_idx, raw_url in enumerate(urls):
        safe_url = _pdf_safe(raw_url)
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


def write_pdf(topic: str, model_used: str, markdown_text: str, out_path: Path) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    _safe_multi_cell(pdf, 9, f"Research Report: {topic}")
    pdf.set_font("Helvetica", "I", 10)
    _safe_multi_cell(pdf, 6, f"Generated via: {model_used}")
    pdf.ln(4)

    in_sources_section = False
    pdf.set_font("Helvetica", "", 11)

    for raw in markdown_text.splitlines():
        line = raw.strip()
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
            clean = re.sub(r"\*\*(.*?)\*\*", r"\1", line)
            clean = re.sub(r"\*(.*?)\*", r"\1", clean)
            _safe_multi_cell(pdf, 6, clean)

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


def load_topics(topics_file: Path) -> list[str]:
    if not topics_file.exists():
        raise FileNotFoundError(f"Topics file not found: {topics_file}")
    topics: list[str] = []
    for raw_line in topics_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        topics.append(line)
    if not topics:
        raise ValueError(f"No topics found in {topics_file}")
    return topics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--topic", default="")
    parser.add_argument("--topics-file", default="")
    parser.add_argument("--tone", default="Sharp & Analytical (Journalistic/Editorial)")
    parser.add_argument("--recipient", required=True)
    args = parser.parse_args()

    if args.topics_file:
        topics = load_topics(Path(args.topics_file))
    elif args.topic.strip():
        topics = [args.topic.strip()]
    else:
        raise ValueError("Provide either --topic or --topics-file.")

    api_key = os.environ["GEMINI_API_KEY"]
    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)

    failures: list[tuple[str, Exception]] = []

    for idx, topic in enumerate(topics, start=1):
        try:
            report_md, used_model = run_with_fallback(topic, args.tone, api_key)
            slug = re.sub(r"[^a-z0-9]+", "_", topic.lower()).strip("_")[:30] or "research"
            prefix = f"{idx:02d}_{slug}"
            md_path = out_dir / f"{prefix}_report.md"
            pdf_path = out_dir / f"{prefix}_report.pdf"

            md_path.write_text(report_md, encoding="utf-8")
            write_pdf(topic, used_model, report_md, pdf_path)
            send_email(args.recipient, topic, used_model, pdf_path, md_path)
            print(f"[{idx}/{len(topics)}] Sent {pdf_path} to {args.recipient} using {used_model}")
        except Exception as exc:
            failures.append((topic, exc))
            print(f"[{idx}/{len(topics)}] Failed for '{topic}': {exc}")

    if failures:
        summary = "; ".join(f"{t}: {err}" for t, err in failures)
        raise RuntimeError(f"{len(failures)}/{len(topics)} topic(s) failed -> {summary}")


if __name__ == "__main__":
    main()
