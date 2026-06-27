import os
import io
import json
import re
from typing import Literal, Dict, Any, List

import streamlit as st
import pandas as pd
import pypdf
import docx
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from tavily import TavilyClient
from deepagents import create_deep_agent
from dotenv import load_dotenv

load_dotenv()

TAVILY_KEY = os.environ.get("TAVILY_API_KEY", "")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
for key in ["jobs_df", "cover_doc", "cover_md_text", "last_error", "raw_final", "phase"]:
    if key not in st.session_state:
        if key == "phase":
            st.session_state[key] = "idle"
        elif key in ("cover_doc",):
            st.session_state[key] = None
        elif key in ("cover_md_text", "last_error", "raw_final"):
            st.session_state[key] = ""
        else:
            st.session_state[key] = None

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Job Application Assistant", page_icon="", layout="wide")

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .stAppHeader { display: none; }
    .phase-active { color: #1976D2; font-weight: 600; }
    .phase-done { color: #2E7D32; }
    .phase-pending { color: #9E9E9E; }
    .cover-card {
        background: #f8f9fa;
        border-radius: 8px;
        padding: 1.2rem;
        margin: 0.5rem 0;
        border-left: 4px solid #1976D2;
    }
    .cover-card h4 { margin: 0 0 0.3rem 0; }
    .cover-card small { color: #666; }
    .job-row { padding: 0.5rem 0; }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("<h1 style='margin-bottom:0.25rem'>Job Application Assistant</h1>", unsafe_allow_html=True)
st.markdown("<p style='color:#666; margin-top:0'>Upload your resume and let AI find matching jobs + write cover letters</p>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Input area
# ---------------------------------------------------------------------------
c0, c1, c2 = st.columns([2, 1, 1])
with c0:
    uploaded = st.file_uploader("Resume (PDF/DOCX/TXT)", type=["pdf", "docx", "txt"],
                                help="Upload your resume to extract skills and experience")
with c1:
    target_title = st.text_input("Target title", "Senior Machine Learning Engineer")
with c2:
    target_location = st.text_input("Location(s)", "Bangalore OR Remote")

skills_hint = st.text_area(
    "Key skills to highlight (optional)",
    "",
    placeholder="Python, PyTorch, LLMs, RAG, Azure, vLLM, FastAPI",
    height=68,
)

# ---------------------------------------------------------------------------
# Phase indicators
# ---------------------------------------------------------------------------
PHASES = [
    ("search", "Searching for jobs"),
    ("cover", "Writing cover letters"),
    ("done", "Complete"),
]

phase_cols = st.columns([1, 1, 1])
for i, (key, label) in enumerate(PHASES):
    with phase_cols[i]:
        if st.session_state.phase == key:
            st.markdown(f"<div class='phase-active'>\u23f3 {label}</div>", unsafe_allow_html=True)
        elif key == "done" and st.session_state.phase == "done":
            st.markdown(f"<div class='phase-done'>\u2705 {label}</div>", unsafe_allow_html=True)
        else:
            status = "\u2705" if (key == "search" and st.session_state.jobs_df is not None) else "\u23fa"
            cls = "phase-done" if status == "\u2705" else "phase-pending"
            st.markdown(f"<div class='{cls}'>{status} {label}</div>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# File helpers
# ---------------------------------------------------------------------------
def extract_text(file) -> str:
    if not file:
        return ""
    name = file.name.lower()
    if name.endswith(".txt"):
        return file.read().decode("utf-8", errors="ignore")
    if name.endswith(".pdf"):
        pdf = pypdf.PdfReader(io.BytesIO(file.read()))
        return "\n".join((p.extract_text() or "") for p in pdf.pages)
    if name.endswith(".docx"):
        d = docx.Document(io.BytesIO(file.read()))
        return "\n".join(p.text for p in d.paragraphs)
    return ""

def md_to_docx(md_text: str) -> bytes:
    doc = docx.Document()
    for raw in md_text.splitlines():
        line = raw.rstrip()
        if not line:
            doc.add_paragraph("")
            continue
        if line.startswith("#"):
            level = min(len(line) - len(line.lstrip("#")), 3)
            doc.add_heading(line.lstrip("#").strip(), level=level)
        elif line.startswith(("- ", "* ")):
            doc.add_paragraph(line[2:].strip(), style="List Bullet")
        else:
            doc.add_paragraph(line)
    bio = io.BytesIO()
    doc.save(bio)
    bio.seek(0)
    return bio.read()

# ---------------------------------------------------------------------------
# Data processing
# ---------------------------------------------------------------------------
def normalize_jobs(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    normed = []
    for it in items:
        if not isinstance(it, dict):
            continue
        lower_map = {str(k).strip().lower(): it[k] for k in it}
        company = str(lower_map.get("company", "") or "").strip()
        title = str(lower_map.get("title", "") or "").strip()
        location = str(lower_map.get("location", "") or "").strip()
        link = str(lower_map.get("link", "") or "").strip()
        why_fit = str(lower_map.get("why_fit", lower_map.get("good match", "")) or "").strip()
        if not link:
            continue
        normed.append({
            "company": company or "\u2014",
            "title": title or "\u2014",
            "location": location or "\u2014",
            "link": link,
            "match": why_fit if why_fit else "\u2014",
        })
    return normed[:5]

def extract_jobs_from_text(text: str) -> List[Dict[str, Any]]:
    if not text:
        return []
    pattern = r"<JOBS>\s*(?:```[\w-]*\s*)?(\[.*?\])\s*(?:```)?\s*</JOBS>"
    m = re.search(pattern, text, flags=re.S | re.I)
    if not m:
        return []
    raw = m.group(1).strip().strip("`").strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, list) else []
    except Exception:
        try:
            salvaged = re.sub(r"(?<!\\)'", '"', raw)
            obj = json.loads(salvaged)
            return obj if isinstance(obj, list) else []
        except Exception:
            st.session_state.last_error = f"JSON parse failed: {raw[:1200]}"
            return []

def extract_cover_from_message(text: str) -> str:
    """Extract cover letter content from message text as fallback."""
    if not text:
        return ""
    lines = text.splitlines()
    cover_lines = []
    in_cover = False
    for line in lines:
        lower = line.lower()
        if any(word in lower for word in ("cover letter", "cover letter for", "subject:", "dear hiring")):
            in_cover = True
        if in_cover:
            if line.strip().startswith("<JOBS>") or line.strip().startswith("</JOBS>"):
                continue
            cover_lines.append(line)
    return "\n".join(cover_lines).strip()

# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------
@tool
def internet_search(
    query: str,
    max_results: int = 5,
    topic: Literal["general", "news", "finance"] = "general",
    include_raw_content: bool = False,
) -> List[Dict[str, Any]]:
    """Search the web using Tavily. Use this to find current job postings."""
    if not TAVILY_KEY:
        raise RuntimeError("TAVILY_API_KEY is not set in the environment.")
    client = TavilyClient(api_key=TAVILY_KEY)
    return client.search(
        query=query,
        max_results=max_results,
        include_raw_content=include_raw_content,
        topic=topic,
    )

# ---------------------------------------------------------------------------
# Agent config
# ---------------------------------------------------------------------------
AGENT_INSTRUCTIONS = (
    "You are a job application assistant. Follow this workflow:\n"
    "\n"
    "1. SEARCH: Use `internet_search` to find 5 current, real job postings matching the user's target title, location, and skills.\n"
    "   - Prefer company career pages, LinkedIn, Lever, Greenhouse.\n"
    "   - Do NOT invent jobs.\n"
    "\n"
    "2. OUTPUT JOBS: Return the jobs as JSON inside <JOBS>...</JOBS> tags:\n"
    "<JOBS>\n"
    '[{"company":"...","title":"...","location":"...","link":"https://...","Good Match":"why this fits"}, ...]\n'
    "</JOBS>\n"
    "The JSON must be valid. No extra text before/after the <JOBS> block.\n"
    "\n"
    "3. WRITE COVER LETTERS: Use the `task` tool to call the sub-agent named "
    "\"cover-letter-writer-agent\" with the job list and resume text, "
    "asking it to write cover letters.\n"
    "   - Append each cover letter to the file `cover_letters.md` using `write_file` or `edit_file`.\n"
    "   - Each entry should have: company name as heading, subject line, and a concise cover letter (<=150 words).\n"
    "   - Tailor each letter to the specific role using details from the user's resume.\n"
    "\n"
    "4. Always use real URLs from your search results."
)

JOB_SEARCH_PROMPT = (
    "Search and select 5 real job postings that match the user's target title, locations, and skills. "
    "Output ONLY this block format (no extra text before/after):\n"
    "<JOBS>\n"
    '[{"company":"...","title":"...","location":"...","link":"https://...","Good Match":"one sentence"},'
    ' {"company":"...","title":"...","location":"...","link":"https://...","Good Match":"one sentence"},'
    ' {"company":"...","title":"...","location":"...","link":"https://...","Good Match":"one sentence"},'
    ' {"company":"...","title":"...","location":"...","link":"https://...","Good Match":"one sentence"},'
    ' {"company":"...","title":"...","location":"...","link":"https://...","Good Match":"one sentence"}]'
    "\n</JOBS>"
)

COVER_LETTER_PROMPT = (
    "You are a professional cover letter writer. For each job provided:\n"
    "1. Write a subject line (e.g. 'Application for [Job Title] at [Company]')\n"
    "2. Write a concise cover letter (<=150 words) that ties the user's skills and experience to the role.\n"
    "3. Use the `write_file` tool to append to `cover_letters.md` with this format:\n"
    "   ## [Company Name]\n"
    "   **Subject:** ...\n"
    "   \n"
    "   [Cover letter body]\n"
    "   ---\n"
    "Keep each letter specific, professional, and tailored."
)

def build_agent():
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        st.error("OPENAI_API_KEY not set in .env file.")
        st.stop()
    llm = ChatOpenAI(model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"), temperature=0.2)
    tools = [internet_search]
    subagents = [
        {"name": "cover-letter-writer-agent", "description": "Writes tailored cover letters for each job",
         "system_prompt": COVER_LETTER_PROMPT},
    ]
    return create_deep_agent(
        model=llm,
        tools=tools,
        system_prompt=AGENT_INSTRUCTIONS,
        subagents=subagents,
    )

def make_task_prompt(resume_text: str, skills_hint: str, title: str, location: str) -> str:
    skills = skills_hint.strip()
    skill_line = f" Prioritize these skills: {skills}." if skills else ""
    return (
        f"Target title: {title}\n"
        f"Target location(s): {location}\n"
        f"{skill_line}\n\n"
        f"RESUME:\n{resume_text[:8000]}"
    )

# ---------------------------------------------------------------------------
# Run button & main logic
# ---------------------------------------------------------------------------
resume_text = extract_text(uploaded) if uploaded else ""
run_disabled = not uploaded or not os.environ.get("OPENAI_API_KEY") or not TAVILY_KEY

col_run, col_status = st.columns([1, 4])
with col_run:
    run_clicked = st.button("Run", type="primary", disabled=run_disabled, use_container_width=True)

with col_status:
    if not uploaded:
        st.caption("Upload a resume to start")
    elif not os.environ.get("OPENAI_API_KEY"):
        st.caption("OPENAI_API_KEY missing in .env")
    elif not TAVILY_KEY:
        st.caption("TAVILY_API_KEY missing in .env")
    else:
        st.caption("Ready")

if run_clicked:
    st.session_state.last_error = ""
    st.session_state.raw_final = ""
    st.session_state.phase = "search"
    st.rerun()

if st.session_state.phase == "search" and st.session_state.raw_final == "":
    with st.spinner("Searching for jobs..."):
        try:
            agent = build_agent()
            task = make_task_prompt(resume_text, skills_hint, target_title, target_location)
            state = {
                "messages": [{"role": "user", "content": task}],
                "files": {"cover_letters.md": ""},
            }
            result = agent.invoke(state)

            final_msgs = result.get("messages", [])
            final_text = (final_msgs[-1].content if final_msgs else "") or ""
            st.session_state.raw_final = final_text

            files = result.get("files", {}) or {}
            cover_md = (files.get("cover_letters.md") or "").strip()

            if not cover_md:
                cover_md = extract_cover_from_message(final_text)

            st.session_state.cover_md_text = cover_md
            st.session_state.cover_doc = md_to_docx(cover_md) if cover_md else None

            raw_jobs = extract_jobs_from_text(final_text)
            jobs_list = normalize_jobs(raw_jobs)
            st.session_state.jobs_df = pd.DataFrame(jobs_list) if jobs_list else None

            st.session_state.phase = "done"
            st.rerun()
        except Exception as e:
            st.session_state.last_error = str(e)
            st.session_state.phase = "idle"
            st.rerun()

# ---------------------------------------------------------------------------
# Results: Jobs
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Job Matches")

if st.session_state.jobs_df is None or st.session_state.jobs_df.empty:
    if st.session_state.last_error:
        st.error(f"Error: {st.session_state.last_error}")
    else:
        st.info("No jobs found yet. Upload a resume and click **Run**.")
else:
    df = st.session_state.jobs_df.copy()

    def make_apply_link(u: str) -> str:
        u = u if isinstance(u, str) else ""
        return f'<a href="{u}" target="_blank" style="text-decoration:none">Apply</a>' if u else "\u2014"

    if "link" in df.columns:
        df["link"] = df["link"].apply(make_apply_link)

    display_cols = ["company", "title", "location", "link", "match"]
    display_cols = [c for c in display_cols if c in df.columns]
    rename_map = {"company": "Company", "title": "Title", "location": "Location",
                  "link": "Apply", "match": "Why You Fit"}
    df_display = df[display_cols].rename(columns=rename_map)
    st.write(df_display.to_html(escape=False, index=False), unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Results: Cover letters
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("Cover Letters")

if st.session_state.cover_md_text:
    st.download_button(
        "Download cover_letters.docx",
        data=st.session_state.cover_doc,
        file_name="cover_letters.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        key="dl_cover",
    )

    sections = re.split(r"(?=^##\s+)", st.session_state.cover_md_text, flags=re.M)
    for section in sections:
        section = section.strip()
        if not section:
            continue
        lines = section.splitlines()
        heading = ""
        body_lines = []
        for line in lines:
            if line.startswith("## "):
                heading = line.lstrip("#").strip()
            else:
                body_lines.append(line)
        body = "\n".join(body_lines).strip()
        if heading or body:
            st.markdown(f'<div class="cover-card">', unsafe_allow_html=True)
            if heading:
                st.markdown(f"**{heading}**")
            st.markdown(body.replace("\n", "<br>"), unsafe_allow_html=True)
            st.markdown("</div>", unsafe_allow_html=True)
else:
    if st.session_state.phase == "done":
        st.info("Cover letters were not generated. The agent may not have produced them.")
    else:
        st.caption("Cover letters will appear here after running.")

# ---------------------------------------------------------------------------
# Debug: raw output
# ---------------------------------------------------------------------------
if st.session_state.raw_final:
    with st.expander("Raw agent output (debug)"):
        st.text(st.session_state.raw_final[:5000])
