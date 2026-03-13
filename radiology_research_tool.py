import streamlit as st
import requests
import xml.etree.ElementTree as ET
import json
import time
import re
from datetime import datetime
import anthropic
import fitz  # PyMuPDF
import base64
from io import BytesIO

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Radiology Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Global */
  [data-testid="stAppViewContainer"] { background: #0f1117; }
  [data-testid="stSidebar"] { background: #1a1d27; border-right: 1px solid #2e3149; }
  h1, h2, h3, h4 { color: #e8eaf6; }
  p, li, label { color: #b0b8d1; }

  /* Cards */
  .paper-card {
    background: #1e2130;
    border: 1px solid #2e3149;
    border-radius: 12px;
    padding: 18px 20px;
    margin-bottom: 14px;
    transition: border-color 0.2s;
  }
  .paper-card:hover { border-color: #5c6bc0; }
  .paper-title { color: #7986cb; font-size: 15px; font-weight: 600; margin-bottom: 6px; }
  .paper-meta { color: #6b7394; font-size: 12px; margin-bottom: 8px; }
  .paper-abstract { color: #9aa3bf; font-size: 13px; line-height: 1.6; }

  /* Badges */
  .badge {
    display: inline-block;
    padding: 2px 9px;
    border-radius: 20px;
    font-size: 11px;
    font-weight: 600;
    margin-right: 5px;
  }
  .badge-pubmed  { background: #1a3a5c; color: #64b5f6; }
  .badge-semantic{ background: #1a3a2a; color: #66bb6a; }
  .badge-oa      { background: #2a2a1a; color: #ffd54f; }

  /* Summary box */
  .summary-box {
    background: #181e35;
    border-left: 3px solid #5c6bc0;
    border-radius: 0 10px 10px 0;
    padding: 16px 20px;
    margin: 12px 0;
    color: #c5cae9;
    font-size: 14px;
    line-height: 1.7;
  }

  /* Buttons */
  .stButton > button {
    background: linear-gradient(135deg, #3949ab, #5c6bc0);
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    padding: 8px 20px;
  }
  .stButton > button:hover { background: linear-gradient(135deg, #5c6bc0, #7986cb); }

  /* Tabs */
  .stTabs [data-baseweb="tab"] { color: #7986cb; }
  .stTabs [aria-selected="true"] { color: #c5cae9 !important; border-bottom: 2px solid #5c6bc0; }

  /* Metrics */
  [data-testid="metric-container"] {
    background: #1e2130;
    border: 1px solid #2e3149;
    border-radius: 10px;
    padding: 12px;
  }
  [data-testid="metric-container"] label { color: #6b7394 !important; }
  [data-testid="metric-container"] [data-testid="metric-value"] { color: #7986cb !important; }

  /* Divider */
  hr { border-color: #2e3149; }

  /* Text inputs */
  .stTextInput > div > div > input,
  .stTextArea > div > div > textarea {
    background: #1e2130;
    border: 1px solid #2e3149;
    color: #e8eaf6;
    border-radius: 8px;
  }

  /* Selectbox */
  .stSelectbox > div > div {
    background: #1e2130;
    border: 1px solid #2e3149;
    color: #e8eaf6;
  }

  /* Number input */
  .stNumberInput > div > div > input {
    background: #1e2130;
    border: 1px solid #2e3149;
    color: #e8eaf6;
  }

  /* Expander */
  .streamlit-expanderHeader { color: #7986cb !important; }
  .streamlit-expanderContent { background: #181e35; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in {
    "search_results": [],
    "selected_papers": [],
    "summaries": {},
    "pdf_results": [],
    "pdf_analysis": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

# ── Anthropic client ──────────────────────────────────────────────────────────
# ── API key: works both locally (env var) and on Streamlit Cloud (secrets) ───
def get_api_key() -> str:
    # 1. Streamlit Cloud secrets (set in dashboard → Settings → Secrets)
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        pass
    # 2. Local environment variable (set ANTHROPIC_API_KEY in terminal)
    import os
    key = os.environ.get("ANTHROPIC_API_KEY", "")
    if key:
        return key
    # 3. Not found — show a friendly input box
    return None

@st.cache_resource
def get_anthropic_client(api_key: str):
    return anthropic.Anthropic(api_key=api_key)

api_key = get_api_key()
if not api_key:
    st.error("⚠️ No Anthropic API key found.")
    st.markdown("""
**To fix this, do one of the following:**

- **Streamlit Cloud:** Go to your app → Settings → Secrets, and add:
  ```
  ANTHROPIC_API_KEY = "sk-ant-yourkey"
  ```
- **Running locally:** In your terminal before launching, run:
  ```
  set ANTHROPIC_API_KEY=sk-ant-yourkey
  ```
""")
    st.stop()

client = get_anthropic_client(api_key)

# ── PubMed functions ──────────────────────────────────────────────────────────
def pubmed_search(query: str, max_results: int = 20, date_filter: str = None) -> list[dict]:
    base = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
    search_q = query
    if date_filter:
        search_q += f" AND {date_filter}[dp]"

    r = requests.get(f"{base}esearch.fcgi", params={
        "db": "pubmed", "term": search_q,
        "retmax": max_results, "retmode": "json", "sort": "relevance"
    }, timeout=15)
    r.raise_for_status()
    ids = r.json().get("esearchresult", {}).get("idlist", [])
    if not ids:
        return []

    r2 = requests.get(f"{base}efetch.fcgi", params={
        "db": "pubmed", "id": ",".join(ids),
        "retmode": "xml", "rettype": "abstract"
    }, timeout=20)
    r2.raise_for_status()

    papers = []
    root = ET.fromstring(r2.content)
    for article in root.findall(".//PubmedArticle"):
        try:
            pmid = article.findtext(".//PMID", "")
            title = article.findtext(".//ArticleTitle", "No title")
            abstract_parts = article.findall(".//AbstractText")
            abstract = " ".join(
                (f"**{p.get('Label', '')}:** " if p.get('Label') else "") + (p.text or "")
                for p in abstract_parts
            ).strip() or "No abstract available."

            authors = []
            for a in article.findall(".//Author")[:5]:
                ln = a.findtext("LastName", "")
                fn = a.findtext("ForeName", "")
                if ln:
                    authors.append(f"{ln} {fn}".strip())
            if len(article.findall(".//Author")) > 5:
                authors.append("et al.")

            journal = article.findtext(".//Journal/Title", "") or article.findtext(".//ISOAbbreviation", "")
            year    = article.findtext(".//PubDate/Year", "") or article.findtext(".//PubDate/MedlineDate", "")[:4]
            volume  = article.findtext(".//Volume", "")
            issue   = article.findtext(".//Issue", "")
            pages   = article.findtext(".//MedlinePgn", "")
            doi     = next((i.text for i in article.findall(".//ArticleId") if i.get("IdType") == "doi"), "")
            pmc     = next((i.text for i in article.findall(".//ArticleId") if i.get("IdType") == "pmc"), "")

            mesh = [d.findtext("DescriptorName", "") for d in article.findall(".//MeshHeading")][:8]

            papers.append({
                "source": "PubMed", "pmid": pmid, "title": title,
                "abstract": abstract, "authors": authors, "journal": journal,
                "year": year, "volume": volume, "issue": issue, "pages": pages,
                "doi": doi, "pmc": pmc, "mesh": mesh,
                "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            })
        except Exception:
            continue
    return papers

# ── Semantic Scholar functions ────────────────────────────────────────────────
def semantic_scholar_search(query: str, max_results: int = 20, year_filter: str = None) -> list[dict]:
    params = {
        "query": query,
        "limit": max_results,
        "fields": "title,abstract,authors,year,venue,externalIds,openAccessPdf,citationCount,tldr"
    }
    if year_filter:
        params["year"] = year_filter

    r = requests.get(
        "https://api.semanticscholar.org/graph/v1/paper/search",
        params=params, timeout=15,
        headers={"User-Agent": "ResearchTool/1.0"}
    )
    if r.status_code != 200:
        return []

    papers = []
    for p in r.json().get("data", []):
        authors = [a.get("name", "") for a in p.get("authors", [])[:5]]
        if len(p.get("authors", [])) > 5:
            authors.append("et al.")
        papers.append({
            "source": "Semantic Scholar",
            "pmid": p.get("externalIds", {}).get("PubMed", ""),
            "s2id": p.get("paperId", ""),
            "title": p.get("title", "No title"),
            "abstract": p.get("abstract") or "No abstract available.",
            "authors": authors,
            "journal": p.get("venue", ""),
            "year": str(p.get("year", "")),
            "doi": p.get("externalIds", {}).get("DOI", ""),
            "pmc": p.get("externalIds", {}).get("PubMedCentral", ""),
            "open_access": bool(p.get("openAccessPdf")),
            "pdf_url": (p.get("openAccessPdf") or {}).get("url", ""),
            "citations": p.get("citationCount", 0),
            "tldr": (p.get("tldr") or {}).get("text", ""),
            "mesh": [],
            "url": f"https://www.semanticscholar.org/paper/{p.get('paperId', '')}"
        })
    return papers

def semantic_scholar_related(title: str, abstract: str, max_results: int = 15) -> list[dict]:
    query = title[:120]
    return semantic_scholar_search(query, max_results)

# ── AI functions ──────────────────────────────────────────────────────────────
def ai_summarize_paper(paper: dict) -> str:
    prompt = f"""You are a radiology research assistant. Analyze this paper and provide a structured summary.

Title: {paper['title']}
Authors: {', '.join(paper.get('authors', []))}
Journal: {paper.get('journal', '')} ({paper.get('year', '')})
Abstract: {paper['abstract']}

Provide:
1. **Clinical Relevance** (1-2 sentences): Why this matters for radiology practice
2. **Key Findings**: Bullet points of the main results/outcomes with any stats mentioned
3. **Study Design**: Study type, population, sample size if mentioned
4. **Limitations**: Any noted or apparent limitations
5. **Bottom Line**: One sentence takeaway

Be concise and clinician-focused."""

    resp = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}]
    )
    return resp.content[0].text

def ai_analyze_pdf(pdf_text: str, images: list, filename: str) -> dict:
    content = [
        {"type": "text", "text": f"You are a radiology research assistant analyzing a paper: {filename}\n\nFull text (truncated):\n{pdf_text[:8000]}"},
    ]
    for img_b64 in images[:3]:
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": img_b64}
        })
    content.append({"type": "text", "text": """Analyze this radiology paper and return a JSON object with these fields:
{
  "title": "paper title",
  "authors": ["list of authors"],
  "journal": "journal name",
  "year": "publication year",
  "doi": "DOI if found",
  "study_design": "e.g. retrospective cohort, RCT, meta-analysis",
  "sample_size": "n=X or description",
  "primary_outcome": "main outcome measured",
  "key_stats": ["list of key statistical findings with values"],
  "figures_tables": ["brief description of each figure/table found"],
  "clinical_relevance": "1-2 sentence clinical takeaway",
  "limitations": ["key limitations"],
  "keywords": ["5-8 search keywords to find related papers"]
}
Return ONLY valid JSON, no markdown."""})

    resp = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[{"role": "user", "content": content}]
    )
    raw = resp.content[0].text.strip()
    raw = re.sub(r"^```json\s*|^```\s*|```$", "", raw, flags=re.MULTILINE).strip()
    return json.loads(raw)

def ai_batch_summarize(papers: list[dict]) -> str:
    abstracts = "\n\n".join(
        f"[{i+1}] {p['title']} ({p.get('year','')})\n{p['abstract'][:400]}"
        for i, p in enumerate(papers[:10])
    )
    resp = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=800,
        messages=[{"role": "user", "content": f"""You are a radiology research assistant.

Synthesize these {len(papers)} papers into a cohesive research landscape summary:

{abstracts}

Provide:
1. **Research Theme**: What is the dominant focus across these papers?
2. **State of Evidence**: What does the collective evidence show?
3. **Key Findings Across Papers**: Common findings and notable outliers
4. **Gaps & Opportunities**: What's missing or understudied?
5. **Recommended Deep Dives**: Which 2-3 papers (by number) look most impactful and why?

Keep it practical and clinician-researcher focused."""}]
    )
    return resp.content[0].text

# ── RIS export ────────────────────────────────────────────────────────────────
def papers_to_ris(papers: list[dict]) -> str:
    lines = []
    for p in papers:
        lines.append("TY  - JOUR")
        lines.append(f"TI  - {p.get('title', '')}")
        for a in p.get("authors", []):
            if a != "et al.":
                parts = a.rsplit(" ", 1)
                if len(parts) == 2:
                    lines.append(f"AU  - {parts[0]}, {parts[1]}")
                else:
                    lines.append(f"AU  - {a}")
        if p.get("journal"):   lines.append(f"JO  - {p['journal']}")
        if p.get("year"):      lines.append(f"PY  - {p['year']}")
        if p.get("volume"):    lines.append(f"VL  - {p['volume']}")
        if p.get("issue"):     lines.append(f"IS  - {p['issue']}")
        if p.get("pages"):     lines.append(f"SP  - {p['pages']}")
        if p.get("doi"):       lines.append(f"DO  - {p['doi']}")
        if p.get("pmid"):      lines.append(f"AN  - {p['pmid']}")
        if p.get("abstract"):  lines.append(f"AB  - {p['abstract'][:2000]}")
        if p.get("url"):       lines.append(f"UR  - {p['url']}")
        for kw in p.get("mesh", []):
            if kw: lines.append(f"KW  - {kw}")
        lines.append("ER  - ")
        lines.append("")
    return "\n".join(lines)

# ── PDF processing ────────────────────────────────────────────────────────────
def extract_pdf_content(uploaded_file) -> tuple[str, list[str]]:
    pdf_bytes = uploaded_file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    text = ""
    images_b64 = []

    for page_num, page in enumerate(doc):
        text += page.get_text()
        if page_num < 4:
            for img in page.get_images(full=True)[:2]:
                try:
                    xref = img[0]
                    base_img = doc.extract_image(xref)
                    img_bytes = base_img["image"]
                    pix = fitz.Pixmap(doc, xref)
                    if pix.n > 4:
                        pix = fitz.Pixmap(fitz.csRGB, pix)
                    png_bytes = pix.tobytes("png")
                    images_b64.append(base64.b64encode(png_bytes).decode())
                except Exception:
                    continue
    doc.close()
    return text, images_b64

# ── Deduplicate ───────────────────────────────────────────────────────────────
def deduplicate(papers: list[dict]) -> list[dict]:
    seen, out = set(), []
    for p in papers:
        key = p.get("doi") or p.get("pmid") or p.get("title", "").lower()[:60]
        if key and key not in seen:
            seen.add(key)
            out.append(p)
    return out

# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🔬 Research Assistant")
    st.markdown("---")

    st.markdown("**Selected Papers**")
    n_sel = len(st.session_state.selected_papers)
    st.metric("Ready to export", n_sel)

    if n_sel > 0:
        if st.button("📥 Export All to RIS"):
            ris = papers_to_ris(st.session_state.selected_papers)
            st.download_button(
                "⬇️ Download .ris",
                data=ris,
                file_name=f"radiology_refs_{datetime.now().strftime('%Y%m%d_%H%M')}.ris",
                mime="text/plain",
                key="sidebar_dl"
            )
        if st.button("🗑️ Clear Selection"):
            st.session_state.selected_papers = []
            st.rerun()

    st.markdown("---")
    st.markdown("**Search Settings**")
    max_per_source = st.slider("Results per source", 5, 30, 15)
    date_options = {
        "Any time": None,
        "Last year": "2024:2026",
        "Last 3 years": "2022:2026",
        "Last 5 years": "2020:2026",
    }
    date_label = st.selectbox("Date filter", list(date_options.keys()))
    date_filter = date_options[date_label]

    st.markdown("---")
    st.caption("PubMed · Semantic Scholar · Claude AI")

# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3 = st.tabs([
    "🔍  Keyword Search",
    "📄  Upload Paper",
    "📚  Review & Export",
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1: KEYWORD SEARCH
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown("### Keyword Search")
    st.markdown("Searches PubMed and Semantic Scholar simultaneously.")

    col1, col2 = st.columns([4, 1])
    with col1:
        query = st.text_input("Search query", placeholder='e.g. "AI perianal abscess detection MRI"')
    with col2:
        st.markdown("<br>", unsafe_allow_html=True)
        search_btn = st.button("Search", use_container_width=True)

    if search_btn and query:
        with st.spinner("Searching PubMed and Semantic Scholar..."):
            try:
                # year filter for S2
                s2_year = None
                if date_filter:
                    start, end = date_filter.split(":")
                    s2_year = f"{start}-{end}"

                pubmed_results   = pubmed_search(query, max_per_source, date_filter)
                time.sleep(0.5)
                semantic_results = semantic_scholar_search(query, max_per_source, s2_year)
                combined = deduplicate(pubmed_results + semantic_results)
                st.session_state.search_results = combined
            except Exception as e:
                st.error(f"Search error: {e}")

    results = st.session_state.search_results
    if results:
        # Stats row
        pm_n  = sum(1 for p in results if p["source"] == "PubMed")
        ss_n  = sum(1 for p in results if p["source"] == "Semantic Scholar")
        oa_n  = sum(1 for p in results if p.get("open_access"))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Results", len(results))
        c2.metric("PubMed", pm_n)
        c3.metric("Semantic Scholar", ss_n)
        c4.metric("Open Access", oa_n)

        # Batch AI summary
        with st.expander("🤖 AI Synthesis of All Results", expanded=False):
            if st.button("Generate Research Landscape Summary"):
                with st.spinner("Synthesizing..."):
                    summary = ai_batch_summarize(results)
                    st.markdown(f'<div class="summary-box">{summary}</div>', unsafe_allow_html=True)

        st.markdown("---")

        for i, paper in enumerate(results):
            source_badge = f'<span class="badge badge-{"pubmed" if paper["source"]=="PubMed" else "semantic"}">{paper["source"]}</span>'
            oa_badge     = '<span class="badge badge-oa">Open Access</span>' if paper.get("open_access") else ""
            citations    = f'<span class="badge" style="background:#2a1a3a;color:#ce93d8;">📖 {paper.get("citations","?")} citations</span>' if paper.get("citations") else ""
            authors_str  = ", ".join(paper.get("authors", []))

            st.markdown(f"""
<div class="paper-card">
  <div class="paper-title">{paper['title']}</div>
  <div class="paper-meta">{authors_str} · {paper.get('journal','')} {paper.get('year','')} {source_badge}{oa_badge}{citations}</div>
  <div class="paper-abstract">{paper['abstract'][:350]}{'...' if len(paper['abstract'])>350 else ''}</div>
</div>
""", unsafe_allow_html=True)

            col_a, col_b, col_c, col_d = st.columns([2, 2, 2, 2])
            with col_a:
                if st.button("➕ Select", key=f"sel_{i}"):
                    if paper not in st.session_state.selected_papers:
                        st.session_state.selected_papers.append(paper)
                        st.success("Added to selection!")
            with col_b:
                if st.button("🤖 AI Summary", key=f"sum_{i}"):
                    with st.spinner("Summarizing..."):
                        pid = paper.get("pmid") or paper.get("s2id") or str(i)
                        st.session_state.summaries[pid] = ai_summarize_paper(paper)
                pid = paper.get("pmid") or paper.get("s2id") or str(i)
                if pid in st.session_state.summaries:
                    st.markdown(f'<div class="summary-box">{st.session_state.summaries[pid]}</div>', unsafe_allow_html=True)
            with col_c:
                if paper.get("url"):
                    st.markdown(f"[🔗 View Paper]({paper['url']})")
            with col_d:
                if paper.get("pdf_url"):
                    st.markdown(f"[📑 PDF]({paper['pdf_url']})")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2: UPLOAD PAPER
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("### Upload a Paper")
    st.markdown("Upload a PDF to extract key data, figures, and find related literature.")

    uploaded = st.file_uploader("Upload PDF", type="pdf")

    if uploaded:
        if st.button("🔬 Analyze Paper + Find Related"):
            with st.spinner("Extracting PDF content..."):
                pdf_text, pdf_images = extract_pdf_content(uploaded)

            with st.spinner("AI analyzing paper (including figures)..."):
                try:
                    analysis = ai_analyze_pdf(pdf_text, pdf_images, uploaded.name)
                    st.session_state.pdf_analysis = analysis
                except Exception as e:
                    st.error(f"Analysis error: {e}")
                    st.session_state.pdf_analysis = None

            if st.session_state.pdf_analysis:
                analysis = st.session_state.pdf_analysis

                st.markdown("#### 📋 Extracted Paper Data")
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown(f"**Title:** {analysis.get('title','N/A')}")
                    st.markdown(f"**Authors:** {', '.join(analysis.get('authors',[]))}")
                    st.markdown(f"**Journal:** {analysis.get('journal','N/A')} ({analysis.get('year','N/A')})")
                    st.markdown(f"**DOI:** {analysis.get('doi','N/A')}")
                with col2:
                    st.markdown(f"**Study Design:** {analysis.get('study_design','N/A')}")
                    st.markdown(f"**Sample Size:** {analysis.get('sample_size','N/A')}")
                    st.markdown(f"**Primary Outcome:** {analysis.get('primary_outcome','N/A')}")

                st.markdown("**Key Statistical Findings:**")
                for stat in analysis.get("key_stats", []):
                    st.markdown(f"- {stat}")

                if analysis.get("figures_tables"):
                    st.markdown("**Figures & Tables Detected:**")
                    for fig in analysis.get("figures_tables", []):
                        st.markdown(f"- {fig}")

                st.markdown(f'<div class="summary-box"><strong>Clinical Takeaway:</strong> {analysis.get("clinical_relevance","")}</div>', unsafe_allow_html=True)

                if analysis.get("limitations"):
                    with st.expander("⚠️ Limitations"):
                        for lim in analysis["limitations"]:
                            st.markdown(f"- {lim}")

                # Add to selection
                paper_entry = {
                    "source": "Uploaded PDF",
                    "title": analysis.get("title", uploaded.name),
                    "authors": analysis.get("authors", []),
                    "journal": analysis.get("journal", ""),
                    "year": analysis.get("year", ""),
                    "doi": analysis.get("doi", ""),
                    "abstract": f"Study Design: {analysis.get('study_design','')}. Sample: {analysis.get('sample_size','')}. {analysis.get('clinical_relevance','')}",
                    "mesh": analysis.get("keywords", []),
                    "pmid": "", "url": ""
                }
                if st.button("➕ Add This Paper to Selection"):
                    if paper_entry not in st.session_state.selected_papers:
                        st.session_state.selected_papers.append(paper_entry)
                        st.success("Added!")

                # Related literature search
                st.markdown("---")
                st.markdown("#### 🔍 Related Literature")
                keywords = analysis.get("keywords", [])
                if keywords:
                    search_query = " ".join(keywords[:4])
                    st.info(f"Searching for: `{search_query}`")
                    with st.spinner("Finding related papers..."):
                        try:
                            related_pm = pubmed_search(search_query, 10)
                            time.sleep(0.3)
                            related_ss = semantic_scholar_related(
                                analysis.get("title",""), "", 10
                            )
                            related = deduplicate(related_pm + related_ss)
                            st.session_state.pdf_results = related
                        except Exception as e:
                            st.error(f"Related search error: {e}")

        # Show related results
        if st.session_state.pdf_results:
            st.markdown(f"**Found {len(st.session_state.pdf_results)} related papers:**")
            for i, paper in enumerate(st.session_state.pdf_results):
                source_badge = f'<span class="badge badge-{"pubmed" if paper["source"]=="PubMed" else "semantic"}">{paper["source"]}</span>'
                st.markdown(f"""
<div class="paper-card">
  <div class="paper-title">{paper['title']}</div>
  <div class="paper-meta">{', '.join(paper.get('authors',[])[:3])} · {paper.get('journal','')} {paper.get('year','')} {source_badge}</div>
  <div class="paper-abstract">{paper['abstract'][:300]}...</div>
</div>
""", unsafe_allow_html=True)
                col_a, col_b = st.columns([2, 6])
                with col_a:
                    if st.button("➕ Select", key=f"pdf_sel_{i}"):
                        if paper not in st.session_state.selected_papers:
                            st.session_state.selected_papers.append(paper)
                            st.success("Added!")

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3: REVIEW & EXPORT
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("### Review & Export")

    selected = st.session_state.selected_papers
    if not selected:
        st.info("No papers selected yet. Use the Search or Upload tabs to add papers.")
    else:
        st.metric("Papers Selected", len(selected))

        # Batch AI synthesis
        with st.expander("🤖 AI Synthesis of Selected Papers", expanded=True):
            if st.button("Generate Synthesis Summary"):
                with st.spinner("Synthesizing selected papers..."):
                    synth = ai_batch_summarize(selected)
                    st.markdown(f'<div class="summary-box">{synth}</div>', unsafe_allow_html=True)

        st.markdown("---")
        st.markdown("#### Selected Papers")

        for i, paper in enumerate(selected):
            col_info, col_remove = st.columns([8, 1])
            with col_info:
                source_badge = f'<span class="badge badge-{"pubmed" if paper["source"]=="PubMed" else "semantic"}">{paper["source"]}</span>'
                st.markdown(f"""
<div class="paper-card">
  <div class="paper-title">{paper['title']}</div>
  <div class="paper-meta">{', '.join(paper.get('authors',[])[:3])} · {paper.get('journal','')} {paper.get('year','')} {source_badge}</div>
</div>
""", unsafe_allow_html=True)
            with col_remove:
                st.markdown("<br><br>", unsafe_allow_html=True)
                if st.button("✕", key=f"rm_{i}"):
                    st.session_state.selected_papers.pop(i)
                    st.rerun()

        st.markdown("---")
        st.markdown("#### Export Options")

        col_e1, col_e2 = st.columns(2)
        with col_e1:
            ris_data = papers_to_ris(selected)
            st.download_button(
                "📥 Export to EndNote / Zotero (.ris)",
                data=ris_data,
                file_name=f"radiology_refs_{datetime.now().strftime('%Y%m%d_%H%M')}.ris",
                mime="text/plain",
                use_container_width=True
            )
        with col_e2:
            # JSON export
            json_data = json.dumps(selected, indent=2)
            st.download_button(
                "📊 Export Full Data (.json)",
                data=json_data,
                file_name=f"radiology_papers_{datetime.now().strftime('%Y%m%d_%H%M')}.json",
                mime="application/json",
                use_container_width=True
            )

        # Preview RIS
        with st.expander("Preview RIS Output"):
            st.code(ris_data[:2000] + ("..." if len(ris_data) > 2000 else ""), language="text")
