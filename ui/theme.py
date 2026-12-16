"""Look and feel: one stylesheet and a few small HTML builders.

Colour carries meaning only for the Tip Check rows:
  amber      = flagged ("check this")
  grey       = not flagged
  light grey = not checked
Nothing else is coloured green / red, and nothing says good / bad.
"""
import html

NAVY = "#0F172A"
ACCENT = "#1D4ED8"
MUTED = "#64748B"
BORDER = "#E2E8F0"
# Chart lines: the accent first, then calm neutrals (never green / red).
CHART_COLORS = ["#1D4ED8", "#64748B", "#0EA5E9", "#334155", "#93C5FD", "#94A3B8", "#1E3A8A", "#CBD5E1"]

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, .stApp, .stMarkdown, button, input, textarea, [data-testid="stWidgetLabel"] {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
}
.stApp { background: #FFFFFF; color: #0F172A; }
.stApp *:not([data-testid="stIconMaterial"]):not(.material-symbols-rounded):not(code):not(pre) {
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif !important;
}
/* example tips: a tight list of links */
[class*="st-key-ex_"] { margin-top: -0.85rem; }
[class*="st-key-ex_"] button { min-height: 0; padding: 0.15rem 0; }

/* Streamlit chrome: no header bar, menu, deploy button, footer or sidebar */
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"], .stDeployButton,
#MainMenu, footer, [data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"] { display: none !important; }

/* One centred column, ~900px */
[data-testid="stMainBlockContainer"], .block-container {
  max-width: 900px; padding: 2.5rem 1.25rem 3rem 1.25rem;
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"], .block-container { padding: 1.25rem 1rem 2rem 1rem; }
  .hero h1 { font-size: 1.75rem !important; }
}

/* Typography */
.stMarkdown p, .stMarkdown li { font-size: 0.97rem; line-height: 1.55; color: #0F172A; }
.stMarkdown a { color: #1D4ED8; text-decoration: none; }
.stMarkdown a:hover { text-decoration: underline; }
[data-testid="stCaptionContainer"], .stCaption { color: #64748B !important; font-size: 0.82rem !important; }
.stMarkdown ul { padding-left: 1.1rem; margin-bottom: 0; }
.stMarkdown li { margin-bottom: 0.25rem; }

/* Hero */
.hero { padding: 1.5rem 0 0.75rem 0; }
.hero h1 { font-size: 2.15rem; font-weight: 700; letter-spacing: -0.02em; color: #0F172A; margin: 0 0 0.4rem 0; padding: 0; }
.hero p { color: #475569; font-size: 1.02rem; margin: 0; }
.brand { font-size: 0.85rem; font-weight: 600; color: #1D4ED8; letter-spacing: 0.01em; margin-bottom: 1.25rem; }
.brand span { color: #64748B; font-weight: 400; }

/* Section headings */
.sec { font-size: 1.05rem; font-weight: 600; color: #0F172A; margin: 2rem 0 0.6rem 0;
       padding-bottom: 0.4rem; border-bottom: 1px solid #E2E8F0; }
.sub { font-size: 0.92rem; font-weight: 600; color: #0F172A; margin: 1.1rem 0 0.3rem 0; }

/* Result header */
.res-kicker { font-size: 0.8rem; font-weight: 600; color: #1D4ED8; text-transform: uppercase; letter-spacing: 0.06em; }
.res-title { font-size: 1.7rem; font-weight: 700; color: #0F172A; margin: 0.2rem 0 0.15rem 0; letter-spacing: -0.01em; }
.res-sub { color: #64748B; font-size: 0.92rem; }
.summary { font-size: 1rem; color: #0F172A; margin-top: 0.9rem; padding: 0.6rem 0.8rem;
           border: 1px solid #E2E8F0; border-radius: 6px; background: #F8FAFC; }
.summary b { font-weight: 600; }

/* Slim lines */
.slim { color: #64748B; font-size: 0.82rem; line-height: 1.5; margin: 0.5rem 0; }
.note { color: #334155; font-size: 0.88rem; border-left: 3px solid #CBD5E1; padding: 0.15rem 0 0.15rem 0.7rem; margin: 0.6rem 0; }
.notice { color: #0F172A; font-size: 0.92rem; border-left: 3px solid #1D4ED8; padding: 0.3rem 0 0.3rem 0.8rem; margin: 0.8rem 0 0.4rem 0; }

/* Rows (facts, checks) */
.row { padding: 0.7rem 0; border-bottom: 1px solid #F1F5F9; }
.row:last-child { border-bottom: none; }
.row-top { display: flex; justify-content: space-between; align-items: baseline; gap: 1rem; flex-wrap: wrap; }
.row-label { font-weight: 500; color: #0F172A; font-size: 0.95rem; }
.row-value { font-weight: 600; color: #0F172A; font-size: 0.95rem; text-align: right; }
.row-text { color: #0F172A; font-size: 0.93rem; margin-top: 0.2rem; }
.row-explain { color: #475569; font-size: 0.84rem; margin-top: 0.2rem; }
.row-meta { color: #94A3B8; font-size: 0.78rem; margin-top: 0.15rem; }
.sig-list { margin: 0.25rem 0 0 0; padding-left: 1.1rem; color: #0F172A; font-size: 0.93rem; }
.sig-list li { margin: 0.15rem 0; }

/* Check rows: colour = status only */
.chk { padding: 0.75rem 0.85rem; border: 1px solid #E2E8F0; border-radius: 6px; margin-bottom: 0.5rem; background: #FFFFFF; }
.chk.found { border-left: 3px solid #D97706; }
.chk.not_found { border-left: 3px solid #94A3B8; }
.chk.not_checked { border-left: 3px solid #E2E8F0; background: #FCFCFD; }
.chk.not_checked .row-label, .chk.not_checked .row-text { color: #64748B; }
.code { color: #94A3B8; font-weight: 500; margin-right: 0.35rem; }
.pill { font-size: 0.74rem; font-weight: 600; padding: 0.12rem 0.5rem; border-radius: 999px; white-space: nowrap; }
.pill.found { background: #FEF3C7; color: #92400E; }
.pill.not_found { background: #F1F5F9; color: #475569; }
.pill.not_checked { background: #F8FAFC; color: #94A3B8; border: 1px dashed #CBD5E1; }
.quote { display: inline-block; font-size: 0.84rem; color: #334155; background: #F8FAFC; border: 1px solid #E2E8F0;
         border-radius: 4px; padding: 0.05rem 0.4rem; margin: 0.3rem 0.3rem 0 0; }
.chk-note { color: #64748B; font-size: 0.8rem; margin-top: 0.35rem; }

/* Widgets */
.stTextArea textarea, .stTextInput input { border-radius: 6px !important; font-size: 0.97rem !important; }
.stButton > button { border-radius: 6px; font-weight: 500; }
.stButton > button[kind="primary"] { background: #1D4ED8; border-color: #1D4ED8; }
.stButton > button[kind="tertiary"] { color: #1D4ED8; padding: 0.1rem 0; text-align: left; font-size: 0.88rem; }
[data-testid="stExpander"] details { border-radius: 6px; border-color: #E2E8F0; }
.stTabs [data-baseweb="tab-list"] { gap: 1.25rem; }
.stTabs [data-baseweb="tab"] { font-size: 0.92rem; padding: 0.4rem 0; }
[data-testid="stProgress"] > div > div { height: 4px; }

/* Footer */
.foot { color: #94A3B8; font-size: 0.78rem; border-top: 1px solid #E2E8F0; margin-top: 3rem; padding-top: 0.9rem; line-height: 1.6; }
</style>
"""


def e(s) -> str:
    """Escape text for HTML (keeps apostrophes readable)."""
    return html.escape("" if s is None else str(s), quote=False)


def section(title: str) -> str:
    return f'<div class="sec">{e(title)}</div>'


def fact_row(label, value, explain=None, meta=None) -> str:
    parts = [f'<div class="row"><div class="row-top"><span class="row-label">{e(label)}</span>'
             f'<span class="row-value">{e(value)}</span></div>']
    if explain:
        parts.append(f'<div class="row-explain">{e(explain)}</div>')
    if meta:
        parts.append(f'<div class="row-meta">{e(meta)}</div>')
    parts.append("</div>")
    return "".join(parts)


STATUS_LABEL = {"found": "Flagged · check this", "not_found": "Not flagged", "not_checked": "Not checked"}


def check_row(fl: dict) -> str:
    st_ = fl.get("status", "not_checked")
    meta = " · ".join(x for x in (fl.get("source"), fl.get("date"),
                                  f"Rule: {fl['threshold']}" if fl.get("threshold") else None) if x)
    quotes = "".join(f'<span class="quote">“{e(q)}”</span>' for q in fl.get("quotes") or [])
    out = [f'<div class="chk {st_}"><div class="row-top"><span class="row-label"><span class="code">{e(fl.get("code"))}</span>'
           f'{e(fl.get("name"))}</span><span class="pill {st_}">{STATUS_LABEL.get(st_, st_)}</span></div>',
           f'<div class="row-text">{e(fl.get("evidence"))}</div>']
    if quotes:
        out.append(f"<div>{quotes}</div>")
    if fl.get("explain"):
        out.append(f'<div class="row-explain">{e(fl["explain"])}</div>')
    if meta:
        out.append(f'<div class="row-meta">{e(meta)}</div>')
    if fl.get("note"):
        out.append(f'<div class="chk-note">{e(fl["note"])}</div>')
    out.append("</div>")
    return "".join(out)


def slim(text: str) -> str:
    return f'<div class="slim">{e(text)}</div>'
