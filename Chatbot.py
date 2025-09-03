# =========================================================
# Financial Advisor Chatbot (Final, Clean & Commented)
# =========================================================
# Features:
# - Loads NLP champion artifacts (from the same project folder)
# - Parses the latest PDF ML report (trend/confidence/predicted_price) via PyMuPDF + Regex
# - Answers:
#   * If symbol is covered → lead with model predictions, then add general market context via LLM (non-advisory)
#   * If not covered → transparently say it's general info (non-advisory)
# - Streamlit UI:
#   * Disclaimer + acknowledgment gate
#   * Dashboard (KPIs + charts + table)
#   * Chat (main area)
# - LiteLLM: routes premium/cheap models; automatic fallbacks; token usage display
#
# Notes:
# - Everything (artifacts, config.json, CSVs) should live in this same folder.
# - Put PDF reports into ./reports (recommended) OR drop a PDF in this folder.
# - Drawer UI code is included but commented out since it didn’t behave well in my env.

import os
import re
import json
from pathlib import Path
from typing import Optional, Dict

import numpy as np
import pandas as pd
import joblib
import streamlit as st

# PDF text extraction
import fitz  # PyMuPDF

# Env + LiteLLM
from dotenv import load_dotenv
from openai import OpenAI
from litellm import completion

# -----------------------------
# Portable Paths (single-folder project)
# -----------------------------
BASE_DIR    = Path(__file__).resolve().parent
ART_DIR     = BASE_DIR            # artifacts + config.json live here
DATA_DIR    = BASE_DIR            # optional CSVs if needed
REPORTS_DIR = BASE_DIR / "reports"  # PDFs preferred here; we also check BASE_DIR
REPORTS_DIR.mkdir(exist_ok=True, parents=True)

# -----------------------------
# Streamlit Page Config
# -----------------------------
st.set_page_config(page_title="Financial Advisor Chatbot", page_icon="💹", layout="wide")

# -----------------------------
# Disclaimer (non-licensed advisor)
# -----------------------------
DISCLAIMER = (
    "⚠️ **Important:** This chatbot is **not** a licensed financial advisor. "
    "Information provided is educational and combines internal model outputs with general market knowledge. "
    "Investing involves risk; you are responsible for your decisions."
)

# -----------------------------
# Secrets & Keys (from .env)
# -----------------------------
# .env should be located in the same folder as this file
load_dotenv(BASE_DIR / ".env")
# For LiteLLM, using OpenAI requires OPENAI_API_KEY in env
# (You can add more vendor keys later for multi-vendor fallbacks)

# -----------------------------
# LiteLLM Model Aliases & Helpers
# -----------------------------
MODEL_PREMIUM = "openai/gpt-4o"       # better reasoning for model-backed context
MODEL_CHEAP   = "openai/gpt-4o-mini"  # cheaper for general info
FALLBACKS     = ["openai/gpt-4o-mini"]  # simple, you can extend with OSS vendors

def llm_chat(messages, model=MODEL_CHEAP, temperature=0.4, max_tokens=500, timeout=60):
    """General (cheaper) LLM call via LiteLLM."""
    resp = completion(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        num_retries=2,   # auto retry
    )
    # Track usage for sidebar
    st.session_state.setdefault("usage", {"prompt_tokens":0, "completion_tokens":0})
    u = resp.usage or {}
    st.session_state["usage"]["prompt_tokens"] += u.get("prompt_tokens", 0)
    st.session_state["usage"]["completion_tokens"] += u.get("completion_tokens", 0)
    return resp.choices[0].message["content"]

def llm_chat_with_fallback(messages, primary=MODEL_PREMIUM, fallbacks=FALLBACKS, temperature=0.4, max_tokens=550, timeout=90):
    """Premium path with automatic fallback(s) via LiteLLM."""
    resp = completion(
        model=primary,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        timeout=timeout,
        fallbacks=fallbacks,  # <— correct arg name (not fallback_models)
        num_retries=2,
    )
    # Track usage
    st.session_state.setdefault("usage", {"prompt_tokens":0, "completion_tokens":0})
    u = resp.usage or {}
    st.session_state["usage"]["prompt_tokens"] += u.get("prompt_tokens", 0)
    st.session_state["usage"]["completion_tokens"] += u.get("completion_tokens", 0)
    return resp.choices[0].message["content"]

# -----------------------------
# PDF Loading & Parsing
# -----------------------------
def latest_pdf_path() -> Optional[Path]:
    """Pick the newest PDF from reports/; if none, check BASE_DIR."""
    candidates = list(REPORTS_DIR.glob("*.pdf")) + list(BASE_DIR.glob("*.pdf"))
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.stat().st_mtime)

def extract_text_from_pdf(pdf_path: Path) -> str:
    """Extract full text from a PDF using PyMuPDF."""
    doc = fitz.open(pdf_path)
    chunks = [page.get_text("text") for page in doc]
    doc.close()
    return "\n".join(chunks)

def normalize_pdf_text(t: str) -> str:
    """Normalize dashes/spaces; collapse whitespace to help regex."""
    t = (t.replace("\u2010","-").replace("\u2011","-").replace("\u2012","-")
           .replace("\u2013","-").replace("\u2014","-").replace("\u2212","-"))
    t = t.replace("\u00a0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{2,}", "\n\n", t)
    return t

# Patterns for report lines like:
# Symbol: AAPL | Company: Apple Inc.
# 1-day: trend=up; confidence=0.88; predicted_price=$214.25
SYM_HEADER_RE = re.compile(r"Symbol:\s*([A-Z][A-Z0-9.\-]{0,5})\b", re.IGNORECASE)
H1  = r"(?:1\s*[- ]?\s*day|1d)"
H5  = r"(?:5\s*[- ]?\s*day|5d|week)"
H20 = r"(?:20\s*[- ]?\s*day|20d|month)"
TRIPLE = (
    r"trend\s*=\s*(up|down|stable)\s*;\s*"
    r"confidence\s*=\s*(1(?:\.0+)?|0?\.\d+|\.\d+)\s*;\s*"
    r"predicted[_ ]price\s*=\s*\$(\d+(?:\.\d+)?)"
)
H1_RE  = re.compile(H1  + r"\s*:\s*" + TRIPLE, re.IGNORECASE)
H5_RE  = re.compile(H5  + r"\s*:\s*" + TRIPLE, re.IGNORECASE)
H20_RE = re.compile(H20 + r"\s*:\s*" + TRIPLE, re.IGNORECASE)

def parse_predictions_from_text(text: str) -> Dict[str, Dict]:
    """Return dict: {SYM: {'1d': {...}, '5d': {...}, '20d': {...}}}."""
    preds = {}
    blocks = re.split(r"(?=^\s*Symbol:\s*)", text, flags=re.IGNORECASE | re.MULTILINE)
    for blk in blocks:
        if not blk.strip():
            continue
        sm = SYM_HEADER_RE.search(blk)
        if not sm:
            continue
        sym = sm.group(1).upper()
        out = {}
        for tag, rx in [("1d", H1_RE), ("5d", H5_RE), ("20d", H20_RE)]:
            m = rx.search(blk)
            if m:
                trend = m.group(1).lower()
                conf  = float(m.group(2))
                price = float(m.group(3))
                out[tag] = {"trend": trend, "conf": conf, "price": price}
        if out:
            preds[sym] = out
    return preds

# -----------------------------
# NLP Champion Loader (from same folder)
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_nlp_artifacts(art_dir: Path):
    """Load champion config + models. Fallback to rules if missing."""
    cfg_path = art_dir / "config.json"
    if not cfg_path.exists():
        st.warning("Missing config.json in the project folder. Falling back to rules-only NLP.")
        cfg = {"champion": "rules", "backend": "rules", "sym_threshold": 0.75, "hz_threshold": 0.70}
        tfidf = sym_le = hz_le = lr_sym = lr_hz = nb_sym = nb_hz = None
    else:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        # Optional artifacts
        tfidf = joblib.load(art_dir / "tfidf.pkl")   if (art_dir / "tfidf.pkl").exists()   else None
        sym_le= joblib.load(art_dir / "sym_le.pkl")  if (art_dir / "sym_le.pkl").exists()  else None
        hz_le = joblib.load(art_dir / "hz_le.pkl")   if (art_dir / "hz_le.pkl").exists()   else None
        lr_sym= joblib.load(art_dir / "lr_sym_clf.pkl") if (art_dir / "lr_sym_clf.pkl").exists() else None
        lr_hz = joblib.load(art_dir / "lr_hz_clf.pkl")  if (art_dir / "lr_hz_clf.pkl").exists()  else None
        nb_sym= joblib.load(art_dir / "nb_sym_clf.pkl") if (art_dir / "nb_sym_clf.pkl").exists() else None
        nb_hz = joblib.load(art_dir / "nb_hz_clf.pkl")  if (art_dir / "nb_hz_clf.pkl").exists()  else None

    SYM_T = float(cfg.get("sym_threshold", cfg.get("nb_sym_threshold", 0.75)))
    HZ_T  = float(cfg.get("hz_threshold",  cfg.get("nb_hz_threshold",  0.70)))

    # Minimal rules fallback
    COMPANY_TO_TICKER = {
        "apple":"AAPL","microsoft":"MSFT","tesla":"TSLA","amazon":"AMZN",
        "google":"GOOGL","alphabet":"GOOGL","meta":"META","facebook":"META",
        "nvidia":"NVDA","netflix":"NFLX","intel":"INTC","amd":"AMD",
        "ibm":"IBM","adobe":"ADBE","paypal":"PYPL","uber":"UBER","lyft":"LYFT",
        "shopify":"SHOP","spotify":"SPOT","qualcomm":"QCOM","oracle":"ORCL","salesforce":"CRM"
    }
    def _rb_symbol(text: str):
        m = re.search(r"\b([A-Z]{2,5})\b", text)
        if m and m.group(1) in set(COMPANY_TO_TICKER.values()):
            return m.group(1)
        t = text.lower()
        for name, sym in COMPANY_TO_TICKER.items():
            if name in t: return sym
        return None
    def _rb_horizon(text: str):
        t = text.lower()
        if re.search(r"\b(today|tomorrow|next day|1 ?day|24 hours)\b", t): return "1d"
        if re.search(r"\b(this week|next week|5 ?days|in five days|over the next week)\b", t): return "5d"
        if re.search(r"\b(this month|next month|20 ?days|twenty days|over the next month)\b", t): return "20d"
        return None

    def _predict_rules(q: str):
        return _rb_symbol(q), _rb_horizon(q)

    def _ml_predict_symbol_proba(q: str, model):
        proba = model.predict_proba(tfidf.transform([q]))[0]
        i = int(np.argmax(proba))
        return sym_le.inverse_transform([i])[0], float(proba[i])

    def _ml_predict_horizon_proba(q: str, model):
        proba = model.predict_proba(tfidf.transform([q]))[0]
        i = int(np.argmax(proba))
        return hz_le.inverse_transform([i])[0], float(proba[i])

    def _predict_lr(q: str):
        s_idx = lr_sym.predict(tfidf.transform([q]))[0]
        h_idx = lr_hz.predict(tfidf.transform([q]))[0]
        return sym_le.inverse_transform([s_idx])[0], hz_le.inverse_transform([h_idx])[0]

    def _predict_nb(q: str):
        s_idx = nb_sym.predict(tfidf.transform([q]))[0]
        h_idx = nb_hz.predict(tfidf.transform([q]))[0]
        return sym_le.inverse_transform([s_idx])[0], hz_le.inverse_transform([h_idx])[0]

    def _predict_hybrid_lr(q: str):
        s, sc = _ml_predict_symbol_proba(q, lr_sym)
        h, hc = _ml_predict_horizon_proba(q, lr_hz)
        s_final = s if sc >= SYM_T else _rb_symbol(q)
        h_final = h if hc >= HZ_T  else _rb_horizon(q)
        return s_final, h_final

    def _predict_hybrid_nb(q: str):
        s, sc = _ml_predict_symbol_proba(q, nb_sym)
        h, hc = _ml_predict_horizon_proba(q, nb_hz)
        s_final = s if sc >= SYM_T else _rb_symbol(q)
        h_final = h if hc >= HZ_T  else _rb_horizon(q)
        return s_final, h_final

    CHAMPION = cfg.get("champion", "rules")
    BACKEND  = cfg.get("backend", "rules")

    if CHAMPION == "hybrid_lr" and lr_sym is not None and lr_hz is not None:
        predictor = _predict_hybrid_lr
    elif CHAMPION == "hybrid_nb" and nb_sym is not None and nb_hz is not None:
        predictor = _predict_hybrid_nb
    elif BACKEND == "lr_tfidf" and lr_sym is not None and lr_hz is not None:
        predictor = _predict_lr
    elif BACKEND == "nb_tfidf" and nb_sym is not None and nb_hz is not None:
        predictor = _predict_nb
    else:
        predictor = _predict_rules

    return {"predictor": predictor, "cfg": cfg, "SYM_T": SYM_T, "HZ_T": HZ_T}

art = load_nlp_artifacts(ART_DIR)

# -----------------------------
# Load & Parse Latest Report
# -----------------------------
pdf_path = latest_pdf_path()
if pdf_path is None:
    predictions = {}
else:
    raw_text = extract_text_from_pdf(pdf_path)
    norm_text = normalize_pdf_text(raw_text)
    predictions = parse_predictions_from_text(norm_text)

# -----------------------------
# Dashboard Helpers
# -----------------------------
def predictions_to_df(preds: dict) -> pd.DataFrame:
    rows = []
    for sym, d in preds.items():
        for hz in ("1d","5d","20d"):
            if hz in d:
                rows.append({
                    "symbol": sym,
                    "horizon": hz,
                    "trend": d[hz]["trend"],
                    "confidence": d[hz]["conf"],
                    "predicted_price": d[hz]["price"],
                })
    return pd.DataFrame(rows)

def format_model_slice(sym: str, hz: Optional[str]) -> str:
    d = predictions.get(sym)
    if not d:
        return ""
    def fmt(h):
        return f"{h}: trend={d[h]['trend']}, confidence={d[h]['conf']:.2f}, predicted_price=${d[h]['price']:.2f}"
    if hz and hz in d:
        return fmt(hz)
    return "; ".join(fmt(h) for h in ("1d","5d","20d") if h in d)

# -----------------------------
# Sidebar (settings + usage + refresh)
# -----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    st.markdown(f"**NLP Champion**: `{art['cfg'].get('champion','rules')}`  \n**Backend**: `{art['cfg'].get('backend','rules')}`")
    st.markdown(f"**Symbols parsed**: {len(predictions)}")
    if pdf_path:
        st.caption(f"Report: {pdf_path.name}")

    if "usage" in st.session_state:
        u = st.session_state["usage"]
        st.markdown(f"**Tokens** — prompt: {u['prompt_tokens']}, completion: {u['completion_tokens']}")

    if st.button("🔄 Re-scan latest PDF", key="rescan_pdf_btn"):
        pdf_path = latest_pdf_path()
        if pdf_path:
            raw_text = extract_text_from_pdf(pdf_path)
            norm_text = normalize_pdf_text(raw_text)
            predictions = parse_predictions_from_text(norm_text)
            st.success(f"Refreshed. Found {len(predictions)} symbols.")
        else:
            st.warning("No PDF found. Add a report to ./reports or this folder.")

# -----------------------------
# Main — Disclaimer Gate
# -----------------------------
st.title("💬 Financial Advisor Chatbot")
st.caption("Uses a daily ML report + general market context")
st.info(DISCLAIMER)

if "ack" not in st.session_state:
    st.session_state.ack = False

col1, col2 = st.columns([1,3])
with col1:
    if not st.session_state.ack:
        if st.button("I acknowledge", key="acknowledge_btn"):
            st.session_state.ack = True
if not st.session_state.ack:
    st.stop()

# -----------------------------
# Dashboard (KPIs + charts + table)
# -----------------------------
if predictions:
    df_long = predictions_to_df(predictions)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Symbols Parsed", df_long["symbol"].nunique())
    with c2:
        st.metric("Avg Confidence (1d)", round(df_long.query("horizon=='1d'")["confidence"].mean(), 2))
    with c3:
        st.metric("Avg Confidence (5d)", round(df_long.query("horizon=='5d'")["confidence"].mean(), 2))
    with c4:
        st.metric("Avg Confidence (20d)", round(df_long.query("horizon=='20d'")["confidence"].mean(), 2))

    # Charts (Altair)
    import altair as alt

    st.subheader("Predicted Prices")
    price_chart = alt.Chart(df_long).mark_bar().encode(
        x=alt.X('symbol:N', sort='-y', title="Symbol"),
        y=alt.Y('predicted_price:Q', title="Predicted Price"),
        color='horizon:N',
        column=alt.Column('horizon:N', header=alt.Header(labelAngle=0))
    ).properties(height=220)
    st.altair_chart(price_chart, use_container_width=True)

    st.subheader("Trend Distribution")
    trend_counts = df_long.groupby(["horizon","trend"]).size().reset_index(name="count")
    trend_chart = alt.Chart(trend_counts).mark_bar().encode(
        x=alt.X('trend:N', title="Trend"),
        y=alt.Y('count:Q', title="Count"),
        color='trend:N',
        column='horizon:N'
    ).properties(height=220)
    st.altair_chart(trend_chart, use_container_width=True)

    st.subheader("Confidence by Ticker & Horizon")
    conf_pivot = df_long.pivot_table(index="symbol", columns="horizon", values="confidence", aggfunc="mean")
    st.dataframe(conf_pivot.style.format("{:.2f}"))

    st.subheader("Prediction Table")
    st.dataframe(df_long.sort_values(["symbol","horizon"]))
else:
    st.info("No predictions available to visualize yet.")

# -----------------------------
# Chat: simple main-area chat (drawer is commented below)
# -----------------------------
if "history" not in st.session_state:
    st.session_state.history = [{"role":"assistant","content":"👋 Welcome! Ask about a stock and horizon (e.g., 'What’s Apple doing this week?')."}]

def answer_user_question(user_q: str) -> str:
    sym, hz = art["predictor"](user_q)
    if sym and sym in predictions:
        lead = f"**Based on our model's prediction for {sym}:** {format_model_slice(sym, hz)}\n\n"
        messages = [
            {"role":"system","content":"You are a careful financial research assistant. Be concise and avoid prescriptive advice."},
            {"role":"user","content":(
                f"Provide general, non-advisory context for {sym}"
                + (f" over a {hz} horizon" if hz else "")
                + ". Include typical risk factors and what could invalidate a short-term forecast. Under 180 words."
            )}
        ]
        extra = llm_chat_with_fallback(messages, primary=MODEL_PREMIUM)
        return lead + "_Note: The following is general market context, not from the model._\n\n" + extra
    else:
        messages = [
            {"role":"system","content":"You are a careful financial research assistant. Be concise and avoid prescriptive advice."},
            {"role":"user","content":(
                f"The user asked: {user_q}\n"
                "We do not have a model prediction for this exact symbol/horizon. "
                "Provide general, non-advisory information relevant to the query (under 180 words)."
            )}
        ]
        extra = llm_chat(messages, model=MODEL_CHEAP)
        return "_This topic is not included in our model's latest prediction report._\n\n" + extra

# Render history
for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

# Main chat input (unique key)
prompt = st.chat_input("Ask your investment question...", key="main_chat_input")
if prompt:
    st.session_state.history.append({"role":"user","content":prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                reply = answer_user_question(prompt)
            except Exception as e:
                reply = f"Error: {e}"
        st.markdown(reply)
    st.session_state.history.append({"role":"assistant","content":reply})

# (Optional) Chat Drawer — currently disabled
ENABLE_CHAT_DRAWER = False
if ENABLE_CHAT_DRAWER:
    # NOTE: Drawer UI intentionally disabled for this build.
    # To re-enable later, set ENABLE_CHAT_DRAWER = True and bring back the drawer code.
    pass


# -----------------------------
# End of file
# -----------------------------
