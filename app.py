"""
app.py — BeastLife AI Support Dashboard (Streamlit)

Ties the pipeline + Gmail together with a UI. Run it with:

    export GEMINI_API_KEY="your-key"      # same key as pipeline.py
    streamlit run app.py

It opens in your browser. The "Fetch & Process new emails" button is the
poller: it pulls unprocessed inbox mail, runs each through the pipeline,
stores the result in support.db (SQLite), and labels the Gmail message
'AI-Processed' so it's never handled twice.

Four panels (matching the brief): Inbox, Analytics, Knowledge Base, Settings.
"""

import sqlite3
import json
from datetime import datetime

import pandas as pd
import streamlit as st

import pipeline
import gmail_client

DB = "support.db"

# ----------------------------------------------------------------------------
# DATABASE
# ----------------------------------------------------------------------------
def db():
    conn = sqlite3.connect(DB, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS emails (
            id TEXT PRIMARY KEY,
            received TEXT,
            sender TEXT,
            subject TEXT,
            body TEXT,
            category TEXT,
            sentiment TEXT,
            confidence REAL,
            action TEXT,
            reasons TEXT,
            draft TEXT
        )""")
    return conn


def save_email(conn, msg, result):
    cls = result["classification"]
    conn.execute(
        "INSERT OR REPLACE INTO emails VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        (msg["id"], datetime.now().isoformat(timespec="seconds"),
         msg["from"], msg["subject"], msg["body"],
         "|".join(cls["category"]), cls["sentiment"], cls["confidence"],
         result["action"], "; ".join(result["reasons"]),
         result["draft_reply"] or ""))
    conn.commit()


def load_df(conn):
    return pd.read_sql_query("SELECT * FROM emails ORDER BY received DESC", conn)


# ----------------------------------------------------------------------------
# APP SETUP
# ----------------------------------------------------------------------------
st.set_page_config(page_title="BeastLife AI Support", layout="wide")

# build the KB vector store once per session
if "kb_ready" not in st.session_state:
    with st.spinner("Loading knowledge base (first run downloads the model)..."):
        pipeline.init_kb()
    st.session_state.kb_ready = True

conn = db()

st.title("BeastLife — AI Email Support")

tab_inbox, tab_analytics, tab_kb, tab_settings = st.tabs(
    ["Inbox", "Analytics", "Knowledge Base", "Settings"])


# ----------------------------------------------------------------------------
# INBOX
# ----------------------------------------------------------------------------
with tab_inbox:
    col1, col2 = st.columns([1, 3])
    with col1:
        n = st.number_input("How many to fetch", 1, 20, 5)
        if st.button("Fetch & Process new emails", type="primary"):
            try:
                svc = gmail_client.get_service()
                msgs = gmail_client.fetch_unprocessed(svc, max_results=int(n))
                if not msgs:
                    st.info("No new (unprocessed) emails found.")
                bar = st.progress(0.0)
                for i, m in enumerate(msgs):
                    result = pipeline.process_email(m["subject"], m["body"])
                    save_email(conn, m, result)
                    gmail_client.mark_processed(svc, m["id"])  # idempotency label
                    bar.progress((i + 1) / len(msgs))
                if msgs:
                    st.success(f"Processed {len(msgs)} email(s).")
            except Exception as e:
                st.error(f"Error: {e}")

    df = load_df(conn)

    with col2:
        if df.empty:
            st.write("No processed emails yet. Click **Fetch & Process** to start.")
        else:
            cats = ["(all)"] + sorted({c for cell in df.category for c in cell.split("|")})
            acts = ["(all)"] + sorted(df.action.unique().tolist())
            f1, f2 = st.columns(2)
            pick_cat = f1.selectbox("Filter category", cats)
            pick_act = f2.selectbox("Filter action", acts)

            view = df.copy()
            if pick_cat != "(all)":
                view = view[view.category.str.contains(pick_cat)]
            if pick_act != "(all)":
                view = view[view.action == pick_act]

            st.caption(f"{len(view)} email(s)")
            st.dataframe(
                view[["received", "sender", "subject", "category",
                      "sentiment", "action"]],
                use_container_width=True, hide_index=True)

    # detail view of one email + its draft
    if not df.empty:
        st.divider()
        pick = st.selectbox("Open an email",
                            df.subject + "  —  " + df.sender)
        row = df[(df.subject + "  —  " + df.sender) == pick].iloc[0]
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Customer email")
            st.write(f"**From:** {row.sender}")
            st.write(f"**Subject:** {row.subject}")
            st.write(row.body)
        with c2:
            st.subheader("AI assessment")
            badge = {"escalate": "🔴 ESCALATE",
                     "request_evidence": "🟡 REQUEST EVIDENCE",
                     "approve_first": "🟢 DRAFT READY (approve to send)",
                     "auto_send": "🟢 AUTO-SEND",
                     "no_reply": "⚪ NO REPLY (spam)"}.get(row.action, row.action)
            st.markdown(f"### {badge}")
            st.write(f"**Category:** {row.category}")
            st.write(f"**Sentiment:** {row.sentiment}  |  **Confidence:** {row.confidence:.2f}")
            st.write(f"**Why:** {row.reasons}")
            if row.draft:
                st.text_area("Draft reply (copy to send manually)", row.draft, height=260)


# ----------------------------------------------------------------------------
# ANALYTICS
# ----------------------------------------------------------------------------
with tab_analytics:
    df = load_df(conn)
    if df.empty:
        st.write("No data yet — process some emails first.")
    else:
        a, b, c = st.columns(3)
        a.metric("Total processed", len(df))
        a.metric("Escalated", int((df.action == "escalate").sum()))
        b.metric("Auto/approve replies",
                 int(df.action.isin(["auto_send", "approve_first"]).sum()))
        b.metric("Spam ignored", int((df.action == "no_reply").sum()))
        c.metric("Avg confidence", f"{df.confidence.mean():.2f}")

        st.subheader("By category")
        cat_counts = (df.category.str.split("|").explode().value_counts())
        st.bar_chart(cat_counts)

        st.subheader("By sentiment")
        st.bar_chart(df.sentiment.value_counts())

        st.subheader("By action")
        st.bar_chart(df.action.value_counts())


# ----------------------------------------------------------------------------
# KNOWLEDGE BASE
# ----------------------------------------------------------------------------
with tab_kb:
    st.write("The reply engine retrieves from these KB chunks.")
    chunks = pipeline.build_chunks()
    st.metric("Total chunks", len(chunks))
    q = st.text_input("Test retrieval — type a customer question")
    if q:
        st.caption("Top chunks that would be retrieved:")
        for i, doc in enumerate(pipeline.retrieve(q, k=3), 1):
            st.markdown(f"**{i}.** {doc[:400]}...")


# ----------------------------------------------------------------------------
# SETTINGS
# ----------------------------------------------------------------------------
with tab_settings:
    st.write("Escalation rules currently in force (edit in `pipeline.py`):")
    st.write(f"**Confidence threshold:** {pipeline.CONFIDENCE_THRESHOLD} "
             "(below this → escalate)")
    st.write("**Legal keywords:** " + ", ".join(pipeline.LEGAL_WORDS))
    st.write("**Health/safety keywords:** " + ", ".join(pipeline.HEALTH_WORDS))
    st.write("**Fake-delivery keywords:** " + ", ".join(pipeline.FAKE_DELIVERY_WORDS))
    st.write("**Quality keywords:** " + ", ".join(pipeline.QUALITY_WORDS))
    st.info("Escalation rules: Legal language, health symptoms, fake delivery, "
            "VIP, angry + 3rd contact, or low confidence → escalate. "
            "Quality complaint with evidence → escalate; without → request evidence. "
            "Spam → no reply.")
