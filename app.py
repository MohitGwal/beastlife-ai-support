"""
app.py — BeastLife AI Support Dashboard (Streamlit)

Works in two modes:
  • LOCAL  — full Gmail "Fetch & Process" (needs credentials.json + token.json)
  • HOSTED — demo mode: paste an email or pick a sample, no Gmail needed
             (used for the public deployed link, where Gmail OAuth can't run)

Local run:
    export GEMINI_API_KEY="your-key"
    streamlit run app.py

Hosted (Streamlit Community Cloud): set GEMINI_API_KEY in the app's Secrets.
"""

import os
import sqlite3
import json
from datetime import datetime

import pandas as pd
import streamlit as st

import pipeline

# On Streamlit Cloud the key comes from st.secrets; locally from the environment.
try:
    if "GEMINI_API_KEY" in st.secrets:
        os.environ["GEMINI_API_KEY"] = st.secrets["GEMINI_API_KEY"]
except Exception:
    pass  # no secrets file locally — that's fine, key comes from the environment

# Gmail only works locally (OAuth needs your credentials.json). Detect availability.
GMAIL_AVAILABLE = os.path.exists("credentials.json")
if GMAIL_AVAILABLE:
    import gmail_client

DB = "support.db"

# Sample emails for the hosted demo (so a reviewer can try the pipeline instantly)
SAMPLES = {
    "Product issue (normal)":
        ("My protein has lumps",
         "Hi, I opened my Pro Concentrate chocolate tub and noticed lumps in the "
         "powder. Is the product spoiled or safe to use?"),
    "Health/safety (escalates)":
        ("Allergic reaction after using your protein",
         "After taking your Performance Protein I developed itching and red patches "
         "on my arms and stomach. I'm worried, what should I do?"),
    "Legal threat (escalates)":
        ("Refund not received - taking this to consumer court",
         "It has been 25 days since my order was returned and I still have no refund "
         "of Rs. 4,499. If this is not resolved in 48 hours I will file a complaint "
         "in consumer court. Order ID: BL-882144"),
    "Spam (no reply)":
        ("Boost your website traffic - guaranteed #1 ranking",
         "Hi, we're a digital marketing agency and can get your site to rank #1 on "
         "Google and 10x your sales. Reply to book a free SEO audit this week!"),
    "Delivery - fake delivery (escalates)":
        ("Order marked delivered but never received",
         "My order shows DELIVERED but nobody came and no OTP was asked. This is a "
         "fake delivery. Please fix this immediately. Order BL-559013"),
    "General enquiry (drafts reply)":
        ("Is your protein safe for diabetics?",
         "My father is diabetic and wants to start protein. Is it safe for him, and "
         "which one do you recommend?"),
}


# ----------------------------------------------------------------------------
# DATABASE
# ----------------------------------------------------------------------------
def db():
    conn = sqlite3.connect(DB, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS emails (
            id TEXT PRIMARY KEY, received TEXT, sender TEXT, subject TEXT,
            body TEXT, category TEXT, sentiment TEXT, confidence REAL,
            action TEXT, reasons TEXT, draft TEXT)""")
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

if "kb_ready" not in st.session_state:
    with st.spinner("Loading knowledge base (first run downloads the model)..."):
        pipeline.init_kb()
    st.session_state.kb_ready = True

conn = db()
st.title("BeastLife — AI Email Support")
if not GMAIL_AVAILABLE:
    st.caption("Demo mode — paste an email or pick a sample below. "
               "(Live Gmail fetch runs in the local version; see the screen recording.)")

tab_inbox, tab_analytics, tab_kb, tab_settings = st.tabs(
    ["Inbox", "Analytics", "Knowledge Base", "Settings"])


# ----------------------------------------------------------------------------
# INBOX
# ----------------------------------------------------------------------------
with tab_inbox:

    # ---- Input area: Gmail fetch (local) OR demo processor (hosted) ----
    if GMAIL_AVAILABLE:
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
                    gmail_client.mark_processed(svc, m["id"])
                    bar.progress((i + 1) / len(msgs))
                if msgs:
                    st.success(f"Processed {len(msgs)} email(s).")
            except Exception as e:
                st.error(f"Error: {e}")
    else:
        st.subheader("Process an email")
        sample = st.selectbox("Pick a sample", ["(write my own)"] + list(SAMPLES))
        if sample != "(write my own)":
            d_subj, d_body = SAMPLES[sample]
        else:
            d_subj, d_body = "", ""
        subj = st.text_input("Subject", d_subj)
        body = st.text_area("Body", d_body, height=140)
        if st.button("Process this email", type="primary"):
            if not body.strip():
                st.warning("Please enter an email body.")
            else:
                try:
                    result = pipeline.process_email(subj, body)
                    msg = {"id": f"demo_{datetime.now().timestamp()}",
                           "from": "demo@customer.com",
                           "subject": subj or "(no subject)", "body": body}
                    save_email(conn, msg, result)
                    st.success("Processed — see it below.")
                except Exception as e:
                    st.error(f"Error: {e}")

    # ---- Processed-email table + detail view (shared by both modes) ----
    df = load_df(conn)
    st.divider()
    if df.empty:
        st.write("No processed emails yet.")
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
            view[["received", "sender", "subject", "category", "sentiment", "action"]],
            use_container_width=True, hide_index=True)

        st.divider()
        pick = st.selectbox("Open an email", df.subject + "  —  " + df.sender)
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
                st.text_area("Draft reply", row.draft, height=260)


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
        st.bar_chart(df.category.str.split("|").explode().value_counts())
        st.subheader("By sentiment")
        st.bar_chart(df.sentiment.value_counts())
        st.subheader("By action")
        st.bar_chart(df.action.value_counts())


# ----------------------------------------------------------------------------
# KNOWLEDGE BASE
# ----------------------------------------------------------------------------
with tab_kb:
    st.write("The reply engine retrieves from these KB chunks.")
    st.metric("Total chunks", len(pipeline.build_chunks()))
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
    st.write(f"**Confidence threshold:** {pipeline.CONFIDENCE_THRESHOLD} (below → escalate)")
    st.write("**Legal keywords:** " + ", ".join(pipeline.LEGAL_WORDS))
    st.write("**Health/safety keywords:** " + ", ".join(pipeline.HEALTH_WORDS))
    st.write("**Fake-delivery keywords:** " + ", ".join(pipeline.FAKE_DELIVERY_WORDS))
    st.write("**Quality keywords:** " + ", ".join(pipeline.QUALITY_WORDS))
    st.info("Legal language, health symptoms, fake delivery, VIP, angry + 3rd "
            "contact, or low confidence → escalate. Quality complaint with evidence "
            "→ escalate; without → request evidence. Spam → no reply.")
