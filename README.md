# BeastLife — AI Email Support System

An AI-powered customer-support system for **BeastLife** (an Indian sports-nutrition
brand). It connects to a Gmail inbox, reads incoming customer emails, and for each
one automatically: classifies the issue, detects sentiment and intent, decides
whether a human must be involved, and drafts a reply grounded in the company
knowledge base. Everything is surfaced on a Streamlit dashboard.

> Built as the implementation of the *AI Email Automation* project brief.
> For the full design rationale, architecture, evaluation, and limitations, see
> **[DOCUMENTATION.md](DOCUMENTATION.md)**.

---

## What it does

- **Live Gmail ingestion** — fetches unread inbox mail via the Gmail API.
- **Categorization** — 8 categories (legal, product issue, delivery, return/refund,
  billing, general enquiry, feedback/praise, spam).
- **Sentiment & intent** — 5 sentiment levels + intent flags (VIP, repeat contact,
  threatening escalation, etc.).
- **RAG reply generation** — drafts replies grounded *only* in the BeastLife
  knowledge base (no hallucinated policies).
- **Human escalation engine** — deterministic rules route risky cases (legal,
  health/safety, VIP, fake delivery, low confidence, angry repeat contacts) to a
  human, and request evidence for quality complaints before escalating.
- **Dashboard** — Inbox, Analytics, Knowledge Base, and Settings panels.
- **Idempotency** — processed mail is labelled `AI-Processed` so it is never
  handled twice.

> Safety default: the system is **read-and-draft only**. It reads mail and drafts
> replies for an agent to approve and send; it never sends email on its own.

---

## Tech stack

| Layer            | Choice                                              |
|------------------|-----------------------------------------------------|
| LLM              | Google Gemini (`gemini-2.5-flash` / `-flash-lite`)  |
| Embeddings (RAG) | `sentence-transformers` (all-MiniLM-L6-v2), local   |
| Vector store     | ChromaDB                                             |
| Email            | Gmail API (OAuth 2.0, `gmail.modify` scope)         |
| UI               | Streamlit                                            |
| Storage          | SQLite                                               |

---

## Project structure

```
beastlife-support/
├── pipeline.py                    # the "brain": classify, retrieve, escalate, draft
├── gmail_client.py                # Gmail OAuth + fetch + label (read-and-draft only)
├── app.py                         # Streamlit dashboard (Inbox/Analytics/KB/Settings)
├── BeastLife_Knowledge_Base.pdf   # company knowledge base (RAG source)
├── beastlife_eval_emails.jsonl    # 51 labelled synthetic emails (evaluation set)
├── requirements.txt
├── credentials.json               # YOUR Google OAuth secret  (not committed)
├── token.json                     # created on first login     (not committed)
└── support.db                     # processed-email store       (auto-created)
```

---

## Prerequisites

1. **Python 3.10+**
2. **A Google Gemini API key** (free) — from https://aistudio.google.com → *Get API key*.
3. **Gmail API OAuth credentials** — a `credentials.json` from Google Cloud Console
   (Desktop-app OAuth client, Gmail API enabled, your address added as a *test user*).
   See DOCUMENTATION.md § Setup for the exact steps.

---

## Setup

```bash
# 1. enter the project folder and create an isolated environment
cd beastlife-support
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. place your two credential items
#    - put credentials.json in this folder
#    - set your Gemini key for this terminal session:
export GEMINI_API_KEY="your-gemini-key"     # Windows: setx GEMINI_API_KEY "your-key"
```

---

## Running it

**Test the pipeline (no Gmail needed):**
```bash
python pipeline.py
```
Builds the knowledge base and runs one sample email end to end.

**Test the Gmail connection:**
```bash
python gmail_client.py
```
First run opens a browser for Google sign-in (approve the "unverified app" — it is
your own test app). Prints the unread emails it can see.

**Launch the dashboard:**
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`. Go to **Inbox → Fetch & Process new emails**.

---

## Evaluating accuracy

The repo ships with `beastlife_eval_emails.jsonl` — 51 hand-labelled synthetic
emails covering every category, sentiment, and escalation case. The evaluation
methodology and results (category / sentiment / escalation accuracy, and the
error analysis) are documented in DOCUMENTATION.md § Evaluation.

---

## Security notes

- **Never commit** `credentials.json`, `token.json`, or your API key. The included
  `.gitignore` already excludes them.
- The OAuth scope is `gmail.modify` — read + label only. It cannot send mail.
- On Google's free Gemini tier, inputs may be used to improve Google's models, so
  do not run real customer data through the free tier in production.

---

## Status & scope

The intelligence pipeline, live Gmail ingestion, escalation engine, RAG replies,
and dashboard are all working end to end. The 60-second background poller and a
multi-tenant production deployment are described as the production path in
DOCUMENTATION.md § Limitations & Future Work but are intentionally out of scope
for this build (a notebook/desktop environment cannot host a persistent server).
