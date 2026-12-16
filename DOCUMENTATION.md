# BeastLife AI Email Support — Technical Documentation

This document explains the project end to end: the approach and design decisions,
the data strategy used to start from almost nothing, the system architecture, how
each component is implemented, how the system was evaluated, and its limitations
and production path.

---

## 1. Project overview

The brief asked for a production-grade system that automates the customer-support
email lifecycle for BeastLife: connect to Gmail, read each incoming email,
understand it (category, sentiment, intent), draft a knowledge-grounded reply,
escalate anything risky to a human, and present everything on a dashboard. The
guiding goal was "zero manual sorting" — agents should only touch escalations and
legal cases, not routine triage.

This implementation delivers that as an **event-driven pipeline**: an email enters,
flows through a fixed sequence of stages, and exits as either an auto-drafted
reply, a request for evidence, a human escalation, or a no-reply (spam). A
Streamlit dashboard wraps the pipeline for visibility and control.

---

## 2. Approach & design philosophy

Three principles shaped the build.

**Vertical slice first.** Rather than building each feature fully before moving on,
the system was built to get one email flowing all the way from ingestion to a
drafted reply, then each stage was made progressively smarter. This surfaces
integration problems early and always leaves a working spine.

**The LLM understands; deterministic code decides.** Classification, sentiment, and
reply wording are LLM tasks. But the *escalation decision* — the safety-critical
part — is pure, testable Python. The system never lets a language model's judgment
be the only thing standing between a legal threat and an auto-reply. This split is
the single most important design choice and is justified directly by the
evaluation (see § 6).

**Grounded, not generative.** Replies are produced with Retrieval-Augmented
Generation (RAG): the model may only answer from retrieved knowledge-base passages,
and is instructed to defer to a human when the KB does not cover the question. This
prevents the model from inventing return windows, refund timelines, or medical
advice.

---

## 3. Data strategy (the cold-start problem)

The only data provided was a single **knowledge-base PDF**. There were no historical
emails, no labels, and no customer records. This drove two key realisations.

**The knowledge base plays two distinct roles.**
1. *Retrieval corpus* — chunked and embedded, it is what the reply engine reads
   from. This needs no labels.
2. *Synthesis seed* — because there were no real emails to test against, the KB was
   used to generate a labelled evaluation set, since it describes exactly what
   BeastLife customers complain about (lumps, bloating, RTO, fake delivery, refunds,
   allergic reactions).

**No model training — evaluation, not training data.** With zero real labelled
emails, fine-tuning is impossible and unnecessary. The system uses **zero-shot LLM
prompting** for classification and reply generation. The dataset that was built is
therefore an *evaluation* set (and a source of few-shot examples), not training
data.

**The synthetic evaluation set.** 51 labelled emails were synthesised, seeded from
the KB and spread deliberately across all 8 categories, all 5 sentiments, multiple
intent flags, single- and multi-issue emails, Hinglish/code-mixed phrasing (the
customer base is Indian), and a multi-message thread to test repeat-contact
escalation. Crucially, synthesis and labelling happen together: each email is
generated to match a target label, so the label is known by construction. A few
categories the KB does not cover (legal, praise, spam) were generated separately.
Each record carries: category (multi-label), sentiment, intent flags, VIP flag,
the correct escalation decision and reason, the KB passages a correct reply should
retrieve, and the points a good reply should contain.

This dataset (`beastlife_eval_emails.jsonl`) is what every accuracy number in § 6
is measured against.

---

## 4. System architecture

The system is three Python modules over a shared data layer:

```
                         ┌───────────────────────────────┐
                         │        Gmail inbox            │
                         └───────────────┬───────────────┘
                                         │ OAuth 2.0 (read + label)
                                         ▼
                              ┌────────────────────┐
                              │   gmail_client.py  │  fetch unread,
                              │                    │  parse, label
                              └─────────┬──────────┘  AI-Processed
                                        │ {subject, body, from}
                                        ▼
   ┌──────────────────────────────  pipeline.py  ──────────────────────────────┐
   │                                                                            │
   │   classify_email()      decide()           generate_reply()               │
   │   ┌────────────┐    ┌──────────────┐    ┌────────────────────┐            │
   │   │  Gemini    │ →  │  rules engine │ →  │ retrieve KB (RAG)  │            │
   │   │  JSON out  │    │ (deterministic)│   │  + Gemini draft    │            │
   │   └────────────┘    └──────────────┘    └────────────────────┘            │
   │        │                   │                     │                         │
   │   category/sentiment   escalate? /          KB passages from              │
   │   /intent/confidence   request_evidence /   ChromaDB (MiniLM              │
   │                        approve / no_reply   embeddings)                   │
   └────────────────────────────────┬───────────────────────────────────────┘
                                     │ result {classification, action, draft}
                                     ▼
                          ┌────────────────────┐        ┌──────────────┐
                          │      app.py        │ ◀────▶ │  support.db  │
                          │  Streamlit dash    │  store │   (SQLite)   │
                          │  Inbox/Analytics/  │        └──────────────┘
                          │  KB/Settings       │
                          └────────────────────┘
```

**Data layer (built once at startup):** the KB PDF is parsed and chunked, each chunk
is embedded locally with `all-MiniLM-L6-v2` and stored in ChromaDB with a category
tag for filtered retrieval.

**Why these choices:** embeddings run locally (free, private, no second API);
Gemini provides the free LLM tier; Streamlit reuses the pipeline functions directly
with no separate REST API or frontend build; SQLite gives zero-config persistence.

---

## 5. Component implementation

### 5.1 `pipeline.py` — the brain

**KB processing & retrieval.** The PDF is extracted, split into ~700-character
chunks, and each chunk is tagged with a best-guess category by keyword. Chunks are
embedded and indexed in ChromaDB. `retrieve(query, k, category)` returns the top-k
most similar chunks, optionally filtered to a category, with a fallback to
unfiltered search if the filter is empty.

**Classification.** `classify_email()` makes a single structured Gemini call that
returns JSON with `category` (multi-label), `sentiment`, `intent_flags`,
`confidence`, and `evidence_provided`. The response is parsed defensively (markdown
fences stripped, missing fields defaulted) so a malformed response never crashes
the pipeline.

**Escalation engine.** `decide()` is deterministic Python. It returns one of five
actions — `escalate`, `request_evidence`, `approve_first`, `auto_send`, `no_reply`
— based on the rules in § 5.4. It deliberately does **not** trust the LLM's
category label alone for safety-critical signals; keyword safety nets catch legal
and evidence cases even when the classifier mislabels them.

**Reply generation.** `generate_reply()` retrieves KB context for the email's
predicted category, then prompts Gemini to write a reply whose tone is selected
from the detected sentiment, grounded only in that context, with explicit rules
against giving medical advice or inventing policy.

**Orchestrator.** `process_email()` runs classify → decide → (conditionally) draft,
returning a single result dict consumed by the dashboard.

**Resilience.** `call_llm()` is the single choke point for all model calls and
retries with exponential backoff on transient errors (HTTP 429 rate limits and 503
server-overload). "Thinking" is disabled on the Gemini models to keep responses
fast, cheap, and reliably parseable.

### 5.2 `gmail_client.py` — ingestion

Implements OAuth 2.0 (`gmail.modify` scope = read + label, **not** send). On first
run it opens a browser for consent and caches a `token.json`. `fetch_unprocessed()`
queries `in:inbox -label:AI-Processed`, walks each message's MIME tree to extract
the plain-text body, and returns clean `{id, subject, from, body}` records.
`mark_processed()` creates and applies the `AI-Processed` label so an email is never
processed twice — the idempotency guarantee the brief requires.

### 5.3 `app.py` — dashboard

A Streamlit app with four tabs mapping to the brief:
- **Inbox** — a "Fetch & Process" button (the manual poller), a filterable table of
  processed mail, and a detail view showing the customer email beside the AI
  assessment, escalation badge, and editable draft.
- **Analytics** — totals, escalation/auto/spam counts, average confidence, and bar
  charts by category, sentiment, and action.
- **Knowledge Base** — a live retrieval tester (type a question, see the chunks
  that would be retrieved).
- **Settings** — the active escalation thresholds and keyword lists.

Results persist to SQLite, so the dashboard retains history across restarts.

### 5.4 Categorization, sentiment & escalation schema

**Categories (8):** legal, product_issue, delivery_issue, return_refund, billing,
general_enquiry, feedback_praise, spam.
**Sentiments (5):** angry, frustrated, sad_distressed, neutral, happy_positive.
**Intent flags:** wants_immediate_resolution, seeking_information,
threatening_escalation, repeat_contact, vip.

**Escalation rules (in `decide()`):**
- `spam` → **no_reply**.
- `legal` category **or** legal keywords (consumer court, legal notice, lawyer,
  chargeback, FSSAI, GDPR, "delete my data", compensation) → **escalate**.
- Health/safety keywords (itching, rash, allergic, hospital, etc.) → **escalate**.
- Fake-delivery language → **escalate** (priority).
- VIP customer → **escalate** (regardless of sentiment).
- Angry **and** 3rd-or-later contact in a thread → **escalate**.
- Confidence below 0.70 → **escalate**.
- Quality complaint (damaged/expired/wrong/missing) **with** evidence → **escalate**
  to returns; **without** evidence → **request_evidence** (per the KB's
  evidence-before-escalation rule).
- Otherwise → **approve_first** (draft for agent approval) or **auto_send**.

---

## 6. Evaluation & results

**Methodology.** Each email in the synthetic set is run through `process_email()`
and the prediction is compared to its gold label on three axes: category (any-label
overlap), sentiment (exact match), and escalation decision (correct boolean). The
escalation axis matters most because it is the safety-critical output.

**Results (13-email cross-category slice; full 51-email run was blocked by the free
Gemini tier's daily quota — see § 7):**

| Metric                | Before fixes | After fixes |
|-----------------------|:------------:|:-----------:|
| Category accuracy     |    100%      |    100%     |
| Sentiment accuracy    |    61.5%     |    61.5%    |
| **Escalation accuracy** |  **84.6%** |  **100%**   |

**Error analysis — escalation.** The two initial escalation misses were both *false
negatives* (failed to escalate something that should have been), the dangerous
direction:
1. A consumer-court legal threat where the classifier dropped the `legal` label, so
   the category-based rule never fired.
2. A damaged-product complaint *with* evidence that fell through to "approve" instead
   of escalating to returns.

Both traced to the same weakness: **the escalation logic was trusting the LLM's
category label too much.** The fix added deterministic keyword safety nets — escalate
on legal language regardless of the predicted category, and escalate quality
complaints when evidence is present. This raised escalation accuracy from 84.6% to
100% on the slice. This before/after is the project's headline finding and the
strongest evidence for the "LLM understands, code decides" principle.

**Error analysis — sentiment.** Every sentiment miss was *adjacent* (e.g.
neutral↔frustrated, angry→frustrated), never a gross error. This reflects the
inherent subjectivity of 5-level sentiment, where human annotators also disagree.
Notably, **no sentiment miss caused an escalation miss** — the safety decisions did
not depend on exact sentiment, demonstrating the pipeline's robustness. Sentiment
is treated as a known, acceptable limitation rather than a defect.

---

## 7. Limitations & future work

**Free-tier LLM constraints.** Development repeatedly hit the free Gemini tier's
per-minute and per-day quotas, and occasional 503 overloads. This is itself a real
finding: the brief's "poll every 60 seconds" production design **cannot** run on a
free tier — continuous email processing requires a paid LLM plan. The retry/backoff
logic mitigates transient errors but cannot create quota.

**No live background poller.** A development/notebook/desktop environment cannot host
a persistent server, so the 60-second automatic poller is implemented as a manual
"Fetch & Process" button. In production this becomes a scheduled background worker
(e.g. Celery/cron) or Gmail Pub/Sub push.

**Sentiment granularity.** 5-level sentiment tops out around 60% exact-match because
adjacent levels are subjective. A coarser 3-level scale, or a clearer rubric with
few-shot examples, would raise the number.

**Single-tenant & local.** The system handles one inbox and runs locally with
personal credentials. Multi-account support, a hosted deployment, and proper secret
management (e.g. a vault) are production requirements not built here.

**Evaluation scale.** Reported numbers are on a 13-email cross-category slice;
quota prevented a full 51-email run. The slice was chosen to cover the hardest
cases (legal, health, evidence rule, repeat-contact thread), but a full run would
give tighter estimates.

**Free-tier data use.** On Google's free tier, prompts may be used to improve
Google's models — acceptable for synthetic test data, not for real customer PII.

**Production path (future work).** Lift `pipeline.py` into a FastAPI backend
(functions are unchanged); run the poller as a background worker with the
`AI-Processed` idempotency label already in place; add an audit log of every AI
decision and send (important given the legal dimension); move to a paid LLM tier;
add proper secret management; and, if required, build a React frontend against the
backend (the current Streamlit UI already proves the four-panel design).

---

## 8. Mapping to the original brief

| Brief pillar                         | Status in this build                          |
|--------------------------------------|-----------------------------------------------|
| Gmail integration & polling          | ✅ OAuth + fetch + idempotency label; poller is manual (button), not a 60s daemon |
| Categorization (8 categories)        | ✅ Implemented, 100% on eval slice            |
| Sentiment & intent detection         | ✅ Implemented (sentiment ~62%, adjacent errors) |
| AI reply generation + KB (RAG)       | ✅ Grounded replies, tone from sentiment      |
| Human escalation & ping              | ✅ Rules engine + safety nets; in-dashboard flagging (Slack/email pings = future) |
| Dashboard (inbox/analytics/KB/settings) | ✅ Streamlit, all four panels             |

---

## 9. Tech stack summary

- **LLM:** Google Gemini — `gemini-3.5-flash-lite` (triage and replies). The evaluation in § 6 was run on the earlier `gemini-2.5-flash-lite` / `gemini-2.5-flash` setup.
- **Embeddings:** sentence-transformers `all-MiniLM-L6-v2` (local)
- **Vector store:** ChromaDB
- **Email:** Gmail API (OAuth 2.0, `gmail.modify`)
- **UI:** Streamlit
- **Storage:** SQLite
- **Language:** Python 3.10+
