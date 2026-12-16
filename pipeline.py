"""
pipeline.py — BeastLife support pipeline (the "brain").

This is Colab Cells 3-10 lifted into one importable module, with two upgrades
baked in: the escalation safety-net fixes (legal + evidence) and a retry that
also rides out 503/UNAVAILABLE server blips.

First-time use builds the vector store from the KB PDF (takes ~20-30s while the
embedding model downloads). After that it's fast.

Set your Gemini key once in the terminal before running:
    export GEMINI_API_KEY="AIza...your key..."
(Windows PowerShell:  setx GEMINI_API_KEY "AIza...")
"""

import os, re, json, threading, time
from google import genai
from google.genai import types

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
KB_PDF = "BeastLife_Knowledge_Base.pdf"

CLASSIFY_MODEL = "gemini-3.5-flash-lite"   # fast + cheap triage
REPLY_MODEL    = "gemini-3.5-flash-lite"        # richer drafts

CATEGORIES = ["legal", "product_issue", "delivery_issue", "return_refund",
              "billing", "general_enquiry", "feedback_praise", "spam"]
SENTIMENTS = ["angry", "frustrated", "sad_distressed", "neutral", "happy_positive"]
INTENTS    = ["wants_immediate_resolution", "seeking_information",
              "threatening_escalation", "repeat_contact", "vip"]

# Tried in order when the main model is rate-limited, overloaded or retired.
# Free-tier quotas are per model, so a fallback often works when the first fails.
FALLBACK_MODELS = ["gemini-3.1-flash-lite", "gemini-2.5-flash-lite"]

# The Gemini client reads GEMINI_API_KEY from the environment automatically.
# v1beta is needed for system instructions on the 2.5 fallback; timeout is in ms.
client = genai.Client(
    http_options=types.HttpOptions(api_version="v1beta", timeout=30_000))


# ----------------------------------------------------------------------------
# LLM CALL  (single choke point; falls back across models, then retries)
# ----------------------------------------------------------------------------
RETRYABLE = ["429", "RESOURCE_EXHAUSTED", "500", "503", "UNAVAILABLE",
             "504", "DEADLINE_EXCEEDED", "404", "NOT_FOUND", "timed out", "timeout"]


def call_llm(system, user, model, max_tokens=1024, rounds=2):
    models = [model] + [m for m in FALLBACK_MODELS if m != model]
    errors = {}
    for attempt in range(rounds):
        if attempt:
            time.sleep(5)
        for m in models:
            try:
                resp = client.models.generate_content(
                    model=m,
                    contents=user,
                    config=types.GenerateContentConfig(
                        system_instruction=system,
                        max_output_tokens=max_tokens,
                        temperature=0.2,
                    ),
                )
                return resp.text or ""
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                if not any(k.lower() in msg.lower() for k in RETRYABLE):
                    raise
                errors[m] = getattr(e, "message", None) or msg
                print(f"{m} failed ({msg[:300]})")
    detail = "; ".join(f"{m}: {str(err)[:200]}" for m, err in errors.items())
    raise RuntimeError(f"All Gemini models are unavailable. {detail}")


# ----------------------------------------------------------------------------
# KB -> CHUNKS  (Cell 4)
# ----------------------------------------------------------------------------
def guess_category(text):
    t = text.lower()
    if any(w in t for w in ["refund", "return", "rto", "exchange", "authorization"]): return "return_refund"
    if any(w in t for w in ["delivery", "deliver", "track", "courier", "shipped", "dispatch"]): return "delivery_issue"
    if any(w in t for w in ["payment", "upi", "emi", "coupon", "deducted", "invoice"]): return "billing"
    if any(w in t for w in ["lawsuit", "fssai", "legal", "gdpr", "chargeback"]): return "legal"
    if any(w in t for w in ["lump", "bloat", "smell", "taste", "texture", "expired", "damaged", "authentication"]): return "product_issue"
    return "general_enquiry"


def build_chunks(pdf_path=KB_PDF):
    from pypdf import PdfReader
    raw = "\n".join((p.extract_text() or "") for p in PdfReader(pdf_path).pages)
    raw = re.sub(r"[ \t]+", " ", raw)
    blocks = [b.strip() for b in re.split(r"\n\s*\n", raw) if b.strip()]
    chunks, buf = [], ""
    for b in blocks:
        if len(buf) + len(b) < 700:
            buf += " " + b
        else:
            if buf:
                chunks.append(buf.strip())
            buf = b
    if buf:
        chunks.append(buf.strip())
    return [{"id": f"kb_{i}", "text": c, "category": guess_category(c)}
            for i, c in enumerate(chunks)]


# ----------------------------------------------------------------------------
# EMBED + VECTOR STORE  (Cell 5) — built once, lazily
# ----------------------------------------------------------------------------
_embedder = None
_collection = None
_kb_lock = threading.Lock()   # several dashboard sessions can start at once


def init_kb(pdf_path=KB_PDF):
    """Build the embedding model + Chroma collection. Call once at startup."""
    global _embedder, _collection
    with _kb_lock:
        if _collection is not None:
            return
        from sentence_transformers import SentenceTransformer
        import chromadb

        print("Loading embedding model (first run downloads it)...")
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")

        kb = build_chunks(pdf_path)
        # Chroma's in-memory store outlives a Streamlit code/secrets reload, so
        # the collection may already exist: reuse it and overwrite its chunks.
        collection = chromadb.Client().get_or_create_collection("beastlife_kb")
        collection.upsert(
            ids=[c["id"] for c in kb],
            documents=[c["text"] for c in kb],
            embeddings=_embedder.encode([c["text"] for c in kb]).tolist(),
            metadatas=[{"category": c["category"]} for c in kb],
        )
        _collection = collection
        print(f"Vector store ready: {_collection.count()} chunks")


# ----------------------------------------------------------------------------
# RETRIEVAL  (Cell 6)
# ----------------------------------------------------------------------------
def retrieve(query, k=4, category=None):
    where = {"category": category} if category in CATEGORIES else None
    res = _collection.query(
        query_embeddings=_embedder.encode([query]).tolist(),
        n_results=k, where=where)
    docs = res["documents"][0] if res["documents"] else []
    if not docs and where:  # fall back to unfiltered if category filter empty
        res = _collection.query(
            query_embeddings=_embedder.encode([query]).tolist(), n_results=k)
        docs = res["documents"][0]
    return docs


# ----------------------------------------------------------------------------
# CLASSIFY  (Cell 7)
# ----------------------------------------------------------------------------
CLASSIFY_SYS = f"""You are a customer-support triage system for BeastLife, an Indian sports-nutrition brand.
Classify the customer email. Respond with ONLY a JSON object, no prose, no markdown fences.

Schema:
{{
  "category": [one or more of {CATEGORIES}],
  "sentiment": one of {SENTIMENTS},
  "intent_flags": [zero or more of {INTENTS}],
  "confidence": float 0.0-1.0 (your confidence in this classification),
  "evidence_provided": true if the customer mentions/attaches a video or photo, else false
}}"""


def classify_email(subject, body):
    user = f"Subject: {subject}\n\nBody: {body}"
    txt = call_llm(CLASSIFY_SYS, user, CLASSIFY_MODEL, max_tokens=400).strip()
    txt = re.sub(r"^```(json)?|```$", "", txt).strip()
    try:
        data = json.loads(txt)
    except json.JSONDecodeError:
        data = {}
    data.setdefault("category", ["general_enquiry"])
    if isinstance(data["category"], str):
        data["category"] = [data["category"]]
    data.setdefault("sentiment", "neutral")
    data.setdefault("intent_flags", [])
    data.setdefault("confidence", 0.5)
    data.setdefault("evidence_provided", False)
    return data


# ----------------------------------------------------------------------------
# ESCALATION RULES  (Cell 8) — with the legal + evidence safety nets
# ----------------------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.70
HEALTH_WORDS = ["itching", "rash", "red patch", "allergic", "reaction",
                "hospital", "sick", "vomit", "swelling"]
FAKE_DELIVERY_WORDS = ["fake delivery", "without visiting", "nobody came",
                       "no one came", "marked delivered"]
QUALITY_WORDS = ["damaged", "expired", "wrong", "missing", "leaked",
                 "broken seal", "tampered"]
LEGAL_WORDS = ["consumer court", "legal notice", "lawyer", "lawsuit", "sue you",
               "sue ", "chargeback", "fssai", "gdpr", "delete my data", "compensation"]
EVIDENCE_WORDS = ["video", "photo", "unboxing", "attached", "picture", "image"]


def decide(cls, body, is_vip=False, contact_index=1, mode="approve_first"):
    """Return (action, [reasons]) where action is one of:
       escalate | request_evidence | approve_first | auto_send | no_reply."""
    cats, sent, conf = cls["category"], cls["sentiment"], cls["confidence"]
    t = body.lower()
    reasons = []

    if "spam" in cats:
        return "no_reply", ["classified as spam"]
    if "legal" in cats:
        reasons.append("legal category")
    if any(w in t for w in LEGAL_WORDS):
        reasons.append("legal language detected (keyword override)")
    if any(w in t for w in HEALTH_WORDS):
        reasons.append("possible health/safety symptom")
    if any(w in t for w in FAKE_DELIVERY_WORDS):
        reasons.append("fake delivery (priority)")
    if is_vip or "vip" in cls["intent_flags"]:
        reasons.append("VIP / high-value customer")
    if sent == "angry" and contact_index >= 3:
        reasons.append("angry AND 3rd+ contact in thread")
    if conf < CONFIDENCE_THRESHOLD:
        reasons.append(f"low confidence ({conf:.2f})")
    if reasons:
        return "escalate", reasons

    if any(w in t for w in QUALITY_WORDS):
        has_evidence = cls.get("evidence_provided", False) or any(w in t for w in EVIDENCE_WORDS)
        if has_evidence:
            return "escalate", ["quality complaint WITH evidence — route to returns"]
        return "request_evidence", ["quality complaint without photo/video evidence"]

    return ("auto_send" if mode == "auto_send" else "approve_first"), ["no escalation rule triggered"]


# ----------------------------------------------------------------------------
# REPLY GENERATION  (Cell 9)
# ----------------------------------------------------------------------------
TONE = {
    "angry": "firm, empathetic, solution-first; acknowledge frustration directly",
    "frustrated": "acknowledge the delay/issue and offer a clear resolution",
    "sad_distressed": "warm, caring, human; prioritise their wellbeing",
    "neutral": "professional and concise",
    "happy_positive": "friendly and brand-forward",
}

REPLY_SYS = """You are a BeastLife customer-support agent. Write a reply to the customer email.
Rules:
- Ground your answer ONLY in the provided KB context. If the context does not cover it, say a human will follow up; do not invent policies.
- Never give medical advice; for health symptoms, advise consulting a healthcare professional.
- Keep it concise and end politely. Do not mention the KB or that you are an AI."""


def generate_reply(subject, body, cls):
    primary = cls["category"][0]
    context = "\n---\n".join(retrieve(f"{subject} {body}", k=4, category=primary))
    user = (f"Tone to use: {TONE.get(cls['sentiment'], 'professional')}\n\n"
            f"KB CONTEXT:\n{context}\n\n"
            f"CUSTOMER EMAIL:\nSubject: {subject}\nBody: {body}\n\n"
            f"Write the reply:")
    return call_llm(REPLY_SYS, user, REPLY_MODEL, max_tokens=600).strip()


# ----------------------------------------------------------------------------
# ORCHESTRATOR  (Cell 10)
# ----------------------------------------------------------------------------
def process_email(subject, body, is_vip=False, contact_index=1, mode="approve_first"):
    cls = classify_email(subject, body)
    action, reasons = decide(cls, body, is_vip, contact_index, mode)
    draft = None
    if action != "no_reply":
        draft = generate_reply(subject, body, cls)
    return {"classification": cls, "action": action,
            "reasons": reasons, "draft_reply": draft}


# ----------------------------------------------------------------------------
# Quick self-test:  python pipeline.py
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    init_kb()
    r = process_email(
        "Itching and red patches after performance protein",
        "I tried Performance Protein and got itching and red patches on my hands. I'm scared.")
    print("\nACTION:", r["action"], "| REASONS:", r["reasons"])
    print("\nDRAFT:\n", r["draft_reply"])
