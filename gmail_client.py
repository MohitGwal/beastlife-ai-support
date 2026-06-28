"""
gmail_client.py — Gmail integration for the BeastLife support app.

Read-only access to mail + the ability to add/manage LABELS (so we can mark
messages as processed). It never sends email.

First run opens a browser window asking you to authorise. After you approve,
a token.json is saved so you won't be asked again (until it expires).

Functions used by the dashboard:
    get_service()            -> authenticated Gmail service
    fetch_unprocessed(n)     -> list of {id, subject, body, from}
    mark_processed(id)       -> adds the 'AI-Processed' label so it's skipped next time
"""

import os
import base64
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

# gmail.modify lets us READ messages and ADD LABELS. It does NOT include sending.
SCOPES = ["https://www.googleapis.com/auth/gmail.modify"]

CRED_FILE  = "credentials.json"
TOKEN_FILE = "token.json"
PROCESSED_LABEL = "AI-Processed"


# ----------------------------------------------------------------------------
# AUTH
# ----------------------------------------------------------------------------
def get_service():
    """Return an authenticated Gmail service, running the OAuth flow if needed."""
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_secrets_file(CRED_FILE, SCOPES)
            creds = flow.run_local_server(port=0)  # opens browser for consent
        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())
    return build("gmail", "v1", credentials=creds)


# ----------------------------------------------------------------------------
# LABEL HELPERS
# ----------------------------------------------------------------------------
def _get_label_id(service, name=PROCESSED_LABEL):
    """Find the label id, creating the label if it doesn't exist yet."""
    labels = service.users().labels().list(userId="me").execute().get("labels", [])
    for lab in labels:
        if lab["name"] == name:
            return lab["id"]
    created = service.users().labels().create(
        userId="me",
        body={"name": name,
              "labelListVisibility": "labelShow",
              "messageListVisibility": "show"},
    ).execute()
    return created["id"]


def mark_processed(service, msg_id):
    """Tag a message so it is never processed again (idempotency)."""
    label_id = _get_label_id(service)
    service.users().messages().modify(
        userId="me", id=msg_id, body={"addLabelIds": [label_id]}
    ).execute()


# ----------------------------------------------------------------------------
# BODY PARSING
# ----------------------------------------------------------------------------
def _decode(data):
    return base64.urlsafe_b64decode(data.encode("ASCII")).decode("utf-8", "ignore")


def _extract_body(payload):
    """Walk the MIME tree and return the plain-text body."""
    # multipart: recurse into parts, prefer text/plain
    if "parts" in payload:
        for part in payload["parts"]:
            if part.get("mimeType") == "text/plain" and part["body"].get("data"):
                return _decode(part["body"]["data"])
        # no direct text/plain — recurse one level deeper
        for part in payload["parts"]:
            body = _extract_body(part)
            if body:
                return body
    # single part
    if payload.get("body", {}).get("data"):
        return _decode(payload["body"]["data"])
    return ""


# ----------------------------------------------------------------------------
# FETCH
# ----------------------------------------------------------------------------
def fetch_unprocessed(service, max_results=5):
    """Return recent inbox messages that have NOT been processed yet."""
    query = f"in:inbox -label:{PROCESSED_LABEL}"
    resp = service.users().messages().list(
        userId="me", q=query, maxResults=max_results).execute()
    out = []
    for m in resp.get("messages", []):
        full = service.users().messages().get(
            userId="me", id=m["id"], format="full").execute()
        headers = {h["name"].lower(): h["value"]
                   for h in full["payload"].get("headers", [])}
        body = _extract_body(full["payload"]) or full.get("snippet", "")
        out.append({
            "id": m["id"],
            "subject": headers.get("subject", "(no subject)"),
            "from": headers.get("from", ""),
            "body": body.strip(),
        })
    return out


# ----------------------------------------------------------------------------
# Quick self-test:  python gmail_client.py
# ----------------------------------------------------------------------------
if __name__ == "__main__":
    svc = get_service()
    print("Authenticated OK. Fetching up to 3 unprocessed emails...\n")
    for e in fetch_unprocessed(svc, max_results=3):
        print(f"FROM: {e['from']}")
        print(f"SUBJECT: {e['subject']}")
        print(f"BODY: {e['body'][:200]}...")
        print("-" * 50)
