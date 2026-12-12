from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from datetime import datetime, timezone
import requests
import sqlite3
import json

app = FastAPI(title="CampusFlow AI", version="0.5.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

DB = "campusflow.db"
OLLAMA_URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5:1.5b"
ALLOWED_CATEGORIES = {
    "Infrastructure", "IT Support", "Hostel", "Academic", "Transport"
}


def now():
    return datetime.now(timezone.utc).isoformat()


def connect():
    conn = sqlite3.connect(DB)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_db():
    with connect() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            requester TEXT NOT NULL DEFAULT 'Campus user',
            description TEXT NOT NULL,
            category TEXT,
            priority TEXT,
            department TEXT,
            next_action TEXT,
            analysis TEXT,
            status TEXT DEFAULT 'Awaiting approval',
            decision TEXT DEFAULT 'Pending',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
        """)

        # Safe migrations for databases created by earlier prototype versions.
        columns = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(requests)").fetchall()
        }
        if "requester" not in columns:
            conn.execute(
                "ALTER TABLE requests ADD COLUMN requester TEXT NOT NULL DEFAULT 'Campus user'"
            )

        conn.execute("""
        CREATE TABLE IF NOT EXISTS activity_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id INTEGER NOT NULL,
            event TEXT NOT NULL,
            details TEXT,
            created_at TEXT NOT NULL,
            FOREIGN KEY(request_id) REFERENCES requests(id)
        )
        """)


initialize_db()


class CampusRequest(BaseModel):
    request: str = Field(min_length=5, max_length=2000)
    requester: str = Field(default="Campus user", min_length=1, max_length=100)
    category: str = Field(min_length=2, max_length=50)


class ApprovalDecision(BaseModel):
    decision: str


def log_event(conn, request_id, event, details):
    conn.execute(
        """INSERT INTO activity_logs
        (request_id, event, details, created_at)
        VALUES (?, ?, ?, ?)""",
        (request_id, event, details, now())
    )


@app.get("/")
def home():
    return {
        "message": "CampusFlow AI backend is running",
        "version": "0.5.0",
        "model": MODEL
    }


@app.get("/api/health")
def health():
    try:
        response = requests.get("http://127.0.0.1:11434/api/tags", timeout=5)
        response.raise_for_status()
        models = [item.get("name") for item in response.json().get("models", [])]
        return {"api": "online", "ollama": "online", "models": models}
    except requests.RequestException:
        return {"api": "online", "ollama": "offline", "models": []}


@app.post("/api/analyze")
def analyze_request(data: CampusRequest):
    selected_category = data.category.strip()
    if selected_category not in ALLOWED_CATEGORIES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid category. Choose one of: {', '.join(sorted(ALLOWED_CATEGORIES))}."
        )

    requester = data.requester.strip() or "Campus user"
    prompt = f"""
You are CampusFlow AI, a careful campus operations assistant.
The user-selected category is: {selected_category}.
Do not change or reinterpret that category. It is authoritative.

Analyze this campus request:
{data.request}

Choose a realistic responsible department, recommended next action,
and concise explanation. Assess priority using these rules:
- Low: minor inconvenience with no meaningful disruption.
- Medium: routine issue affecting one person or a small group, with no urgent deadline.
- High: significant disruption to a class, event, facility, or multiple users, especially with a near-term deadline.
- Urgent: immediate danger, serious safety/security risk, active property damage,
  or a critical outage that prevents essential campus operations.
- A broken projector before tomorrow's presentation is normally High, not Urgent.
- Do not use Urgent merely because the user says "urgent" or has a deadline.

Never claim that a real-world action has been completed. The recommendation is
only a proposal awaiting human approval.

Return only valid JSON with exactly these keys:
{{
  "priority": "Low, Medium, High, or Urgent",
  "department": "department",
  "next_action": "recommended action",
  "analysis": "brief explanation"
}}
"""

    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "format": "json",
                "stream": False,
                "options": {"temperature": 0.1}
            },
            timeout=180
        )
        response.raise_for_status()
        result = json.loads(response.json()["response"])

        required = ["priority", "department", "next_action", "analysis"]
        if not all(
            isinstance(result.get(key), str) and result[key].strip()
            for key in required
        ):
            raise ValueError("Incomplete AI response")

        priority = result["priority"].strip().title()
        if priority not in {"Low", "Medium", "High", "Urgent"}:
            priority = "Medium"

        department = result["department"].strip()
        next_action = result["next_action"].strip()
        analysis = result["analysis"].strip()

        with connect() as conn:
            cursor = conn.execute("""
                INSERT INTO requests
                (requester, description, category, priority, department,
                 next_action, analysis, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                requester,
                data.request.strip(),
                selected_category,  # Save the exact category selected in the UI.
                priority,
                department,
                next_action,
                analysis,
                now(),
                now()
            ))

            request_id = cursor.lastrowid
            log_event(conn, request_id, "REQUEST_RECEIVED",
                      f"Request submitted by {requester}; category: {selected_category}.")
            log_event(conn, request_id, "AI_ANALYSIS_COMPLETED",
                      f"Local Ollama analysis completed. Priority: {priority}; department: {department}.")
            log_event(conn, request_id, "HUMAN_APPROVAL_REQUIRED",
                      "Recommendation saved. Waiting for a human reviewer.")

        return {
            "success": True,
            "id": request_id,
            "requester": requester,
            "category": selected_category,
            "priority": priority,
            "department": department,
            "next_action": next_action,
            "analysis": analysis,
            "status": "Awaiting approval",
            "decision": "Pending"
        }

    except requests.RequestException as exc:
        raise HTTPException(status_code=503, detail=f"Ollama connection failed: {exc}")
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(status_code=502, detail=f"Invalid AI response: {exc}")


@app.get("/api/requests")
def get_requests():
    with connect() as conn:
        rows = conn.execute("SELECT * FROM requests ORDER BY id DESC").fetchall()
        return [dict(row) for row in rows]


@app.get("/api/requests/{request_id}/logs")
def get_logs(request_id: int):
    with connect() as conn:
        exists = conn.execute(
            "SELECT id FROM requests WHERE id = ?", (request_id,)
        ).fetchone()
        if not exists:
            raise HTTPException(status_code=404, detail="Request not found.")
        rows = conn.execute(
            "SELECT * FROM activity_logs WHERE request_id = ? ORDER BY id",
            (request_id,)
        ).fetchall()
        return [dict(row) for row in rows]


@app.post("/api/requests/{request_id}/decision")
def make_decision(request_id: int, data: ApprovalDecision):
    decision = data.decision.strip().lower()
    if decision not in ["approved", "rejected"]:
        raise HTTPException(status_code=400, detail="Decision must be approved or rejected.")

    status = "Approved for action" if decision == "approved" else "Rejected"
    with connect() as conn:
        existing = conn.execute(
            "SELECT id, decision FROM requests WHERE id = ?", (request_id,)
        ).fetchone()
        if not existing:
            raise HTTPException(status_code=404, detail="Request not found.")
        if existing["decision"] != "Pending":
            raise HTTPException(
                status_code=409,
                detail="A decision has already been recorded for this request."
            )

        conn.execute(
            "UPDATE requests SET decision = ?, status = ?, updated_at = ? WHERE id = ?",
            (decision.title(), status, now(), request_id)
        )
        log_event(conn, request_id, "HUMAN_" + decision.upper(),
                  f"Human reviewer recorded the decision: {decision.title()}.")

    return {"success": True, "id": request_id, "decision": decision.title(), "status": status}
