import sqlite3
import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional

logger = logging.getLogger(__name__)

DB_PATH = Path(__file__).resolve().parent.parent / "history.db"

def init_db():
    """Initializes the SQLite database schema if it doesn't exist."""
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS reports (
            id TEXT PRIMARY KEY,
            date TEXT NOT NULL,
            file_name TEXT NOT NULL,
            file_path TEXT NOT NULL,
            pdf_type TEXT NOT NULL,
            patient_name TEXT,
            age INTEGER,
            gender TEXT,
            hospital TEXT,
            doctor TEXT,
            summary TEXT,
            status TEXT NOT NULL,
            lab_results TEXT,
            doctor_notes TEXT,
            ai_summary TEXT,
            diet_recommendations TEXT,
            pdf_path TEXT,
            translations TEXT
        )
    """)
    conn.commit()
    conn.close()
    logger.info("Database initialized at %s", DB_PATH)

def save_report(report_data: Dict[str, Any]):
    """Saves or updates a processed report in the database."""
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    
    cursor.execute("""
        INSERT OR REPLACE INTO reports (
            id, date, file_name, file_path, pdf_type, patient_name, age, gender,
            hospital, doctor, summary, status, lab_results, doctor_notes,
            ai_summary, diet_recommendations, pdf_path, translations
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        report_data["id"],
        report_data["date"],
        report_data["file_name"],
        report_data["file_path"],
        report_data["pdf_type"],
        report_data.get("patient_name"),
        report_data.get("age"),
        report_data.get("gender"),
        report_data.get("hospital"),
        report_data.get("doctor"),
        report_data.get("summary"),
        report_data["status"],
        json.dumps(report_data.get("lab_results", [])),
        report_data.get("doctor_notes", ""),
        json.dumps(report_data.get("ai_summary", [])),
        json.dumps(report_data.get("diet_recommendations", {})),
        report_data.get("pdf_path"),
        json.dumps(report_data.get("translations", {}))
    ))
    conn.commit()
    conn.close()
    logger.info("Report %s saved to database.", report_data["id"])

def _serialize_report_row(row_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Helper to sanitize and map database row dictionary to match ReportSummaryResponse schema."""
    data = dict(row_dict)
    
    # 1. Populate required string fields with fallback values if None
    data["patient_name"] = data.get("patient_name") or "Patient Profile"
    data["hospital"] = data.get("hospital") or "Attending Diagnostics"
    data["doctor"] = data.get("doctor") or "Clinical Consultant"
    data["summary"] = data.get("summary") or "No summary available."
    data["doctor_notes"] = data.get("doctor_notes") or "No primary clinician notes available for this report."
    
    # 2. Populate report_type (missing in SQLite schema) based on pdf_type
    data["report_type"] = data.get("report_type") or ("Biochemistry Panel" if data.get("pdf_type") != "text_file" else "Text Report Log")
    
    # 3. Parse and sanitize lab_results
    raw_labs = []
    if data.get("lab_results"):
        try:
            raw_labs = json.loads(data["lab_results"])
        except Exception:
            raw_labs = []
    if not isinstance(raw_labs, list):
        raw_labs = []
        
    clean_labs = []
    for item in raw_labs:
        if not isinstance(item, dict):
            continue
        clean_labs.append({
            "test": item.get("test") or item.get("test_name") or "Unknown Test",
            "value": str(item.get("value") if item.get("value") is not None else ""),
            "unit": item.get("unit") or "",
            "reference": item.get("reference") or item.get("reference_range") or "N/A",
            "status": item.get("status") or "Normal"
        })
    data["lab_results"] = clean_labs

    # 4. Parse and sanitize diet_recommendations
    diet = {}
    if data.get("diet_recommendations"):
        try:
            diet = json.loads(data["diet_recommendations"])
        except Exception:
            diet = {}
    if not isinstance(diet, dict):
        diet = {}
    data["diet_recommendations"] = {
        "include": diet.get("include") or [],
        "avoid": diet.get("avoid") or [
            "Simple carbohydrates, processed sugars, and carbonated beverages.",
            "Deep-fried foods, saturated fats, and high-sodium items."
        ],
        "hydration": diet.get("hydration") or "Drink 2.5 to 3.0 liters of fresh water daily to support metabolic clearance and hydration status."
    }

    # 5. Parse other lists/dicts
    data["ai_summary"] = json.loads(data["ai_summary"]) if data.get("ai_summary") else []
    data["translations"] = json.loads(data["translations"]) if data.get("translations") else {}
    
    return data

def get_report(report_id: str) -> Optional[Dict[str, Any]]:
    """Retrieves a report by its ID."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM reports WHERE id = ?", (report_id,))
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return None
        
    return _serialize_report_row(dict(row))

def get_all_reports() -> List[Dict[str, Any]]:
    """Retrieves all reports sorted by date descending."""
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM reports ORDER BY date DESC")
    rows = cursor.fetchall()
    conn.close()
    
    results = []
    for row in rows:
        results.append(_serialize_report_row(dict(row)))
    return results

def delete_report(report_id: str) -> bool:
    """Deletes a report by its ID."""
    conn = sqlite3.connect(str(DB_PATH))
    cursor = conn.cursor()
    cursor.execute("DELETE FROM reports WHERE id = ?", (report_id,))
    deleted = cursor.rowcount > 0
    conn.commit()
    conn.close()
    if deleted:
        logger.info("Report %s deleted from database.", report_id)
    return deleted

# Initialize database on module import
init_db()
