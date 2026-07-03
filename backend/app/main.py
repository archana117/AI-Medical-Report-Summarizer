import os
import sys

# Ensure GEMINI_API_KEY has a value at startup to prevent google-genai Client from crashing on import
if not os.environ.get("GEMINI_API_KEY"):
    os.environ["GEMINI_API_KEY"] = "DUMMY_KEY_TO_PREVENT_STARTUP_CRASH"

import uuid
import shutil
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Any, Optional

# Set up python path so that sibling packages can be resolved without issues
ROOT_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(ROOT_DIR))
sys.path.append(str(ROOT_DIR / "text_processing"))
sys.path.append(str(ROOT_DIR / "ai_summary"))
sys.path.append(str(ROOT_DIR / "translation/Translation_Module"))
sys.path.append(str(ROOT_DIR / "pdf_generator"))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

# Import database service
from backend.app.services.db_service import save_report, get_report, get_all_reports, delete_report

# Import pipeline components
from pdf_processing.report_loader import load_and_classify, validate_file_size
from pdf_processing.pdf_parser import extract_text as extract_text_from_pdf
from text_processing.regex_filters import apply_regex
from text_processing.clean_text import fix_ocr_errors
from text_processing.formatter import format_text
from medical_information_extraction.patient_details import extract_patient_details
from medical_information_extraction.lab_values import extract_lab_values
from medical_information_extraction.doctor_notes import extract_doctor_notes
from medical_information_extraction.abnormal_values import build_final_json

# Import AI Summary components
from ai_summary.prompt import build_prompt
from ai_summary.llm_orchestrator import get_llm_summary
from ai_summary.summarizer import create_summary

# Import Translation components
from translation.translator import translate as translate_text, translate_report_data

# Import PDF generator
from reports.pdf_generator import generate_pdf

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("medical_report_backend")

# Initialize FastAPI
app = FastAPI(
    title="AI Medical Report Summarizer API",
    description="Backend service for processing, OCR, analyzing, summarizing, and translating medical reports.",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for local streamlit integration
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------- PYDANTIC SCHEMAS -----------------

class HealthResponse(BaseModel):
    status: str = "healthy"
    timestamp: str

class UploadResponse(BaseModel):
    report_id: str
    file_name: str
    file_path: str
    pdf_type: str
    success: bool
    message: str

class ProcessRequest(BaseModel):
    report_id: str
    file_path: str
    pdf_type: str

class TranslateRequest(BaseModel):
    report_id: str
    language: str

class LabResultItem(BaseModel):
    test: str
    value: str
    unit: str
    reference: str
    status: str

class DietRecommendations(BaseModel):
    include: List[str]
    avoid: List[str]
    hydration: str

class TranslateResponse(BaseModel):
    success: bool
    language: str
    translated_text: str
    translated_bullets: List[str]
    translated_doctor_notes: Optional[str] = ""
    translated_diet_recommendations: Optional[DietRecommendations] = None

class ReportSummaryResponse(BaseModel):
    id: str
    date: str
    patient_name: str
    age: Optional[int] = None
    gender: Optional[str] = None
    report_type: str
    hospital: str
    doctor: str
    summary: str
    status: str
    lab_results: List[LabResultItem]
    doctor_notes: str
    ai_summary: List[str]
    diet_recommendations: DietRecommendations

class GeneratePDFRequest(BaseModel):
    report_id: str

# Helper to save files other than PDF
def save_generic_file(file: UploadFile, upload_dir: Path) -> Path:
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file.filename).name
    unique_name = f"{uuid.uuid4().hex}_{safe_name}"
    destination = upload_dir / unique_name
    with open(destination, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)
    return destination

# ----------------- ROUTES -----------------

@app.get("/health", response_model=HealthResponse)
def get_health():
    """Simple API health check endpoint."""
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat()
    }

@app.post("/upload", response_model=UploadResponse)
async def upload_file(file: UploadFile = File(...)):
    """
    Step 1: Upload a report (PDF, image, or TXT file).
    Saves the file to disk and runs document type classification.
    """
    logger.info("Received file upload: name=%s, content_type=%s", file.filename, file.content_type)
    
    # 1. Validation check
    if not file.filename:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="No file uploaded.")
    
    suffix = Path(file.filename).suffix.lower()
    allowed_suffixes = [".pdf", ".png", ".jpg", ".jpeg", ".txt"]
    if suffix not in allowed_suffixes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file format '{suffix}'. Allowed formats: PDF, PNG, JPG, JPEG, TXT"
        )
        
    # Generate Report ID early
    report_id = f"rep_{uuid.uuid4().hex[:12]}"
    upload_dir = ROOT_DIR / "uploads"
    
    try:
        if suffix == ".pdf":
            # Delegate to standard PDF Processing loader
            # SpooledTemporaryFile requires read / seek helper
            class FileLikeWrapper:
                def __init__(self, upload_file):
                    self.upload_file = upload_file
                def read(self, size=-1):
                    return self.upload_file.file.read(size)
                def seek(self, offset, whence=0):
                    self.upload_file.file.seek(offset, whence)
            
            # Read first to get size
            file.file.seek(0, 2)
            size_bytes = file.file.tell()
            file.file.seek(0)
            
            # Classify PDF type
            wrapper = FileLikeWrapper(file)
            classify_res = load_and_classify(wrapper, file.filename, size_bytes)
            
            file_path = str(classify_res["file_path"])
            pdf_type = classify_res["pdf_type"] # "text" or "scanned"
        else:
            # Handle images or plain text files
            # Read first to validate size
            file.file.seek(0, 2)
            size_bytes = file.file.tell()
            file.file.seek(0)
            
            # Size validation (25MB max size)
            if size_bytes > 25 * 1024 * 1024:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="File size exceeds maximum limit of 25MB.")
            if size_bytes == 0:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
                
            saved_path = save_generic_file(file, upload_dir)
            file_path = str(saved_path)
            pdf_type = "image" if suffix in [".png", ".jpg", ".jpeg"] else "text_file"
            
        logger.info("File saved successfully. ID: %s, Type: %s, Path: %s", report_id, pdf_type, file_path)
        
        return {
            "report_id": report_id,
            "file_name": file.filename,
            "file_path": file_path,
            "pdf_type": pdf_type,
            "success": True,
            "message": "File uploaded and classified successfully."
        }
        
    except Exception as e:
        logger.exception("Error occurred during file upload: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Upload failed: {str(e)}"
        )


def generate_nutritional_guidance(lab_results: List[Dict[str, Any]], llm_suggestions: List[str]) -> Dict[str, List[str]]:
    """Generates clinically sound diet recommendations (foods to eat, foods to avoid, hydration) dynamically based on lab values."""
    include_foods = list(llm_suggestions) if llm_suggestions else []
    avoid_foods = []
    
    has_diabetes_high = False
    has_cholesterol_high = False
    has_anemia_low = False
    has_vitd_low = False
    has_uric_high = False
    has_kidney_high = False
    
    for r in lab_results:
        # Standardize key access from both extraction schema (test_name) and response schema (test)
        test = (r.get("test") or r.get("test_name") or "").lower()
        status = r.get("status", "").lower()
        
        if any(w in test for w in ["glucose", "sugar", "hba1c", "diabetic", "insulin"]):
            if status == "high":
                has_diabetes_high = True
        elif any(w in test for w in ["cholesterol", "triglyceride", "ldl", "lipid"]):
            if status == "high":
                has_cholesterol_high = True
        elif any(w in test for w in ["hemoglobin", "iron", "ferritin", "hb"]):
            if status == "low":
                has_anemia_low = True
        elif "vitamin d" in test or "vit d" in test:
            if status == "low":
                has_vitd_low = True
        elif "uric" in test:
            if status == "high":
                has_uric_high = True
        elif any(w in test for w in ["creatinine", "bun", "urea"]):
            if status == "high":
                has_kidney_high = True
                
    # Build recommendations
    if has_diabetes_high:
        include_foods.append("Foods with low glycemic index (green leafy vegetables, whole oats, legumes, lean protein).")
        avoid_foods.append("Refined sugars, processed sweets, white bread, carbonated soda, and high-glycemic fruits.")
    if has_cholesterol_high:
        include_foods.append("Omega-3 fatty acid sources (walnuts, chia seeds, flaxseeds, salmon) and soluble fibers (apples, beans).")
        avoid_foods.append("Saturated fats, deep-fried food, trans fats, butter, palm oil, and processed meats.")
    if has_anemia_low:
        include_foods.append("Iron-rich items (spinach, lentils, lean red meat) paired with Vitamin C (citrus fruits, bell peppers) to boost absorption.")
        avoid_foods.append("Coffee, tea, or high-calcium dairy taken immediately during or after meals, as they inhibit iron absorption.")
    if has_vitd_low:
        include_foods.append("Vitamin D fortified milk, egg yolks, mushrooms, and moderate sunlight exposure.")
        avoid_foods.append("Highly refined foods and carbonated drinks that can interfere with calcium and vitamin D synthesis.")
    if has_uric_high:
        include_foods.append("Low-fat dairy products, cherries, and high-water content vegetables.")
        avoid_foods.append("Red meat, shellfish, high-fructose corn syrup, and alcoholic beverages.")
    if has_kidney_high:
        include_foods.append("Low-sodium and controlled-protein vegetables (e.g. cauliflower, blueberries, red grapes).")
        avoid_foods.append("Excessive salt/sodium, high-potassium foods (bananas, avocados), and high-phosphorus dairy.")

    # Fallback defaults if no abnormal flags were detected
    if not include_foods:
        include_foods = [
            "A balanced diet rich in whole foods, fresh vegetables, lean proteins, and complex carbohydrates.",
            "Fiber-rich foods to support digestion and metabolic health."
        ]
    if not avoid_foods:
        avoid_foods = [
            "Processed foods containing hydrogenated oils and high-fructose corn syrup.",
            "Excessive sodium (salty snacks) and deep-fried dishes."
        ]
        
    # De-duplicate lists
    include_foods = list(dict.fromkeys(include_foods))
    avoid_foods = list(dict.fromkeys(avoid_foods))
    
    return {
        "include": include_foods,
        "avoid": avoid_foods,
        "hydration": "Drink 2.5 to 3.0 liters of fresh water daily to support metabolic clearance and hydration status."
    }

@app.post("/process", response_model=ReportSummaryResponse)
async def process_report(request: ProcessRequest):
    """
    Step 2: Run the full processing pipeline on the uploaded file.
    Extracts text, cleans, extracts structured fields, calls LLM summarizer,
    compiles a PDF report, and stores everything in database.
    """
    logger.info("Processing report ID=%s, Path=%s, Type=%s", request.report_id, request.file_path, request.pdf_type)
    
    file_path = Path(request.file_path)
    if not file_path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report file was not found on disk at {file_path}"
        )
        
    try:
        # 1. Text Extraction
        extracted_text = ""
        if request.pdf_type == "text":
            logger.info("Extracting text from text-based PDF...")
            extracted_text = extract_text_from_pdf(file_path)
            
        elif request.pdf_type == "scanned":
            logger.info("Extracting text from scanned PDF via OCR pipeline...")
            from pdf_processing.pdf_converter import convert_pdf_to_images, cleanup_temp_images
            
            image_paths = convert_pdf_to_images(file_path)
            ocr_texts = []
            
            try:
                for img_path in image_paths:
                    # Preprocess and enhance image
                    from ocr.image_enhancement import full_enhancement_pipeline
                    enhanced_img = full_enhancement_pipeline(img_path)
                    
                    # Call EasyOCR first
                    try:
                        from ocr.easyocr_engine import extract_text_from_processed_image
                        ocr_res = extract_text_from_processed_image(enhanced_img)
                        text = ocr_res.get("text", "")
                        if text.strip():
                            ocr_texts.append(text)
                            continue
                    except Exception as eo_err:
                        logger.warning("EasyOCR failed, trying Tesseract: %s", eo_err)
                        
                    # Call Tesseract fallback
                    try:
                        from ocr.tesseract_engine import extract_text_via_tesseract
                        ocr_res = extract_text_via_tesseract(enhanced_img)
                        text = ocr_res.get("text", "")
                        if text.strip():
                            ocr_texts.append(text)
                    except Exception as tes_err:
                        logger.error("Tesseract OCR fallback also failed: %s", tes_err)
                        
                extracted_text = "\n\n".join(ocr_texts)
            finally:
                cleanup_temp_images(image_paths)
                
        elif request.pdf_type == "image":
            logger.info("Running OCR on image file...")
            from ocr.image_enhancement import full_enhancement_pipeline
            enhanced_img = full_enhancement_pipeline(file_path)
            
            # EasyOCR
            try:
                from ocr.easyocr_engine import extract_text_from_processed_image
                ocr_res = extract_text_from_processed_image(enhanced_img)
                extracted_text = ocr_res.get("text", "")
            except Exception as eo_err:
                logger.warning("EasyOCR failed for image, trying Tesseract: %s", eo_err)
                
            # Tesseract fallback
            if not extracted_text.strip():
                try:
                    from ocr.tesseract_engine import extract_text_via_tesseract
                    ocr_res = extract_text_via_tesseract(enhanced_img)
                    extracted_text = ocr_res.get("text", "")
                except Exception as tes_err:
                    logger.error("Tesseract failed for image: %s", tes_err)
                    
        elif request.pdf_type == "text_file":
            logger.info("Reading plain text file...")
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                extracted_text = f.read()
                
        if not extracted_text.strip():
            raise ValueError("No text could be extracted or recognized from the document.")
            
        logger.info("Extracted %d characters of raw text. Starting text cleaning...", len(extracted_text))
        
        # 2. Text Cleaning / Formatting
        cleaned_text = apply_regex(extracted_text)
        cleaned_text = fix_ocr_errors(cleaned_text)
        cleaned_text = format_text(cleaned_text)
        
        # 3. Medical Information Extraction
        logger.info("Extracting structured medical information...")
        patient_data = extract_patient_details(cleaned_text)
        lab_values = extract_lab_values(cleaned_text)
        doc_notes = extract_doctor_notes(cleaned_text)
        
        # Build standard medical extraction JSON
        medical_data = build_final_json(patient_data, lab_values, doc_notes)
        
        # Enrich and structure medical_data to match exactly what ai_summary/summarizer.py expects
        # 3a. doctor_notes formatting: map List[str] to Dict
        medical_data["doctor_notes"] = {
            "impression": doc_notes[0] if doc_notes else "",
            "recommendations": doc_notes[1:] if len(doc_notes) > 1 else []
        }
        
        # 3b. Calculate abnormal_summary
        total = len(medical_data["laboratory_results"])
        high = sum(1 for r in medical_data["laboratory_results"] if r.get("status") == "High")
        low = sum(1 for r in medical_data["laboratory_results"] if r.get("status") == "Low")
        normal = sum(1 for r in medical_data["laboratory_results"] if r.get("status") == "Normal")
        unknown = sum(1 for r in medical_data["laboratory_results"] if r.get("status") == "Unknown")
        
        medical_data["abnormal_summary"] = {
            "total_tests": total,
            "high": high,
            "low": low,
            "normal": normal,
            "unknown": unknown
        }
        
        # 3c. Calculate data_quality
        missing_patient_fields = [k for k, v in patient_data.items() if v is None]
        unknown_status_tests = [r.get("test_name") for r in medical_data["laboratory_results"] if r.get("status") == "Unknown"]
        doctor_notes_found = len(doc_notes) > 0
        
        medical_data["data_quality"] = {
            "missing_patient_fields": missing_patient_fields,
            "unknown_status_tests": unknown_status_tests,
            "doctor_notes_found": doctor_notes_found
        }
        
        # 4. AI Summary Insights
        logger.info("Generating AI summary insights...")
        raw_llm_text = ""
        provider = "none"
        
        try:
            prompt_text = build_prompt(medical_data)
            llm_result = get_llm_summary(prompt_text, medical_data)
            raw_llm_text = llm_result.text
            provider = llm_result.provider
        except Exception as llm_err:
            logger.warning("LLM API generation failed: %s. Using defensive local rule-based fallback summary.", llm_err)
            
            # Local high-quality rule-based fallback if API keys are missing/rate limited
            bullets = [
                f"HealthPulse AI analyzed report for patient {patient_data.get('name') or 'N/A'}.",
                f"Extracted {total} laboratory parameters with {high} elevated and {low} reduced values."
            ]
            highlights = []
            for item in medical_data["laboratory_results"]:
                if item.get("status") in ("High", "Low"):
                    highlights.append(f"{item.get('test_name')} is {item.get('status').lower()} ({item.get('value')} {item.get('unit', '') or ''})")
            if not highlights:
                highlights.append("All measured analytes fall within standard reference intervals.")
                
            fallback_json = {
                "summary_bullets": bullets,
                "abnormal_highlights": highlights,
                "diet_suggestions": ["Consult a dietitian regarding your specific diagnostic values."],
                "lifestyle_suggestions": ["Maintain standard physical activity levels.", "Consult a clinician for tailored exercises."],
                "follow_up_advice": ["Share these results with your attending practitioner in your next checkup."]
            }
            import json
            raw_llm_text = json.dumps(fallback_json)
            provider = "local_rule_fallback"
            
        # Parse & create final summary JSON
        final_summary = create_summary(medical_data, raw_llm_text, provider=provider)
        
        # 5. Map final summary fields to frontend-compatible report response schema
        # E.g. Doctor Notes as single string, Diet recommendations as includes/avoids/hydration
        doc_notes_str = ""
        dn_dict = final_summary.get("doctor_notes", {})
        if dn_dict.get("impression"):
            doc_notes_str += f"Impression: {', '.join(dn_dict['impression'])}. "
        if dn_dict.get("recommendations"):
            doc_notes_str += f"Recommendations: {', '.join(dn_dict['recommendations'])}."
        if not doc_notes_str.strip():
            doc_notes_str = "No primary clinician notes available for this report."
            
        diet_recs = generate_nutritional_guidance(
            final_summary.get("lab_results", []),
            final_summary.get("diet_suggestions", [])
        )
        
        frontend_lab_results = [
            {
                "test": r.get("test_name", "N/A"),
                "value": str(r.get("value", "")),
                "unit": r.get("unit") or "",
                "reference": r.get("reference_range") or "N/A",
                "status": r.get("status", "Normal")
            } for r in final_summary.get("lab_results", [])
        ]
        
        report_response = {
            "id": request.report_id,
            "date": datetime.now().strftime("%Y-%m-%d"),
            "patient_name": final_summary.get("patient", {}).get("name") or "Patient Profile",
            "age": final_summary.get("patient", {}).get("age"),
            "gender": final_summary.get("patient", {}).get("gender") or "Unknown",
            "report_type": "Biochemistry Panel" if request.pdf_type != "text_file" else "Text Report Log",
            "hospital": "Attending Diagnostics",
            "doctor": "Clinical Consultant",
            "summary": final_summary.get("summary_bullets", ["No summary bullets available"])[0] if final_summary.get("summary_bullets") else "No summary available.",
            "status": "Completed",
            "lab_results": frontend_lab_results,
            "doctor_notes": doc_notes_str,
            "ai_summary": final_summary.get("summary_bullets", []),
            "diet_recommendations": diet_recs
        }
        
        # 6. Generate PDF report using report_generator
        logger.info("Generating PDF report...")
        pdf_payload = {
            "patient_name": report_response["patient_name"],
            "age": report_response["age"] or "N/A",
            "gender": report_response["gender"],
            "report_type": report_response["report_type"],
            "summary": "\n".join(report_response["ai_summary"]),
            "lab_values": [
                {
                    "test": r.get("test", ""),
                    "value": f"{r.get('value', '')} {r.get('unit', '')}".strip(),
                    "status": r.get("status", "")
                } for r in report_response["lab_results"]
            ],
            "recommendations": final_summary.get("abnormal_highlights", []) + (dn_dict.get("recommendations") or []),
            "diet": final_summary.get("diet_suggestions", []),
            "lifestyle": final_summary.get("lifestyle_suggestions", []),
            "follow_up": final_summary.get("follow_up_advice", [])
        }
        
        pdf_file_path = generate_pdf(pdf_payload)
        
        # Store metadata inside response and save to SQLite
        report_response["pdf_path"] = str(pdf_file_path)
        report_response["file_name"] = file_path.name
        report_response["file_path"] = str(file_path)
        report_response["pdf_type"] = request.pdf_type
        report_response["translations"] = {}
        
        save_report(report_response)
        
        logger.info("Report ID=%s processed successfully! Saved PDF at: %s", request.report_id, pdf_file_path)
        return report_response
        
    except Exception as e:
        logger.exception("Error occurred while processing report ID=%s: %s", request.report_id, e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Report processing failed: {str(e)}"
        )

@app.get("/summary/{report_id}", response_model=ReportSummaryResponse)
def get_summary_endpoint(report_id: str):
    """Retrieves a summarized report by ID from database."""
    logger.info("Fetching summary for ID=%s", report_id)
    report = get_report(report_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report summary for ID '{report_id}' was not found."
        )
    return report

@app.get("/history", response_model=List[ReportSummaryResponse])
def get_history_endpoint():
    """Retrieves all reports stored in the historical vault."""
    logger.info("Fetching history logs...")
    return get_all_reports()

@app.delete("/summary/{report_id}")
def delete_summary_endpoint(report_id: str):
    """Deletes a report by ID from database and deletes its generated PDF."""
    logger.info("Request to delete report ID=%s", report_id)
    report = get_report(report_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report summary with ID '{report_id}' not found."
        )
        
    # Delete PDF file if exists
    pdf_path_str = report.get("pdf_path")
    if pdf_path_str:
        pdf_path = Path(pdf_path_str)
        if pdf_path.exists() and pdf_path.is_file():
            try:
                pdf_path.unlink()
                logger.info("Deleted PDF file: %s", pdf_path_str)
            except Exception as e:
                logger.warning("Could not delete PDF file at %s: %s", pdf_path_str, e)
                
    deleted = delete_report(report_id)
    return {"success": deleted, "message": f"Report ID '{report_id}' deleted successfully."}

@app.post("/translate", response_model=TranslateResponse)
def translate_report_endpoint(request: TranslateRequest):
    """
    Step 3: Translates report insights (overall summary, individual bullets,
    doctor notes, and nutritional diet plans) to a requested language.
    """
    logger.info("Translation request for ID=%s to Lang=%s", request.report_id, request.language)
    report = get_report(request.report_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report summary with ID '{request.report_id}' not found."
        )
        
    lang = request.language.strip()
    if lang.lower() == "english":
        return {
            "success": True,
            "language": "English",
            "translated_text": report.get("summary", ""),
            "translated_bullets": report.get("ai_summary", []),
            "translated_doctor_notes": report.get("doctor_notes", ""),
            "translated_diet_recommendations": report.get("diet_recommendations")
        }
        
    # Check if translation already exists in cache
    translations_cache = report.get("translations", {})
    if lang in translations_cache:
        logger.info("Returning cached translation for language: %s", lang)
        cached = translations_cache[lang]
        return {
            "success": True,
            "language": lang,
            "translated_text": cached.get("translated_text", ""),
            "translated_bullets": cached.get("translated_bullets", []),
            "translated_doctor_notes": cached.get("translated_doctor_notes", ""),
            "translated_diet_recommendations": cached.get("translated_diet_recommendations")
        }
        
    try:
        # Call single API translation helper to prevent timeout
        tr_result = translate_report_data(report, lang)
        
        # Save to database cache
        translations_cache[lang] = {
            "translated_text": tr_result["translated_text"],
            "translated_bullets": tr_result["translated_bullets"],
            "translated_doctor_notes": tr_result["translated_doctor_notes"],
            "translated_diet_recommendations": tr_result["translated_diet_recommendations"]
        }
        report["translations"] = translations_cache
        save_report(report)
        
        return {
            "success": True,
            "language": lang,
            "translated_text": tr_result["translated_text"],
            "translated_bullets": tr_result["translated_bullets"],
            "translated_doctor_notes": tr_result["translated_doctor_notes"],
            "translated_diet_recommendations": tr_result["translated_diet_recommendations"]
        }
    except Exception as e:
        logger.exception("Translation failed: %s", e)
        # Fallback to local translation representation on failure
        fallback_text = f"[{lang} Translation]: {report.get('summary', '')}"
        fallback_bullets = [f"[{lang}]: {b}" for b in report.get("ai_summary", [])]
        return {
            "success": False,
            "language": lang,
            "translated_text": fallback_text,
            "translated_bullets": fallback_bullets,
            "translated_doctor_notes": f"[{lang}]: {report.get('doctor_notes', '')}",
            "translated_diet_recommendations": report.get("diet_recommendations")
        }

@app.get("/summary/{report_id}/pdf")
@app.post("/generate-pdf")
def get_pdf_endpoint(report_id: Optional[str] = None, request: Optional[GeneratePDFRequest] = None):
    """
    Step 4: Retrieve the compiled PDF document bytes for download.
    Supports GET (e.g. /summary/{report_id}/pdf) and POST (e.g. /generate-pdf) designs.
    """
    target_id = report_id
    if not target_id and request:
        target_id = request.report_id
        
    if not target_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="report_id must be provided in either the URL path or POST body."
        )
        
    logger.info("PDF download requested for report ID: %s", target_id)
    report = get_report(target_id)
    if not report:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Report with ID '{target_id}' not found."
        )
        
    pdf_path_str = report.get("pdf_path")
    if not pdf_path_str:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="PDF was not compiled for this report."
        )
        
    pdf_path = Path(pdf_path_str)
    if not pdf_path.exists() or not pdf_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="PDF file is missing on disk."
        )
        
    return FileResponse(
        path=str(pdf_path),
        media_type="application/pdf",
        filename=pdf_path.name
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
