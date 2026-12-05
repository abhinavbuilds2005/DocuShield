"""
FastAPI Backend Service for SIH 2026 Problem Statement SIH26188
AI-Based Fake Identity & Document Screening System

Exposes:
- POST /api/screen   (multipart upload or sample ID selection — REAL SCREENING MODE)
- GET  /api/samples   (lists all synthetic genuine & tampered cards with previews)
- GET  /api/benchmark  (runs live evaluation on the 20-card test dataset — BENCHMARK MODE)
- GET  /api/health     (OCR engine status and system health)
- GET  /api/image/{fn} (serves dataset images with path traversal protection)

SECURITY:
- Upload size limit: 10 MB
- Magic byte validation (JPEG, PNG, WebP)
- Decompression bomb protection
- Path traversal protection on all user-supplied paths
- Configurable CORS origins
- Structured error responses (never expose stack traces)
"""

import os
import io
import re
import json
import base64
import tempfile
import traceback
from typing import Optional

import cv2
from PIL import Image as PILImage
from fastapi import FastAPI, File, UploadFile, Form, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles

from backend.fusion import DocumentScreeningPipeline
from backend.nlp.ocr_engine import OCRUnavailableError, get_ocr_status
from backend.scripts.run_benchmark import run_benchmark

# ---------------------------------------------------------------------------
# Decompression bomb protection
# ---------------------------------------------------------------------------
PILImage.MAX_IMAGE_PIXELS = 67_000_000  # ~8192x8192

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_IMAGE_DIMENSION = 8192  # Max width or height in pixels
ALLOWED_MIME_MAGIC = {
    b'\xff\xd8\xff': 'image/jpeg',        # JPEG
    b'\x89PNG\r\n\x1a\n': 'image/png',    # PNG
}
WEBP_RIFF_HEADER = b'RIFF'
WEBP_MARKER = b'WEBP'

# ---------------------------------------------------------------------------
# App & CORS
# ---------------------------------------------------------------------------
IS_PRODUCTION = os.environ.get("ENVIRONMENT", "").lower() == "production" or \
                os.environ.get("DOCUSHIELD_ENV", "").lower() == "production" or \
                os.environ.get("RENDER", "").lower() == "true"

app = FastAPI(
    title="Fake Identity & Document Screening System",
    description="Multimodal NLP & Image Forensics Tampering Detection API (SIH 2026 SIH26188)",
    version="2.0.0",
    docs_url=None if IS_PRODUCTION else "/docs",
    redoc_url=None if IS_PRODUCTION else "/redoc",
    openapi_url=None if IS_PRODUCTION else "/openapi.json",
)

# ---------------------------------------------------------------------------
# Production-safe CORS Configuration:
# - Default: localhost dev origins only (safe for local development)
# - Override via ALLOWED_ORIGINS env var (comma-separated domains)
# - Auto-includes RENDER_EXTERNAL_URL when running on Render
# - Rejects wildcard '*' in production mode and avoids open regex wildcards
# ---------------------------------------------------------------------------
_CORS_DEFAULT = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173,http://127.0.0.1:3000"


def parse_allowed_origins(raw_origins: Optional[str]) -> list:
    """Parses and normalizes comma-separated CORS allowed origins, stripping trailing slashes."""
    origins = []
    if raw_origins and raw_origins.strip():
        for part in raw_origins.split(","):
            cleaned = part.strip().rstrip("/")
            if cleaned and cleaned != "https://your-production-frontend-domain.com":
                origins.append(cleaned)

    # Automatically include Render external URL if injected by the Render runtime
    render_url = os.environ.get("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
    if render_url and render_url not in origins:
        origins.append(render_url)

    # Fallback to dev origins if no explicit production origin is provided
    if not origins:
        for part in _CORS_DEFAULT.split(","):
            cleaned = part.strip().rstrip("/")
            if cleaned and cleaned not in origins:
                origins.append(cleaned)

    return origins


ALLOWED_ORIGINS = parse_allowed_origins(os.environ.get("ALLOWED_ORIGINS"))

if "*" in ALLOWED_ORIGINS:
    if IS_PRODUCTION:
        raise ValueError(
            "[SECURITY CRITICAL] Wildcard '*' CORS origin is strictly forbidden in production mode. "
            "Please configure ALLOWED_ORIGINS with your explicit production frontend domain(s)."
        )
    print("[CORS WARNING] ALLOWED_ORIGINS is set to '*' (wildcard). "
          "This allows any website to make requests to this API. "
          "For production, set ALLOWED_ORIGINS to your specific domain(s).")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "Authorization"],
    )
else:
    print(f"[CORS] Allowed origins: {ALLOWED_ORIGINS}")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=ALLOWED_ORIGINS,
        allow_credentials=True,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept", "Authorization"],
    )


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """Attaches defensive HTTP security headers to every response."""
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault("Cross-Origin-Resource-Policy", "same-origin")
    if request.url.path.startswith("/api/screen"):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


# ---------------------------------------------------------------------------
# Data paths & Ground truth whitelist
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
GT_PATH = os.path.join(DATA_DIR, "ground_truth.json")

# Load allowed sample IDs at startup for path traversal protection
_ALLOWED_SAMPLE_IDS = set()
if os.path.exists(GT_PATH):
    try:
        with open(GT_PATH, "r", encoding="utf-8") as _f:
            _ALLOWED_SAMPLE_IDS = set(json.load(_f).keys())
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Pipeline (initialized once)
# ---------------------------------------------------------------------------
pipeline = DocumentScreeningPipeline()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _is_within_dir(base_dir: str, target_path: str) -> bool:
    """Strictly verifies target_path resides inside base_dir without sibling-prefix bypass."""
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(target_path)
    try:
        return os.path.commonpath([base_real, target_real]) == base_real
    except ValueError:
        return False


def _sanitize_filename(filename: Optional[str], fallback: str = "upload") -> str:
    """Strips directory components and unsafe characters from user-supplied filenames."""
    base = os.path.basename((filename or "").replace("\\", "/")).strip()
    cleaned = re.sub(r"[^A-Za-z0-9._\- ]", "_", base)[:120]
    return cleaned or fallback


def _validate_sample_id(sample_id: str) -> str:
    """Validates sample_id against whitelist and returns safe file path."""
    if not sample_id or "/" in sample_id or "\\" in sample_id or ".." in sample_id or sample_id not in _ALLOWED_SAMPLE_IDS:
        raise HTTPException(
            status_code=404,
            detail={"error": "SAMPLE_NOT_FOUND", "message": "Requested sample not found in dataset"}
        )
    target = os.path.realpath(os.path.join(DATA_DIR, sample_id))
    if not _is_within_dir(DATA_DIR, target):
        raise HTTPException(
            status_code=400,
            detail={"error": "INVALID_PATH", "message": "Invalid sample path"}
        )
    if not os.path.isfile(target):
        raise HTTPException(
            status_code=404,
            detail={"error": "SAMPLE_NOT_FOUND", "message": "Requested sample file does not exist on disk"}
        )
    return target


async def _read_upload_limited(upload_file: UploadFile, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    """Reads an UploadFile in bounded chunks to prevent OOM from oversized uploads."""
    chunks = []
    total = 0
    chunk_size = 64 * 1024
    while True:
        chunk = await upload_file.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail={
                    "error": "FILE_TOO_LARGE",
                    "message": f"File exceeds {max_bytes // (1024 * 1024)} MB limit"
                }
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _detect_image_format(content: bytes) -> Optional[str]:
    """Detect image format from magic bytes. Returns MIME type or None."""
    for magic, mime in ALLOWED_MIME_MAGIC.items():
        if content[:len(magic)] == magic:
            return mime
    if (len(content) >= 12
            and content[:4] == WEBP_RIFF_HEADER
            and content[8:12] == WEBP_MARKER):
        return 'image/webp'
    return None


def _validate_uploaded_image(content: bytes, filename: str) -> str:
    """
    Validates uploaded image content.
    Returns the detected MIME type on success; raises HTTPException on failure.
    """
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail={
                "error": "FILE_TOO_LARGE",
                "message": f"File exceeds {MAX_UPLOAD_BYTES // (1024*1024)} MB limit ({len(content)} bytes)"
            }
        )

    detected_mime = _detect_image_format(content)
    if detected_mime is None:
        raise HTTPException(
            status_code=415,
            detail={
                "error": "UNSUPPORTED_FORMAT",
                "message": "Only JPEG, PNG, and WebP images are accepted. "
                           "File does not match any supported image format."
            }
        )

    try:
        img = PILImage.open(io.BytesIO(content))
        img.verify()
        img = PILImage.open(io.BytesIO(content))
        width, height = img.size
        if width <= 0 or height <= 0 or width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
            raise HTTPException(
                status_code=413,
                detail={
                    "error": "IMAGE_TOO_LARGE",
                    "message": f"Image dimensions {width}x{height} exceed maximum {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}"
                }
            )
    except HTTPException:
        raise
    except Exception as e:
        print(f"[IMAGE VALIDATION ERROR] Corrupt upload rejected: {e}")
        raise HTTPException(
            status_code=400,
            detail={
                "error": "CORRUPT_IMAGE",
                "message": "Image file is corrupt or cannot be processed."
            }
        )

    return detected_mime


def _save_and_downscale_upload(content: bytes, detected_mime: str, max_dim_limit: int) -> str:
    """Writes validated image bytes to a secure temp file and downscales if needed."""
    suffix = {
        'image/jpeg': '.jpg',
        'image/png': '.png',
        'image/webp': '.webp',
    }.get(detected_mime, '.png')

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(content)
        temp_path = tmp.name

    try:
        with PILImage.open(temp_path) as p_img:
            cur_w, cur_h = p_img.size
            max_dim = max(cur_w, cur_h)
            if max_dim > max_dim_limit:
                ratio = float(max_dim_limit) / max_dim
                new_size = (max(1, int(cur_w * ratio)), max(1, int(cur_h * ratio)))
                resample_filter = getattr(PILImage, "Resampling", PILImage).LANCZOS
                resized_img = p_img.resize(new_size, resample=resample_filter)
                if p_img.mode in ("RGBA", "P") and suffix == ".jpg":
                    resized_img = resized_img.convert("RGB")
                resized_img.save(temp_path)
    except Exception as resize_err:
        print(f"[RESIZE WARNING] Could not downscale uploaded image: {resize_err}")

    return temp_path


def _detector_health_info(getter_fn, extra: Optional[dict] = None) -> dict:
    """Builds safe health metadata for a vision detector without leaking server paths/traces."""
    info = dict(extra or {})
    try:
        det = getter_fn()
        has_file = os.path.exists(det.model_path) if hasattr(det, "model_path") else False
        info.update({
            "available": bool(det.enabled and has_file),
            "device": getattr(det, "device_pref", "cpu"),
        })
    except Exception as e:
        print(f"[HEALTH WARNING] Detector status check failed: {e}")
        info["available"] = False
    return info


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Frontend Static Files Setup
# ---------------------------------------------------------------------------
FRONTEND_DIST = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend", "dist")
FRONTEND_INDEX = os.path.join(FRONTEND_DIST, "index.html")
FRONTEND_ASSETS = os.path.join(FRONTEND_DIST, "assets")

if os.path.exists(FRONTEND_ASSETS):
    app.mount("/assets", StaticFiles(directory=FRONTEND_ASSETS), name="assets")


@app.get("/")
def root(request: Request):
    # When accessed from a web browser, serve the interactive React frontend
    accept_header = request.headers.get("accept", "")
    if "text/html" in accept_header and os.path.exists(FRONTEND_INDEX):
        return FileResponse(FRONTEND_INDEX)
    return {
        "system": "AI-Based Fake Identity & Document Screening System",
        "problem_statement": "SIH 2026 SIH26188",
        "status": "online",
        "endpoints": ["/api/screen", "/api/samples", "/api/benchmark", "/api/health"]
    }


@app.get("/api/health")
def health_check():
    """Returns system health and OCR engine availability without forcing heavy neural weights into RAM."""
    from backend.vision.field_detector import get_field_detector
    from backend.vision.pan_field_detector import get_pan_field_detector
    from backend.vision.dl_field_detector import get_dl_field_detector

    return {
        "status": "healthy",
        "ocr": get_ocr_status(),
        "field_detector": _detector_health_info(get_field_detector),
        "pan_field_detector": _detector_health_info(get_pan_field_detector),
        "dl_field_detector": _detector_health_info(get_dl_field_detector, {"experimental": True}),
        "dataset_loaded": len(_ALLOWED_SAMPLE_IDS) > 0,
        "dataset_size": len(_ALLOWED_SAMPLE_IDS)
    }


@app.get("/api/samples")
def get_samples():
    """Returns catalog of pre-generated mock documents (genuine and tampered) with thumbnails."""
    if not os.path.exists(GT_PATH):
        raise HTTPException(status_code=404, detail="Ground truth dataset not found")

    with open(GT_PATH, "r", encoding="utf-8") as f:
        ground_truth = json.load(f)

    samples = []
    for filename, meta in ground_truth.items():
        filepath = os.path.join(DATA_DIR, filename)
        if not os.path.exists(filepath):
            continue

        # Generate small thumbnail data URI
        img = cv2.imread(filepath)
        if img is not None:
            thumb = cv2.resize(img, (240, 150))
            _, buf = cv2.imencode('.jpg', thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            thumb_b64 = f"data:image/jpeg;base64,{base64.b64encode(buf).decode('utf-8')}"
        else:
            thumb_b64 = None

        samples.append({
            "id": filename,
            "filename": filename,
            "label": meta.get("label"),
            "doc_type": meta.get("doc_type"),
            "name": meta.get("name"),
            "tampering_types": meta.get("tampering_types", []),
            "thumbnail_b64": thumb_b64
        })

    return {"samples": samples, "count": len(samples)}


@app.get("/api/document-types")
def get_document_types():
    """Returns supported document types and their human-readable labels."""
    from backend.nlp.document_classifier import DOCUMENT_TYPES, DOCUMENT_TYPE_LABELS
    return {
        "supported_types": [
            {
                "id": dt,
                "label": DOCUMENT_TYPE_LABELS.get(dt, dt),
                "is_mrz_capable": dt in ["passport", "visa"]
            }
            for dt in DOCUMENT_TYPES
        ],
        "default": "auto"
    }


@app.post("/api/screen")
async def screen_document(
    file: Optional[UploadFile] = File(None),
    sample_id: Optional[str] = Form(None),
    document_type: Optional[str] = Form(None),
    person_image: Optional[UploadFile] = File(None)
):
    """
    Screens an uploaded identity document or pre-selected synthetic sample.
    
    Supports:
    - Document categories: passport, visa, national_id, driving_license, permit (or auto-detect)
    - Optional biometric face verification when person_image is supplied
    - Full explainable evidence fusion across NLP, ELA, Typography, Copy-Move, Metadata, Face
    
    Returns:
    - Authenticity score (0-100%)
    - Risk score & verdict (AUTHENTIC, SUSPICIOUS, FLAGGED / TAMPERED)
    - Document classification & structured OCR schema fields
    - Unified flagged bounding box coordinates
    - Face verification report (or 'not performed' notice)
    """
    temp_path = None
    person_temp_path = None
    try:
        # 1. Process document image
        if file and file.filename:
            content = await _read_upload_limited(file, MAX_UPLOAD_BYTES)
            detected_mime = _validate_uploaded_image(content, file.filename)
            limit = 960 if IS_PRODUCTION else 1280
            temp_path = _save_and_downscale_upload(content, detected_mime, limit)
            target_path = temp_path
            original_filename = _sanitize_filename(file.filename)

        elif sample_id:
            target_path = _validate_sample_id(sample_id)
            original_filename = sample_id
        else:
            raise HTTPException(
                status_code=400,
                detail={"error": "MISSING_INPUT", "message": "Must provide either 'file' or 'sample_id'"}
            )

        # 2. Process optional live person/selfie image
        if person_image and person_image.filename:
            p_content = await _read_upload_limited(person_image, MAX_UPLOAD_BYTES)
            p_mime = _validate_uploaded_image(p_content, person_image.filename)
            person_temp_path = _save_and_downscale_upload(p_content, p_mime, 800)

        # Clean document_type
        clean_doc_type = document_type.strip().lower() if document_type and document_type.strip().lower() != "auto" else None

        # Execute screening pipeline
        result = pipeline.screen_document(
            target_path,
            benchmark_mode=False,
            document_type=clean_doc_type,
            person_image_path=person_temp_path
        )
        result["filename"] = original_filename

        # Provide base64 of original document for canvas viewer
        with open(target_path, "rb") as f_img:
            b64_orig = base64.b64encode(f_img.read()).decode('utf-8')
            lower_p = target_path.lower()
            mime = "image/jpeg" if lower_p.endswith((".jpg", ".jpeg")) else ("image/webp" if lower_p.endswith(".webp") else "image/png")
            result["original_image_data_uri"] = f"data:{mime};base64,{b64_orig}"

        return JSONResponse(content=result)

    except OCRUnavailableError:
        return JSONResponse(
            status_code=503,
            content={
                "error": "OCR_UNAVAILABLE",
                "message": "No OCR engine is currently available for document screening."
            }
        )
    except HTTPException:
        raise
    except ValueError as e:
        print(f"[SCREEN VALUE ERROR] {e}")
        return JSONResponse(
            status_code=400,
            content={
                "error": "INVALID_IMAGE",
                "message": "Uploaded image could not be decoded or processed."
            }
        )
    except Exception as e:
        print(f"[SCREEN ERROR] Internal error occurred during document screening:\n{traceback.format_exc()}")
        return JSONResponse(
            status_code=500,
            content={
                "error": "SCREENING_FAILED",
                "message": "An internal error occurred during document screening. Please try again."
            }
        )
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass
        if person_temp_path and os.path.exists(person_temp_path):
            try:
                os.remove(person_temp_path)
            except Exception:
                pass



@app.get("/api/benchmark")
def get_benchmark(real_ocr: bool = Query(default=False)):
    """Executes dataset benchmark evaluation and returns precision, recall, and matrix."""
    try:
        return run_benchmark(use_real_ocr=real_ocr)
    except Exception:
        print(f"[BENCHMARK ERROR] {traceback.format_exc()}")
        return JSONResponse(
            status_code=500,
            content={
                "error": "BENCHMARK_FAILED",
                "message": "Benchmark evaluation failed due to an internal error."
            }
        )


def _strip_internal_paths(data: dict) -> dict:
    """Removes local server filesystem paths from batch benchmark JSON responses."""
    if isinstance(data, dict) and isinstance(data.get("all_records"), list):
        data = dict(data)
        data["all_records"] = [{k: v for k, v in rec.items() if k != "full_path"} for rec in data["all_records"]]
    return data


@app.get("/api/benchmark/batch")
@app.post("/api/benchmark/batch")
def get_batch_benchmark(rerun: bool = Query(default=False)):
    """Returns cached batch benchmark results, or executes live batch test in non-production environments."""
    report_file = os.path.join("reports", "batch_test", "batch_results.json")
    if not rerun and os.path.exists(report_file):
        try:
            with open(report_file, "r", encoding="utf-8") as f:
                return _strip_internal_paths(json.load(f))
        except Exception:
            pass
    if IS_PRODUCTION:
        raise HTTPException(
            status_code=403,
            detail={"error": "FORBIDDEN", "message": "Live batch benchmark re-execution is disabled in production."}
        )
    try:
        from backend.scripts.run_batch_test import run_batch_test
        return _strip_internal_paths(run_batch_test(real_ocr=True))
    except Exception:
        print(f"[BATCH BENCHMARK ERROR] {traceback.format_exc()}")
        return JSONResponse(
            status_code=500,
            content={
                "error": "BATCH_BENCHMARK_FAILED",
                "message": "Batch benchmark failed due to an internal error."
            }
        )


@app.get("/api/image/{filename}")
def get_image(filename: str):
    """Serves a dataset image file directly. Protected against path traversal."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename or filename not in _ALLOWED_SAMPLE_IDS:
        raise HTTPException(
            status_code=404,
            detail={"error": "SAMPLE_NOT_FOUND", "message": "Image not found"}
        )
    path = os.path.realpath(os.path.join(DATA_DIR, filename))
    if not _is_within_dir(DATA_DIR, path) or not os.path.isfile(path):
        raise HTTPException(
            status_code=404,
            detail={"error": "SAMPLE_NOT_FOUND", "message": "Image not found"}
        )
    return FileResponse(path)


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _serve_root_file(filename: str, media_type: str, not_found_msg: str) -> FileResponse:
    """Safely serves a known presentation asset from the repository root."""
    file_path = os.path.realpath(os.path.join(_REPO_ROOT, filename))
    if not _is_within_dir(_REPO_ROOT, file_path) or not os.path.isfile(file_path):
        raise HTTPException(status_code=404, detail=not_found_msg)
    return FileResponse(file_path, media_type=media_type, filename=filename)


@app.get("/api/download/pptx")
@app.get("/download/pptx")
def download_pptx():
    """Download the final SIH 2026 presentation in PowerPoint (.pptx) format."""
    return _serve_root_file(
        "DocuShield_AI_SIH2026_Final_Presentation.pptx",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "Presentation file not found."
    )


@app.get("/api/download/pdf")
@app.get("/download/pdf")
def download_pdf():
    """Download the final SIH 2026 presentation in PDF format."""
    return _serve_root_file(
        "DocuShield_AI_SIH2026_Final_Presentation.pdf",
        "application/pdf",
        "Presentation PDF not found."
    )


@app.get("/api/download/reference-template")
@app.get("/download/reference-template")
def download_reference_template():
    """Download the uploaded original reference SIH presentation template."""
    return _serve_root_file(
        "uploaded_reference_sih_template.pdf",
        "application/pdf",
        "Reference template file not found."
    )


@app.get("/{full_path:path}")
def serve_spa_catchall(full_path: str, request: Request):
    """Fallback handler to serve static frontend files or index.html for client-side routing."""
    if full_path.startswith("api/") or full_path in ("docs", "redoc", "openapi.json"):
        raise HTTPException(status_code=404, detail="Endpoint not found")

    clean_rel = full_path.lstrip("/\\")
    if clean_rel and ".." not in clean_rel:
        static_file = os.path.realpath(os.path.join(FRONTEND_DIST, clean_rel))
        if _is_within_dir(FRONTEND_DIST, static_file) and os.path.isfile(static_file):
            return FileResponse(static_file)

    accept = request.headers.get("accept", "")
    if "text/html" in accept and os.path.exists(FRONTEND_INDEX):
        return FileResponse(FRONTEND_INDEX)

    raise HTTPException(status_code=404, detail="Not found")




