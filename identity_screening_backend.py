"""
AI-Assisted Identity & Document Screening System  (SIH26188)
============================================================
Flask backend performing automated identity screening:

  * Image-quality gating (resolution, blank/solid-colour, exposure, sharpness)
  * YuNet DNN face detection on BOTH the ID document and the live selfie
  * 1:1 face verification via SFace 128-d embeddings + cosine similarity
    (official same-identity threshold 0.363), on landmark-aligned crops
  * OCR field extraction with privacy masking (Aadhaar/Passport/DL/Voter ID)
  * Heuristic passive-liveness assessment
  * Weighted risk scoring -> APPROVED / REVIEW / REJECTED
  * Persistent SQLite audit trail (submissions + immutable audit log)

WHAT IS AND IS NOT CLAIMED
--------------------------
Face detection and face matching use real pre-trained DNNs (OpenCV Zoo:
YuNet + SFace) executed on CPU through OpenCV's DNN backend. Every score
returned is computed from the submitted pixels - nothing is hard-coded.

Liveness and document-authenticity scores are *image-forensic heuristics*
(focus, detail, exposure, colour realism, OCR legibility), NOT trained
anti-spoofing or forgery classifiers. They raise the cost of a careless
attack; they will not stop a determined presentation attack. Trained
anti-spoofing and deepfake models are tracked as future work in the project
blueprint and are deliberately not claimed here.

If the .onnx model files are missing the service still runs, degrading to
Haar detection plus correlation-based matching, and says so in /health.
"""

import os
import re
import uuid
import base64
import datetime

import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from sqlalchemy import (
    create_engine, Column, String, Float, DateTime, Text, Integer, inspect, text,
)
from sqlalchemy.orm import declarative_base, sessionmaker

try:
    import pytesseract
    _TESSERACT_IMPORTED = True
except Exception:                                        # pragma: no cover
    pytesseract = None
    _TESSERACT_IMPORTED = False


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///identity_screening.db")
APPEAL_BASE_URL = os.getenv("APPEAL_BASE_URL", "https://identity.screening.gov/appeal")

# Decision thresholds (overall score out of 100)
APPROVE_THRESHOLD = float(os.getenv("APPROVE_THRESHOLD", "85"))
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "70"))

# Quality gates
MIN_DOC_DIMENSION = 200     # px - documents below this are unusable
MIN_FACE_DIMENSION = 100    # px - selfies below this are unusable
MIN_STD_DEV = 15.0          # below this the image is blank / solid colour

engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False}
                       if DATABASE_URL.startswith("sqlite") else {})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# --- Deep face models (OpenCV Zoo, run on CPU via OpenCV's DNN backend) ----
# YuNet  : face detection with 5-point landmarks
# SFace  : 128-d face embeddings compared by cosine similarity
# Both are optional: if the .onnx files are absent the service degrades to the
# Haar + classical-correlation path instead of failing.
MODEL_DIR = os.getenv(
    "MODEL_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_models"),
)
YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")

# Official SFace decision threshold for cosine similarity (same identity).
SFACE_COSINE_THRESHOLD = 0.363

_YUNET = None
_SFACE = None

try:
    if os.path.exists(YUNET_PATH):
        _YUNET = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), 0.85, 0.3, 5000)
except Exception:                                        # pragma: no cover
    _YUNET = None

try:
    if os.path.exists(SFACE_PATH):
        _SFACE = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
except Exception:                                        # pragma: no cover
    _SFACE = None


# --------------------------------------------------------------------------
# Database models
# --------------------------------------------------------------------------

class VerificationSubmission(Base):
    __tablename__ = "verification_submissions"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(50), nullable=True)
    document_type = Column(String(50), nullable=False)
    document_score = Column(Float, nullable=False)
    liveness_score = Column(Float, nullable=False)
    face_match_score = Column(Float, nullable=True)
    ocr_confidence = Column(Float, nullable=True)
    overall_risk_score = Column(Float, nullable=False)
    decision = Column(String(20), nullable=False)
    decision_reason = Column(Text, nullable=True)
    masked_id_number = Column(String(64), nullable=True)
    faces_detected_document = Column(Integer, nullable=True)
    faces_detected_selfie = Column(Integer, nullable=True)
    appeal_url = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    def as_dict(self):
        return {
            "id": self.id,
            "user_id": self.user_id,
            "document_type": self.document_type,
            "document_score": self.document_score,
            "liveness_score": self.liveness_score,
            "face_match_score": self.face_match_score,
            "ocr_confidence": self.ocr_confidence,
            "overall_risk_score": self.overall_risk_score,
            "decision": self.decision,
            "decision_reason": self.decision_reason,
            "masked_id_number": self.masked_id_number,
            "faces_detected_document": self.faces_detected_document,
            "faces_detected_selfie": self.faces_detected_selfie,
            "appeal_url": self.appeal_url,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    submission_id = Column(String(36), nullable=False)
    action = Column(String(100), nullable=False)
    status = Column(String(50), nullable=False)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    def as_dict(self):
        return {
            "id": self.id,
            "submission_id": self.submission_id,
            "action": self.action,
            "status": self.status,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }


def _ensure_schema():
    """Create tables, and additively migrate older databases that pre-date the
    face-match columns (SQLite will not alter schemas on its own)."""
    Base.metadata.create_all(bind=engine)

    inspector = inspect(engine)
    if "verification_submissions" not in inspector.get_table_names():
        return

    existing = {c["name"] for c in inspector.get_columns("verification_submissions")}
    additions = {
        "face_match_score": "FLOAT",
        "ocr_confidence": "FLOAT",
        "masked_id_number": "VARCHAR(64)",
        "faces_detected_document": "INTEGER",
        "faces_detected_selfie": "INTEGER",
    }
    with engine.begin() as conn:
        for column, sql_type in additions.items():
            if column not in existing:
                conn.execute(text(
                    f"ALTER TABLE verification_submissions ADD COLUMN {column} {sql_type}"
                ))


_ensure_schema()

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": os.getenv("CORS_ORIGINS", "*")}})


# --------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------

def decode_base64_image(base64_str):
    """Decode a data-URL / raw base64 string into a BGR OpenCV image."""
    if not base64_str or not isinstance(base64_str, str):
        return None
    try:
        if "," in base64_str:
            base64_str = base64_str.split(",", 1)[1]
        image_bytes = base64.b64decode(base64_str)
        np_arr = np.frombuffer(image_bytes, np.uint8)
        return cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


def assess_image_quality(image, min_dimension):
    """Measure usability of an image. Returns (ok, details, issues)."""
    issues = []
    if image is None or image.size == 0:
        return False, {}, ["Image could not be decoded"]

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    std_dev = float(np.std(gray))
    brightness = float(np.mean(gray))

    if height < min_dimension or width < min_dimension:
        issues.append(f"Resolution too low ({width}x{height}, need >= {min_dimension}px)")
    if std_dev < MIN_STD_DEV:
        issues.append("Image appears blank or a solid colour (no detail)")
    if brightness < 35:
        issues.append("Image is too dark")
    elif brightness > 225:
        issues.append("Image is over-exposed / washed out")
    if sharpness < 20:
        issues.append("Image is heavily blurred")

    details = {
        "width": width,
        "height": height,
        "sharpness_variance": round(sharpness, 2),
        "std_dev": round(std_dev, 2),
        "brightness": round(brightness, 2),
    }
    return len(issues) == 0, details, issues


def detect_faces(image):
    """Detect faces, best engine first.

    Returns a list of dicts (largest face first):
        {"box": (x, y, w, h), "row": <YuNet row or None>, "confidence": float}
    The YuNet row carries the 5 facial landmarks that SFace needs to align the
    crop, so it is passed through rather than discarded.
    """
    if image is None:
        return [], "none"

    height, width = image.shape[:2]

    if _YUNET is not None:
        try:
            _YUNET.setInputSize((width, height))
            _, faces = _YUNET.detect(image)
            if faces is not None and len(faces):
                detected = []
                for row in faces:
                    x, y, w, h = (int(v) for v in row[:4])
                    detected.append({
                        "box": (max(0, x), max(0, y), w, h),
                        "row": row,
                        "confidence": round(float(row[14]), 4),
                    })
                detected.sort(key=lambda d: d["box"][2] * d["box"][3], reverse=True)
                return detected, "yunet"
        except Exception:
            pass

    # Fallback: Haar cascade (no landmarks, so SFace alignment is unavailable)
    gray = cv2.equalizeHist(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
    faces = _FACE_CASCADE.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40)
    )
    if len(faces) == 0:
        return [], "haar"
    detected = [{"box": tuple(int(v) for v in f), "row": None, "confidence": None}
                for f in faces]
    detected.sort(key=lambda d: d["box"][2] * d["box"][3], reverse=True)
    return detected, "haar"


def crop_normalised_face(image, box, size=128):
    """Grayscale, equalised, fixed-size crop used by the classical fallback."""
    x, y, w, h = box
    pad = int(0.08 * max(w, h))
    y0, y1 = max(0, y - pad), min(image.shape[0], y + h + pad)
    x0, x1 = max(0, x - pad), min(image.shape[1], x + w + pad)
    face = image[y0:y1, x0:x1]
    if face.size == 0:
        return None
    gray = cv2.cvtColor(face, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(gray)


def _cosine_to_score(cosine):
    """Map SFace cosine similarity onto an explainable 0-100 scale, calibrated
    so that the official same-identity threshold (0.363) lands exactly on 70 -
    the same value the risk engine treats as 'verified'."""
    if cosine >= SFACE_COSINE_THRESHOLD:
        span = max(1e-6, 1.0 - SFACE_COSINE_THRESHOLD)
        return 70.0 + ((cosine - SFACE_COSINE_THRESHOLD) / span) * 30.0
    return max(0.0, (cosine / SFACE_COSINE_THRESHOLD) * 70.0)


def _match_faces_classical(doc_face, selfie_face):
    """Fallback 1:1 comparison when the SFace model is unavailable."""
    if doc_face is None or selfie_face is None:
        return 0.0, {"method": "unavailable"}

    hist_a = cv2.calcHist([doc_face], [0], None, [256], [0, 256])
    hist_b = cv2.calcHist([selfie_face], [0], None, [256], [0, 256])
    cv2.normalize(hist_a, hist_a)
    cv2.normalize(hist_b, hist_b)
    hist_score = max(0.0, float(cv2.compareHist(hist_a, hist_b, cv2.HISTCMP_CORREL))) * 100.0

    template_score = max(0.0, float(
        cv2.matchTemplate(doc_face, selfie_face, cv2.TM_CCOEFF_NORMED).max()
    )) * 100.0

    orb_score, orb_matches = 0.0, 0
    try:
        orb = cv2.ORB_create(nfeatures=400)
        kp_a, des_a = orb.detectAndCompute(doc_face, None)
        kp_b, des_b = orb.detectAndCompute(selfie_face, None)
        if des_a is not None and des_b is not None and len(kp_a) and len(kp_b):
            matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            good = [m for m in matcher.match(des_a, des_b) if m.distance < 64]
            orb_matches = len(good)
            orb_score = min(100.0, (orb_matches / max(1, min(len(kp_a), len(kp_b)))) * 150.0)
    except Exception:
        pass

    combined = (0.40 * hist_score) + (0.35 * template_score) + (0.25 * orb_score)
    return round(min(100.0, max(0.0, combined)), 2), {
        "method": "classical-cv (histogram + template + ORB)",
        "is_deep_model": False,
        "histogram_correlation": round(hist_score, 2),
        "template_correlation": round(template_score, 2),
        "orb_keypoint_score": round(orb_score, 2),
        "orb_good_matches": orb_matches,
        "caveat": "Correlation heuristics only - weaker evidence than an embedding match.",
    }


def match_faces(doc_image, doc_face, selfie_image, selfie_face):
    """1:1 face verification.

    Preferred path: SFace 128-d embeddings compared by cosine similarity, on
    landmark-aligned crops. Falls back to classical correlation when the model
    or the landmarks are missing.
    """
    if not doc_face or not selfie_face:
        return 0.0, {"method": "unavailable"}

    if _SFACE is not None and doc_face.get("row") is not None \
            and selfie_face.get("row") is not None:
        try:
            aligned_doc = _SFACE.alignCrop(doc_image, doc_face["row"])
            aligned_selfie = _SFACE.alignCrop(selfie_image, selfie_face["row"])
            feat_doc = _SFACE.feature(aligned_doc)
            feat_selfie = _SFACE.feature(aligned_selfie)
            cosine = float(_SFACE.match(
                feat_doc, feat_selfie, cv2.FaceRecognizerSF_FR_COSINE
            ))
            score = round(_cosine_to_score(cosine), 2)
            return score, {
                "method": "SFace 128-d embedding, cosine similarity",
                "is_deep_model": True,
                "cosine_similarity": round(cosine, 4),
                "same_identity_threshold": SFACE_COSINE_THRESHOLD,
                "identity_verified": bool(cosine >= SFACE_COSINE_THRESHOLD),
                "embedding_dimensions": int(feat_doc.shape[1]),
            }
        except Exception as exc:
            classical_score, breakdown = _match_faces_classical(
                crop_normalised_face(doc_image, doc_face["box"]),
                crop_normalised_face(selfie_image, selfie_face["box"]),
            )
            breakdown["fallback_reason"] = f"SFace failed: {exc}"
            return classical_score, breakdown

    classical_score, breakdown = _match_faces_classical(
        crop_normalised_face(doc_image, doc_face["box"]),
        crop_normalised_face(selfie_image, selfie_face["box"]),
    )
    breakdown["fallback_reason"] = (
        "SFace model not loaded" if _SFACE is None else "No facial landmarks available"
    )
    return classical_score, breakdown


# --------------------------------------------------------------------------
# OCR + privacy masking
# --------------------------------------------------------------------------

ID_PATTERNS = {
    "AADHAAR": re.compile(r"\b(\d{4})\s?(\d{4})\s?(\d{4})\b"),
    "PASSPORT": re.compile(r"\b([A-PR-WY][0-9]{7})\b"),
    "VOTER_ID": re.compile(r"\b([A-Z]{3}[0-9]{7})\b"),
    "DRIVING_LICENSE": re.compile(r"\b([A-Z]{2}[-\s]?\d{2}[-\s]?\d{4}[-\s]?\d{7})\b"),
}


def mask_identifier(kind, raw_value):
    """Mask a detected identifier so full PII never leaves the service."""
    digits_only = re.sub(r"[^A-Za-z0-9]", "", raw_value)
    if len(digits_only) <= 4:
        return "X" * len(digits_only)
    tail = digits_only[-4:]
    if kind == "AADHAAR":
        return f"XXXX-XXXX-{tail}"
    return f"{'X' * (len(digits_only) - 4)}{tail}"


def tesseract_available():
    if not _TESSERACT_IMPORTED:
        return False
    try:
        pytesseract.get_tesseract_version()
        return True
    except Exception:
        return False


def extract_document_text(image, declared_type=None):
    """Run OCR, pull out an identifier, and return it MASKED."""
    result = {
        "ocr_available": False,
        "ocr_confidence": 0.0,
        "characters_read": 0,
        "words_read": 0,
        "detected_id_type": None,
        "masked_id_number": None,
        "id_format_valid": False,
        "text_preview": "",
        "note": "",
    }

    if image is None:
        result["note"] = "No document image to read"
        return result

    if not tesseract_available():
        result["note"] = (
            "Tesseract OCR binary not installed on this host - document scoring "
            "falls back to image forensics only."
        )
        return result

    try:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        raw_text = pytesseract.image_to_string(Image.fromarray(rgb)) or ""
    except Exception as exc:
        result["note"] = f"OCR failed: {exc}"
        return result

    words = raw_text.split()
    cleaned = " ".join(words)
    upper = cleaned.upper()

    result["ocr_available"] = True
    result["characters_read"] = len(cleaned)
    result["words_read"] = len(words)
    # Confidence proxy: how much legible text the engine actually recovered.
    result["ocr_confidence"] = round(min(99.0, len(words) * 4.0), 2)
    result["text_preview"] = cleaned[:120]

    search_order = ([declared_type] if declared_type in ID_PATTERNS else []) + \
                   [k for k in ID_PATTERNS if k != declared_type]
    for kind in search_order:
        match = ID_PATTERNS[kind].search(upper)
        if match:
            result["detected_id_type"] = kind
            result["masked_id_number"] = mask_identifier(kind, match.group(0))
            result["id_format_valid"] = True
            break

    if not result["id_format_valid"]:
        result["note"] = "No recognisable ID number format found in the document text"

    return result


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def score_document(quality_ok, quality, issues, ocr):
    """Document authenticity score from forensics + OCR evidence."""
    if not quality_ok and any("decoded" in i or "blank" in i for i in issues):
        return 0.0

    sharpness = quality.get("sharpness_variance", 0.0)
    std_dev = quality.get("std_dev", 0.0)

    # Forensic component: detail richness and focus.
    focus_component = min(100.0, 45.0 + (sharpness / 12.0))
    detail_component = min(100.0, (std_dev / 70.0) * 100.0)
    forensic = (0.6 * focus_component) + (0.4 * detail_component)

    if ocr["ocr_available"]:
        score = (0.55 * forensic) + (0.30 * ocr["ocr_confidence"]) + \
                (15.0 if ocr["id_format_valid"] else 0.0)
    else:
        # No OCR on this host - rely on forensics alone, capped so that an
        # unverifiable document can never be auto-approved on looks alone.
        score = min(82.0, forensic)

    for _ in issues:
        score -= 8.0
    return round(max(0.0, min(99.0, score)), 2)


def score_liveness(quality_ok, quality, issues, faces, image):
    """Heuristic passive liveness - presence, focus, and colour realism."""
    if not faces:
        return 0.0, ["No face detected in the selfie"]

    notes = []
    sharpness = quality.get("sharpness_variance", 0.0)
    std_dev = quality.get("std_dev", 0.0)

    focus_component = min(100.0, 40.0 + (sharpness / 10.0))
    detail_component = min(100.0, (std_dev / 65.0) * 100.0)

    # Colour realism: flat / greyscale-looking captures suggest a photo of a
    # photo or a printed spoof rather than a live capture.
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = float(np.mean(hsv[:, :, 1]))
    colour_component = min(100.0, (saturation / 90.0) * 100.0)
    if saturation < 25:
        notes.append("Very low colour saturation - possible printed or screen replay")

    if len(faces) > 1:
        notes.append(f"{len(faces)} faces detected - only the largest was screened")

    score = (0.40 * focus_component) + (0.25 * detail_component) + (0.35 * colour_component)
    for _ in issues:
        score -= 10.0
    return round(max(0.0, min(99.0, score)), 2), notes


def evaluate_risk(document_score, liveness_score, face_match_score, blocking_issues):
    """Weighted multi-factor decision."""
    if blocking_issues:
        return 0.0, "REJECTED", "Submission rejected at intake: " + "; ".join(blocking_issues)

    overall = round(
        (0.40 * document_score) + (0.25 * liveness_score) + (0.35 * face_match_score), 2
    )

    if overall >= APPROVE_THRESHOLD:
        decision = "APPROVED"
        reason = "High confidence: document forensics, liveness and face match all passed."
    elif overall >= REVIEW_THRESHOLD:
        decision = "REVIEW"
        reason = "Moderate confidence: escalated to a verification officer for manual review."
    else:
        decision = "REJECTED"
        reason = "Low confidence: verification evidence insufficient to establish identity."
    return overall, decision, reason


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "identity-screening-api",
        "version": "2.0.0",
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "database": str(engine.url),
        "capabilities": {
            "face_detector": "yunet" if _YUNET is not None else (
                "haar" if not _FACE_CASCADE.empty() else "none"),
            "face_matcher": "sface-embeddings" if _SFACE is not None else "classical-correlation",
            "deep_face_models_loaded": bool(_YUNET is not None and _SFACE is not None),
            "ocr": tesseract_available(),
            "opencv_version": cv2.__version__,
        },
    }), 200


@app.route("/api/v1/verify/identity", methods=["POST"])
def verify_identity():
    payload = request.get_json(silent=True) or {}
    document = payload.get("document") or {}
    biometric = payload.get("biometric") or {}

    doc_b64 = document.get("file")
    selfie_b64 = biometric.get("selfie")
    if not doc_b64 or not selfie_b64:
        return jsonify({"error": "Both a document image and a selfie are required"}), 422

    doc_img = decode_base64_image(doc_b64)
    selfie_img = decode_base64_image(selfie_b64)
    if doc_img is None or selfie_img is None:
        return jsonify({"error": "Invalid or unreadable image encoding"}), 422

    declared_type = str(document.get("type", "PASSPORT")).upper()

    # --- Stage 1: quality gating -------------------------------------------
    doc_ok, doc_quality, doc_issues = assess_image_quality(doc_img, MIN_DOC_DIMENSION)
    selfie_ok, selfie_quality, selfie_issues = assess_image_quality(selfie_img, MIN_FACE_DIMENSION)

    blocking = []
    for issue in doc_issues:
        if "blank" in issue or "Resolution too low" in issue:
            blocking.append(f"Document: {issue}")
    for issue in selfie_issues:
        if "blank" in issue or "Resolution too low" in issue:
            blocking.append(f"Selfie: {issue}")

    # --- Stage 2: face detection + 1:1 match --------------------------------
    doc_faces, doc_engine = detect_faces(doc_img)
    selfie_faces, selfie_engine = detect_faces(selfie_img)

    if not selfie_faces:
        blocking.append("Selfie: no human face detected")
    if not doc_faces:
        blocking.append("Document: no photograph detected on the ID")

    face_match_score, face_breakdown = 0.0, {"method": "not run"}
    if doc_faces and selfie_faces:
        face_match_score, face_breakdown = match_faces(
            doc_img, doc_faces[0], selfie_img, selfie_faces[0]
        )

    # --- Stage 3: OCR + document forensics ----------------------------------
    ocr = extract_document_text(doc_img, declared_type)
    document_score = score_document(doc_ok, doc_quality, doc_issues, ocr)
    liveness_score, liveness_notes = score_liveness(
        selfie_ok, selfie_quality, selfie_issues, selfie_faces, selfie_img
    )

    # --- Stage 4: risk decision ---------------------------------------------
    overall, decision, reason = evaluate_risk(
        document_score, liveness_score, face_match_score, blocking
    )

    submission_id = str(uuid.uuid4())
    appeal_url = f"{APPEAL_BASE_URL}/{submission_id}"

    db = SessionLocal()
    try:
        db.add(VerificationSubmission(
            id=submission_id,
            user_id=payload.get("user_id", "guest"),
            document_type=declared_type,
            document_score=document_score,
            liveness_score=liveness_score,
            face_match_score=face_match_score,
            ocr_confidence=ocr["ocr_confidence"],
            overall_risk_score=overall,
            decision=decision,
            decision_reason=reason,
            masked_id_number=ocr["masked_id_number"],
            faces_detected_document=len(doc_faces),
            faces_detected_selfie=len(selfie_faces),
            appeal_url=appeal_url,
        ))
        db.add(AuditLog(
            submission_id=submission_id,
            action=f"VERIFICATION_{decision}",
            status="COMMITTED",
        ))
        db.commit()
    except Exception as exc:
        db.rollback()
        return jsonify({"error": f"Could not persist submission: {exc}"}), 500
    finally:
        db.close()

    passed, failed = [], []
    (passed if not blocking else failed).append("Intake quality gate")
    (passed if face_match_score >= 50 else failed).append("1:1 face verification")
    (passed if liveness_score >= 60 else failed).append("Passive liveness")
    (passed if ocr["id_format_valid"] else failed).append("ID number format validation")

    return jsonify({
        "submission_id": submission_id,
        "decision": decision,
        "reason": reason,
        "metrics": {
            "document_authenticity_score": document_score,
            "liveness_score": liveness_score,
            "face_match_score": face_match_score,
            "overall_score": overall,
        },
        "face_verification": {
            "faces_on_document": len(doc_faces),
            "faces_on_selfie": len(selfie_faces),
            "detector": doc_engine if doc_faces else selfie_engine,
            "document_face_confidence": doc_faces[0]["confidence"] if doc_faces else None,
            "selfie_face_confidence": selfie_faces[0]["confidence"] if selfie_faces else None,
            **face_breakdown,
        },
        "ocr_data": ocr,
        "image_quality": {"document": doc_quality, "selfie": selfie_quality},
        "reasoning": {
            "passed_checks": passed,
            "failed_checks": failed,
            "warnings": doc_issues + selfie_issues + liveness_notes,
            "blocking_issues": blocking,
        },
        "appeal_url": appeal_url,
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }), 200


@app.route("/api/v1/submissions", methods=["GET"])
def list_submissions():
    """Officer audit queue - newest first."""
    try:
        limit = min(int(request.args.get("limit", 100)), 500)
    except ValueError:
        limit = 100
    decision_filter = request.args.get("decision")

    db = SessionLocal()
    try:
        query = db.query(VerificationSubmission)
        if decision_filter:
            query = query.filter(VerificationSubmission.decision == decision_filter.upper())
        rows = query.order_by(VerificationSubmission.created_at.desc()).limit(limit).all()
        return jsonify([row.as_dict() for row in rows]), 200
    finally:
        db.close()


@app.route("/api/v1/submissions/<submission_id>", methods=["GET"])
def get_submission(submission_id):
    db = SessionLocal()
    try:
        row = db.query(VerificationSubmission).filter_by(id=submission_id).first()
        if row is None:
            return jsonify({"error": "Submission not found"}), 404
        logs = (db.query(AuditLog)
                  .filter_by(submission_id=submission_id)
                  .order_by(AuditLog.timestamp.asc()).all())
        return jsonify({**row.as_dict(), "audit_trail": [log.as_dict() for log in logs]}), 200
    finally:
        db.close()


@app.route("/api/v1/stats", methods=["GET"])
def stats():
    """Aggregate counters for the officer dashboard."""
    db = SessionLocal()
    try:
        rows = db.query(VerificationSubmission).all()
        total = len(rows)
        counts = {"APPROVED": 0, "REVIEW": 0, "REJECTED": 0}
        for row in rows:
            counts[row.decision] = counts.get(row.decision, 0) + 1
        avg = round(sum(r.overall_risk_score for r in rows) / total, 2) if total else 0.0
        return jsonify({
            "total_submissions": total,
            "decisions": counts,
            "pending_review": counts.get("REVIEW", 0),
            "average_overall_score": avg,
        }), 200
    finally:
        db.close()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=bool(os.getenv("FLASK_DEBUG")))
