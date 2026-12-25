"""
AI-Assisted Identity & Document Screening System  (SIH26188)
============================================================
Flask backend performing automated identity screening:

  * Image-quality gating (resolution, blank/solid-colour, exposure, sharpness)
  * YuNet DNN face detection on BOTH the ID document and the live selfie
  * 1:1 face verification via SFace 128-d embeddings + cosine similarity
    (official same-identity threshold 0.363), on landmark-aligned crops
  * 1:N de-duplication - the new face is searched against every face seen
    before, to catch one person applying under several identities
  * OCR field extraction with privacy masking (Aadhaar/Passport/DL/Voter ID)
  * Heuristic passive-liveness assessment
  * Weighted risk scoring -> APPROVED / REVIEW / REJECTED
  * Officer review workflow with an immutable audit trail
  * API-key protection, request-size limits and per-IP rate limiting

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
Haar detection plus correlation-based matching (and disabling 1:N
de-duplication, which needs embeddings), and says so in /health.

PRIVACY NOTE
------------
De-duplication requires persisting a 128-d face embedding per submission.
That is biometric data. It is not an image and cannot be viewed, but it is
still a biometric template: set ENABLE_DEDUP=false to switch the feature off
and stop storing embeddings entirely.
"""

import os
import re
import hmac
import time
import uuid
import base64
import logging
import datetime
import functools
from collections import defaultdict, deque

import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, g
from flask_cors import CORS
from sqlalchemy import (
    create_engine, Column, String, Float, DateTime, Text, Integer, LargeBinary,
    inspect, or_, text,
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

def _env_flag(name, default=True):
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() not in ("0", "false", "no", "off")


DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///identity_screening.db")
APPEAL_BASE_URL = os.getenv("APPEAL_BASE_URL", "https://identity.screening.gov/appeal")

# Decision thresholds (overall score out of 100)
APPROVE_THRESHOLD = float(os.getenv("APPROVE_THRESHOLD", "85"))
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", "70"))

# Quality gates
MIN_DOC_DIMENSION = 200     # px - documents below this are unusable
MIN_FACE_DIMENSION = 100    # px - selfies below this are unusable
MAX_IMAGE_SIDE = 1600       # px - larger photos are scaled down before analysis
MIN_STD_DEV = 15.0          # below this the image is blank / solid colour

# Active-liveness (camera head-turn challenge) thresholds
LIVE_MIN_FRAMES = int(os.getenv("LIVE_MIN_FRAMES", "6"))      # fewest usable frames
LIVE_MAX_FRAMES = int(os.getenv("LIVE_MAX_FRAMES", "24"))     # cap work per request
LIVE_FACE_RATIO = float(os.getenv("LIVE_FACE_RATIO", "0.6"))  # frames that must show a face
LIVE_YAW_RANGE_MIN = float(os.getenv("LIVE_YAW_RANGE_MIN", "0.12"))  # head must turn this much
LIVE_IDENTITY_MIN = float(os.getenv("LIVE_IDENTITY_MIN", "0.30"))   # same person across frames
LIVE_MOTION_MIN = float(os.getenv("LIVE_MOTION_MIN", "1.5"))        # frames must not be frozen

# Security
MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_MB", "12")) * 1024 * 1024
OFFICER_API_KEY = os.getenv("OFFICER_API_KEY", "").strip()
PROTECT_READS = _env_flag("PROTECT_READ_ENDPOINTS", False)
VERIFY_RATE_LIMIT = int(os.getenv("VERIFY_RATE_LIMIT_PER_MIN", "20"))
TRUSTED_PROXY_HOPS = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
READ_RATE_LIMIT = int(os.getenv("READ_RATE_LIMIT_PER_MIN", "120"))

# De-duplication
ENABLE_DEDUP = _env_flag("ENABLE_DEDUP", True)
DEDUP_THRESHOLD = float(os.getenv("DEDUP_THRESHOLD", "0.363"))
DEDUP_SCAN_LIMIT = int(os.getenv("DEDUP_SCAN_LIMIT", "5000"))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
)
log = logging.getLogger("identity-screening")

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {},
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# --- Deep face models (OpenCV Zoo, run on CPU via OpenCV's DNN backend) ----
MODEL_DIR = os.getenv(
    "MODEL_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_models"),
)
YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")

# Measured on the test images: real faces score >= 0.847 even when blurred and
# downscaled, spurious boxes <= 0.514.
YUNET_SCORE_THRESHOLD = float(os.getenv("YUNET_SCORE_THRESHOLD", "0.70"))

# Official SFace decision threshold for cosine similarity (same identity).
SFACE_COSINE_THRESHOLD = 0.363
FACE_VERIFIED_SCORE = 70.0      # _cosine_to_score(SFACE_COSINE_THRESHOLD)

_YUNET = None
_SFACE = None

try:
    if os.path.exists(YUNET_PATH):
        _YUNET = cv2.FaceDetectorYN.create(YUNET_PATH, "", (320, 320), YUNET_SCORE_THRESHOLD, 0.3, 5000)
        log.info("YuNet face detector loaded")
except Exception as exc:                                 # pragma: no cover
    log.warning("YuNet unavailable: %s", exc)
    _YUNET = None

try:
    if os.path.exists(SFACE_PATH):
        _SFACE = cv2.FaceRecognizerSF.create(SFACE_PATH, "")
        log.info("SFace recogniser loaded")
except Exception as exc:                                 # pragma: no cover
    log.warning("SFace unavailable: %s", exc)
    _SFACE = None

DEDUP_ACTIVE = ENABLE_DEDUP and _SFACE is not None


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
    detected_id_type = Column(String(50), nullable=True)
    faces_detected_document = Column(Integer, nullable=True)
    faces_detected_selfie = Column(Integer, nullable=True)
    appeal_url = Column(String(255), nullable=True)
    created_at = Column(DateTime, default=datetime.datetime.utcnow)

    # 1:N de-duplication
    face_embedding = Column(LargeBinary, nullable=True)       # float32[128]
    duplicate_of = Column(String(36), nullable=True)          # earlier submission id
    duplicate_similarity = Column(Float, nullable=True)

    # Officer review workflow
    final_decision = Column(String(20), nullable=True)        # officer override
    reviewed_by = Column(String(64), nullable=True)
    reviewed_at = Column(DateTime, nullable=True)
    review_notes = Column(Text, nullable=True)

    def as_dict(self, include_embedding=False):
        data = {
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
            "detected_id_type": self.detected_id_type,
            "faces_detected_document": self.faces_detected_document,
            "faces_detected_selfie": self.faces_detected_selfie,
            "appeal_url": self.appeal_url,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "duplicate_of": self.duplicate_of,
            "duplicate_similarity": self.duplicate_similarity,
            "final_decision": self.final_decision,
            "effective_decision": self.final_decision or self.decision,
            "reviewed_by": self.reviewed_by,
            "reviewed_at": self.reviewed_at.isoformat() if self.reviewed_at else None,
            "review_notes": self.review_notes,
            "review_state": "REVIEWED" if self.final_decision else (
                "AWAITING_REVIEW" if self.decision == "REVIEW" else "AUTO_CLOSED"),
        }
        if include_embedding:
            data["has_face_embedding"] = self.face_embedding is not None
        return data


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    submission_id = Column(String(36), nullable=False)
    action = Column(String(100), nullable=False)
    status = Column(String(50), nullable=False)
    actor = Column(String(64), nullable=True)
    detail = Column(Text, nullable=True)
    timestamp = Column(DateTime, default=datetime.datetime.utcnow)

    def as_dict(self):
        return {
            "id": self.id,
            "submission_id": self.submission_id,
            "action": self.action,
            "status": self.status,
            "actor": self.actor,
            "detail": self.detail,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
        }


def _ensure_schema():
    """Create tables, and additively migrate older databases (SQLite will not
    alter schemas on its own)."""
    Base.metadata.create_all(bind=engine)
    inspector = inspect(engine)
    tables = inspector.get_table_names()

    additions = {
        "verification_submissions": {
            "face_match_score": "FLOAT",
            "ocr_confidence": "FLOAT",
            "masked_id_number": "VARCHAR(64)",
            "detected_id_type": "VARCHAR(50)",
            "faces_detected_document": "INTEGER",
            "faces_detected_selfie": "INTEGER",
            "face_embedding": "BLOB",
            "duplicate_of": "VARCHAR(36)",
            "duplicate_similarity": "FLOAT",
            "final_decision": "VARCHAR(20)",
            "reviewed_by": "VARCHAR(64)",
            "reviewed_at": "DATETIME",
            "review_notes": "TEXT",
        },
        "audit_logs": {
            "actor": "VARCHAR(64)",
            "detail": "TEXT",
        },
    }

    with engine.begin() as conn:
        for table, columns in additions.items():
            if table not in tables:
                continue
            existing = {c["name"] for c in inspector.get_columns(table)}
            for column, sql_type in columns.items():
                if column not in existing:
                    conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {column} {sql_type}"))
                    log.info("migrated: added %s.%s", table, column)


_ensure_schema()

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
CORS(app, resources={r"/*": {"origins": os.getenv("CORS_ORIGINS", "*")}})


# --------------------------------------------------------------------------
# Security: rate limiting + API key
# --------------------------------------------------------------------------

_rate_buckets = defaultdict(deque)
_RATE_BUCKET_CAP = 10_000


def _client_ip():
    """X-Forwarded-For can be forged by the caller, so it is ignored unless
    TRUSTED_PROXY_HOPS says how many proxies append to it; the address is then
    counted from the right, where the trusted entries are."""
    if TRUSTED_PROXY_HOPS > 0:
        hops = [h.strip() for h in
                request.headers.get("X-Forwarded-For", "").split(",") if h.strip()]
        if len(hops) >= TRUSTED_PROXY_HOPS:
            return hops[-TRUSTED_PROXY_HOPS]
    return request.remote_addr or "unknown"


def _rate_limit_ok(bucket_key, max_per_minute):
    """Fixed-memory sliding window. Single-worker deployment, so in-process
    state is authoritative; behind multiple workers use a shared store."""
    now = time.monotonic()
    window = 60.0
    queue = _rate_buckets[bucket_key]
    while queue and queue[0] <= now - window:
        queue.popleft()
    if not queue and len(_rate_buckets) > _RATE_BUCKET_CAP:
        for stale_key in [k for k, v in list(_rate_buckets.items()) if not v][:1000]:
            _rate_buckets.pop(stale_key, None)
    if len(queue) >= max_per_minute:
        return False, int(window - (now - queue[0])) + 1
    queue.append(now)
    return True, 0


def rate_limited(max_per_minute):
    def decorator(view):
        @functools.wraps(view)
        def wrapper(*args, **kwargs):
            ok, retry_after = _rate_limit_ok(f"{view.__name__}:{_client_ip()}", max_per_minute)
            if not ok:
                log.warning("rate limit hit: %s by %s", view.__name__, _client_ip())
                response = jsonify({
                    "error": "Rate limit exceeded",
                    "limit_per_minute": max_per_minute,
                    "retry_after_seconds": retry_after,
                })
                response.status_code = 429
                response.headers["Retry-After"] = str(retry_after)
                return response
            return view(*args, **kwargs)
        return wrapper
    return decorator


def require_officer_key(always):
    """Protect an officer endpoint with the X-API-Key header.

    always=True  -> the endpoint is unusable unless OFFICER_API_KEY is set
                    (used for anything that mutates a decision).
    always=False -> only enforced when OFFICER_API_KEY is configured, so a
                    read-only demo works out of the box.
    """
    def decorator(view):
        @functools.wraps(view)
        def wrapper(*args, **kwargs):
            if not OFFICER_API_KEY:
                if always:
                    return jsonify({
                        "error": "Officer review is not configured on this deployment",
                        "detail": "Set the OFFICER_API_KEY environment variable to enable it.",
                    }), 503
                if not PROTECT_READS:
                    return view(*args, **kwargs)
                return jsonify({"error": "Read endpoints are protected but no API key is set"}), 503

            supplied = request.headers.get("X-API-Key", "")
            # Constant-time comparison: do not leak the key through timing.
            if not supplied or not hmac.compare_digest(supplied, OFFICER_API_KEY):
                log.warning("rejected officer request to %s from %s",
                            request.path, _client_ip())
                return jsonify({"error": "Invalid or missing X-API-Key"}), 401
            g.officer_authenticated = True
            return view(*args, **kwargs)
        return wrapper
    return decorator


@app.errorhandler(413)
def payload_too_large(_error):
    return jsonify({
        "error": "Payload too large",
        "max_megabytes": MAX_CONTENT_LENGTH // (1024 * 1024),
        "detail": "Compress the images or reduce their resolution before submitting.",
    }), 413


@app.errorhandler(404)
def not_found(_error):
    return jsonify({"error": "Not found", "path": request.path}), 404


@app.errorhandler(500)
def internal_error(error):                               # pragma: no cover
    log.exception("unhandled error: %s", error)
    return jsonify({"error": "Internal server error"}), 500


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
        image = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if image is None:
            return None
        scale = MAX_IMAGE_SIDE / max(image.shape[:2])
        if scale < 1:
            image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return image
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


# --------------------------------------------------------------------------
# Face detection, embedding and matching
# --------------------------------------------------------------------------

def detect_faces(image):
    """Detect faces, best engine first.

    Returns (faces, engine) where each face is
        {"box": (x, y, w, h), "row": <YuNet row or None>, "confidence": float}
    The YuNet row carries the 5 landmarks that SFace needs to align the crop.
    """
    if image is None:
        return [], "none"

    height, width = image.shape[:2]

    if _YUNET is not None:
        try:
            _YUNET.setInputSize((width, height))
            _, faces = _YUNET.detect(image)
            if faces is not None and len(faces):
                detected = [{
                    "box": (max(0, int(row[0])), max(0, int(row[1])),
                            int(row[2]), int(row[3])),
                    "row": row,
                    "confidence": round(float(row[14]), 4),
                } for row in faces]
                detected.sort(key=lambda d: d["box"][2] * d["box"][3], reverse=True)
                return detected, "yunet"
            # YuNet ran and found nothing. Do not let the weaker Haar detector
            # overrule it: that would silently downgrade the 1:1 match too.
            return [], "yunet"
        except Exception as exc:
            log.warning("YuNet detection failed, falling back to Haar: %s", exc)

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


def compute_embedding(image, face):
    """SFace 128-d embedding for a detected face, or None."""
    if _SFACE is None or not face or face.get("row") is None:
        return None
    try:
        aligned = _SFACE.alignCrop(image, face["row"])
        return _SFACE.feature(aligned)
    except Exception as exc:
        log.warning("embedding failed: %s", exc)
        return None


def cosine_similarity(feat_a, feat_b):
    """Cosine similarity between two SFace feature vectors."""
    a = np.asarray(feat_a, dtype=np.float32).ravel()
    b = np.asarray(feat_b, dtype=np.float32).ravel()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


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
    """Map cosine similarity onto an explainable 0-100 scale, calibrated so the
    official same-identity threshold (0.363) lands exactly on 70 - the value
    the risk engine treats as 'verified'."""
    if cosine >= SFACE_COSINE_THRESHOLD:
        span = max(1e-6, 1.0 - SFACE_COSINE_THRESHOLD)
        return 70.0 + ((cosine - SFACE_COSINE_THRESHOLD) / span) * 30.0
    return max(0.0, (cosine / SFACE_COSINE_THRESHOLD) * 70.0)


def _match_faces_classical(doc_face, selfie_face):
    """Fallback 1:1 comparison when the SFace model is unavailable."""
    if doc_face is None or selfie_face is None:
        return 0.0, {"method": "unavailable", "is_deep_model": False}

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


def match_faces(doc_image, doc_face, selfie_image, selfie_face,
                doc_embedding=None, selfie_embedding=None):
    """1:1 face verification, preferring SFace embeddings."""
    if not doc_face or not selfie_face:
        return 0.0, {"method": "unavailable", "is_deep_model": False}

    if doc_embedding is not None and selfie_embedding is not None:
        cosine = cosine_similarity(doc_embedding, selfie_embedding)
        return round(_cosine_to_score(cosine), 2), {
            "method": "SFace 128-d embedding, cosine similarity",
            "is_deep_model": True,
            "cosine_similarity": round(cosine, 4),
            "same_identity_threshold": SFACE_COSINE_THRESHOLD,
            "identity_verified": bool(cosine >= SFACE_COSINE_THRESHOLD),
            "embedding_dimensions": int(np.asarray(doc_embedding).size),
        }

    score, breakdown = _match_faces_classical(
        crop_normalised_face(doc_image, doc_face["box"]),
        crop_normalised_face(selfie_image, selfie_face["box"]),
    )
    breakdown["fallback_reason"] = (
        "SFace model not loaded" if _SFACE is None else "No facial landmarks available"
    )
    return score, breakdown


# --------------------------------------------------------------------------
# 1:N de-duplication
# --------------------------------------------------------------------------

def find_duplicate_faces(db, embedding, id_type=None, masked_id=None,
                         threshold=None, max_hits=5):
    """Search stored face embeddings for the submitted face.

    Catches one person enrolling under several identities - the fraud pattern
    a 1:1 check alone cannot see.

    Only trustworthy records are searched: the selfie must have matched its own
    document, and the record must not itself be a flagged duplicate or refused
    by an officer. Otherwise a failed impostor attempt would leave a false
    face/ID pairing behind that later gets the real person rejected.
    """
    if embedding is None or not DEDUP_ACTIVE:
        return []

    threshold = DEDUP_THRESHOLD if threshold is None else threshold
    probe = np.asarray(embedding, dtype=np.float32).ravel()
    probe_norm = float(np.linalg.norm(probe))
    if probe_norm == 0.0:
        return []

    rows = (db.query(VerificationSubmission)
              .filter(VerificationSubmission.face_embedding.isnot(None),
                      VerificationSubmission.face_match_score >= FACE_VERIFIED_SCORE,
                      VerificationSubmission.duplicate_of.is_(None),
                      or_(VerificationSubmission.final_decision.is_(None),
                          VerificationSubmission.final_decision != "REJECTED"))
              .order_by(VerificationSubmission.created_at.desc())
              .limit(DEDUP_SCAN_LIMIT).all())

    hits = []
    for row in rows:
        try:
            stored = np.frombuffer(row.face_embedding, dtype=np.float32)
        except Exception:
            continue
        if stored.size != probe.size:
            continue
        denom = probe_norm * float(np.linalg.norm(stored))
        if denom == 0.0:
            continue
        cosine = float(np.dot(probe, stored) / denom)
        if cosine < threshold:
            continue

        # The same face is only fraud when it holds two DIFFERENT numbers of
        # the SAME kind of ID. Owning both a passport and an Aadhaar is normal,
        # and an unreadable number proves nothing: both go to an officer.
        if not (row.masked_id_number and masked_id and row.detected_id_type and id_type):
            relationship = "unknown_identity"
        elif row.detected_id_type != id_type:
            relationship = "other_document_type"
        elif row.masked_id_number == masked_id:
            relationship = "same_identity"
        else:
            relationship = "different_identity"

        hits.append({
            "submission_id": row.id,
            "cosine_similarity": round(cosine, 4),
            "document_type": row.document_type,
            "masked_id_number": row.masked_id_number,
            "decision": row.final_decision or row.decision,
            "created_at": row.created_at.isoformat() if row.created_at else None,
            "relationship": relationship,
        })

    # Conflicts first, so repeat applications can never push one off the list.
    hits.sort(key=lambda h: (h["relationship"] != "different_identity",
                             -h["cosine_similarity"]))
    return hits[:max_hits]


# --------------------------------------------------------------------------
# OCR + privacy masking
# --------------------------------------------------------------------------

ID_PATTERNS = {
    # Exactly 12 digits: a neighbouring group (a birth year, a 16-digit VID)
    # must not be absorbed into the number.
    "AADHAAR": re.compile(r"(?<!\d)(?<!\d )[2-9]\d{3} ?\d{4} ?\d{4}(?! ?\d)"),
    "PASSPORT": re.compile(r"\b([A-PR-WY][0-9]{7})\b"),
    "VOTER_ID": re.compile(r"\b([A-Z]{3}[0-9]{7})\b"),
    "DRIVING_LICENSE": re.compile(r"\b([A-Z]{2}[-\s]?\d{2}[-\s]?\d{4}[-\s]?\d{7})\b"),
}


_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def aadhaar_checksum_ok(value):
    """Verhoeff check digit, as used by Aadhaar. It catches every single-digit
    OCR misread, which would otherwise look like a second identity."""
    digits = re.sub(r"\D", "", value)
    check = 0
    for position, digit in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[position % 8][int(digit)]]
    return len(digits) == 12 and check == 0


def mask_identifier(kind, raw_value):
    """Mask a detected identifier so full PII never leaves the service."""
    digits_only = re.sub(r"[^A-Za-z0-9]", "", raw_value)
    if len(digits_only) <= 4:
        return "X" * len(digits_only)
    tail = digits_only[-4:]
    if kind == "AADHAAR":
        return f"XXXX-XXXX-{tail}"
    return f"{'X' * (len(digits_only) - 4)}{tail}"


@functools.lru_cache(maxsize=1)      # spawns a process, and cannot change at runtime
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
    # Keep line breaks: joining lines would fuse unrelated numbers together.
    lines = [" ".join(line.split()) for line in raw_text.upper().splitlines()]

    result["ocr_available"] = True
    result["characters_read"] = len(cleaned)
    result["words_read"] = len(words)
    # Confidence proxy: how much legible text the engine actually recovered.
    result["ocr_confidence"] = round(min(99.0, len(words) * 4.0), 2)

    search_order = ([declared_type] if declared_type in ID_PATTERNS else []) + \
                   [k for k in ID_PATTERNS if k != declared_type]
    for kind in search_order:
        match = next((m for m in map(ID_PATTERNS[kind].search, lines) if m), None)
        if match and kind == "AADHAAR" and not aadhaar_checksum_ok(match.group(0)):
            result["note"] = "Aadhaar number failed its checksum (misread or invalid)"
            continue
        if match:
            result["detected_id_type"] = kind
            result["masked_id_number"] = mask_identifier(kind, match.group(0))
            result["id_format_valid"] = True
            break

    if result["id_format_valid"]:
        result["note"] = ""
    elif not result["note"]:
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

    score -= 8.0 * len(issues)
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

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    saturation = float(np.mean(hsv[:, :, 1]))
    colour_component = min(100.0, (saturation / 90.0) * 100.0)
    if saturation < 25:
        notes.append("Very low colour saturation - possible printed or screen replay")

    if len(faces) > 1:
        notes.append(f"{len(faces)} faces detected - only the largest was screened")

    score = (0.40 * focus_component) + (0.25 * detail_component) + (0.35 * colour_component)
    score -= 10.0 * len(issues)
    return round(max(0.0, min(99.0, score)), 2), notes


# --------------------------------------------------------------------------
# Active liveness - a camera "turn your head" challenge
# --------------------------------------------------------------------------

def yaw_proxy(row):
    """A yaw (left/right head-turn) estimate from YuNet's 5 landmarks.

    Uses the nose position relative to the midpoint between the eyes, scaled by
    the inter-eye distance. A flat photo moved in front of the camera keeps this
    value roughly constant - only a real 3-D head turn shifts the nose relative
    to the eyes - which is what makes it a (modest) liveness cue. Returns None
    when the landmarks are missing or degenerate.
    """
    if row is None or len(row) < 10:
        return None
    rex, rey, lex, ley, nx, ny = (float(row[i]) for i in range(4, 10))
    inter = abs(lex - rex)
    if inter < 1e-3:
        return None
    return (nx - (rex + lex) / 2.0) / inter


def analyse_live_frames(frames_b64):
    """Score an active-liveness burst of selfie frames from the camera.

    Confirms that across the burst a single face stayed visible, the frames were
    not frozen, and the head genuinely turned (a 3-D cue a static photo fails),
    then picks the most frontal frame for the 1:1 document match. Returns a dict
    the /verify/live route consumes.

    NOTE: this is an *active* liveness heuristic, not a trained anti-spoofing
    model. It raises the bar against a held-up still photo but a determined
    attacker moving a photo or replaying video can still defeat it.
    """
    imgs = []
    for frame in frames_b64[:LIVE_MAX_FRAMES]:
        img = decode_base64_image(frame)
        if img is not None:
            imgs.append(img)

    detail = {"frames_received": len(frames_b64), "frames_decoded": len(imgs)}
    blank = {
        "ok": False, "blocking": [], "notes": [], "liveness_score": 0.0,
        "best_embedding": None, "best_face_img": imgs[-1] if imgs else None,
        "best_face": None, "best_face_count": 0, "best_quality": {}, "detail": detail,
    }
    if len(imgs) < LIVE_MIN_FRAMES:
        blank["blocking"] = ["Liveness: not enough camera frames were captured"]
        return blank

    grays = [cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (96, 96)) for im in imgs]
    per = []
    for i, im in enumerate(imgs):
        faces, _ = detect_faces(im)
        if faces and faces[0].get("row") is not None:
            face = faces[0]
            per.append({
                "emb": compute_embedding(im, face),
                "yaw": yaw_proxy(face["row"]),
                "conf": face["confidence"] or 0.0,
                "face": face, "img": im, "count": len(faces),
            })

    face_ratio = len(per) / len(imgs)
    detail["frames_with_face"] = len(per)
    detail["face_ratio"] = round(face_ratio, 2)

    blocking, notes = [], []
    if len(per) < LIVE_MIN_FRAMES or face_ratio < LIVE_FACE_RATIO:
        blocking.append("Liveness: a face was not steadily visible during the check")

    motions = [float(np.mean(np.abs(grays[k].astype(np.int16) - grays[k - 1].astype(np.int16))))
               for k in range(1, len(grays))]
    median_motion = float(np.median(motions)) if motions else 0.0
    detail["median_frame_motion"] = round(median_motion, 2)

    ref = max(per, key=lambda p: p["conf"]) if per else None
    min_cos = 1.0
    if ref and ref["emb"] is not None:
        for p in per:
            if p["emb"] is not None:
                min_cos = min(min_cos, cosine_similarity(ref["emb"], p["emb"]))
    detail["identity_min_cosine"] = round(min_cos, 3)

    yaws = [p["yaw"] for p in per if p["yaw"] is not None]
    yaw_range = (max(yaws) - min(yaws)) if len(yaws) >= 2 else 0.0
    detail["head_yaw_range"] = round(yaw_range, 3)

    if per and min_cos < LIVE_IDENTITY_MIN:
        blocking.append("Liveness: a different face appeared during the check")
    head_turned = yaw_range >= LIVE_YAW_RANGE_MIN and median_motion >= LIVE_MOTION_MIN
    if per and not head_turned:
        blocking.append("Liveness: no head movement detected (possible photo or screen replay)")

    frontal = [p for p in per if p["emb"] is not None and p["yaw"] is not None]
    best = (min(frontal, key=lambda p: (abs(p["yaw"]), -p["conf"]))
            if frontal else (ref if ref and ref["emb"] is not None else None))

    movement_score = max(0.0, min(1.0, yaw_range / 0.35)) * 100.0
    consistency_score = max(0.0, min(1.0, (min_cos - 0.2) / 0.4)) * 100.0 if per else 0.0
    presence_score = face_ratio * 100.0
    liveness_score = round(
        0.50 * movement_score + 0.30 * consistency_score + 0.20 * presence_score, 2)
    if blocking:
        liveness_score = min(liveness_score, 35.0)
    detail["components"] = {
        "movement": round(movement_score, 1),
        "identity_consistency": round(consistency_score, 1),
        "face_presence": round(presence_score, 1),
    }

    best_img = best["img"] if best else imgs[-1]
    _, best_quality, _ = assess_image_quality(best_img, MIN_FACE_DIMENSION)
    return {
        "ok": not blocking, "blocking": blocking, "notes": notes,
        "liveness_score": liveness_score,
        "best_embedding": best["emb"] if best else None,
        "best_face_img": best_img,
        "best_face": best["face"] if best else None,
        "best_face_count": best["count"] if best else 0,
        "best_quality": best_quality, "detail": detail,
    }


UNRESOLVED_RELATIONSHIPS = ("unknown_identity", "other_document_type")


def evaluate_risk(document_score, liveness_score, face_match_score,
                  blocking_issues, duplicate_hits, face_verified):
    """Weighted multi-factor decision."""
    if blocking_issues:
        return 0.0, "REJECTED", "Submission rejected at intake: " + "; ".join(blocking_issues)

    overall = round(
        (0.40 * document_score) + (0.25 * liveness_score) + (0.35 * face_match_score), 2
    )

    # Good image quality must never compensate for the wrong face, and the
    # correlation fallback is too weak to approve anyone on its own.
    if not face_verified:
        if overall >= REVIEW_THRESHOLD:
            return overall, "REVIEW", (
                "The selfie was not confirmed as the person on the document. "
                "Referred to an officer.")
        return overall, "REJECTED", (
            "The selfie was not confirmed as the person on the document.")

    # A face already enrolled under a DIFFERENT identity outranks a good score.
    conflicting = [h for h in duplicate_hits if h.get("relationship") == "different_identity"]
    if conflicting:
        best = conflicting[0]
        return overall, "REJECTED", (
            f"Duplicate identity detected: this face already appears on submission "
            f"{best['submission_id'][:8]} ({best['document_type']}, ID "
            f"{best['masked_id_number'] or 'unknown'}) at cosine "
            f"{best['cosine_similarity']}. Referred for fraud investigation."
        )

    # Face seen before but the identity could not be confirmed either way -
    # a human decides, rather than the system guessing.
    unknown = [h for h in duplicate_hits
               if h.get("relationship") in UNRESOLVED_RELATIONSHIPS]
    if unknown and overall >= REVIEW_THRESHOLD:
        best = unknown[0]
        return overall, "REVIEW", (
            f"This face matches earlier submission {best['submission_id'][:8]} at cosine "
            f"{best['cosine_similarity']}, but the two ID numbers cannot be compared "
            f"(unreadable, or different kinds of document). Referred to an officer."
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


def _persist_screening(*, submission_id, user_id, declared_type, doc_faces,
                       doc_embedding, selfie_embedding, selfie_face_count,
                       document_score, liveness_score, face_match_score, face_verified,
                       ocr, blocking):
    """Run de-duplication + the risk decision and persist the submission.

    Shared by /verify/identity and /verify/live so both go through exactly one
    copy of the de-dup, decision and database-write logic. Returns
    (result_dict, None) on success or (None, flask_error_response) on failure.
    """
    db = SessionLocal()
    try:
        duplicate_hits = []
        if not blocking and face_verified:
            duplicate_hits = find_duplicate_faces(
                db, selfie_embedding, ocr["detected_id_type"], ocr["masked_id_number"])

        overall, decision, reason = evaluate_risk(
            document_score, liveness_score, face_match_score, blocking, duplicate_hits,
            face_verified)

        conflicting = [h for h in duplicate_hits
                       if h.get("relationship") == "different_identity"]
        unresolved = [h for h in duplicate_hits
                      if h.get("relationship") in UNRESOLVED_RELATIONSHIPS]
        appeal_url = f"{APPEAL_BASE_URL}/{submission_id}"

        db.add(VerificationSubmission(
            id=submission_id,
            user_id=user_id,
            document_type=declared_type,
            document_score=document_score,
            liveness_score=liveness_score,
            face_match_score=face_match_score,
            ocr_confidence=ocr["ocr_confidence"],
            overall_risk_score=overall,
            decision=decision,
            decision_reason=reason,
            masked_id_number=ocr["masked_id_number"],
            detected_id_type=ocr["detected_id_type"],
            faces_detected_document=len(doc_faces),
            faces_detected_selfie=selfie_face_count,
            appeal_url=appeal_url,
            face_embedding=(
                np.asarray(selfie_embedding, dtype=np.float32).tobytes()
                if (selfie_embedding is not None and DEDUP_ACTIVE) else None
            ),
            duplicate_of=conflicting[0]["submission_id"] if conflicting else None,
            duplicate_similarity=conflicting[0]["cosine_similarity"] if conflicting else None,
        ))
        db.add(AuditLog(
            submission_id=submission_id,
            action=f"VERIFICATION_{decision}",
            status="COMMITTED",
            actor="system",
            detail=reason,
        ))
        if conflicting:
            db.add(AuditLog(
                submission_id=submission_id,
                action="DUPLICATE_IDENTITY_FLAGGED",
                status="ESCALATED",
                actor="system",
                detail=(f"Matches {conflicting[0]['submission_id']} at cosine "
                        f"{conflicting[0]['cosine_similarity']}"),
            ))
        db.commit()
    except Exception as exc:
        db.rollback()
        log.exception("failed to persist submission")
        return None, (jsonify({"error": f"Could not persist submission: {exc}"}), 500)
    finally:
        db.close()

    return {
        "overall": overall, "decision": decision, "reason": reason,
        "duplicate_hits": duplicate_hits, "conflicting": conflicting,
        "unresolved": unresolved, "appeal_url": appeal_url,
    }, None


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({
        "status": "healthy",
        "service": "identity-screening-api",
        "version": "3.0.0",
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "capabilities": {
            "face_detector": "yunet" if _YUNET is not None else (
                "haar" if not _FACE_CASCADE.empty() else "none"),
            "face_matcher": "sface-embeddings" if _SFACE is not None else "classical-correlation",
            "deep_face_models_loaded": bool(_YUNET is not None and _SFACE is not None),
            "active_liveness": bool(_YUNET is not None),
            "deduplication": DEDUP_ACTIVE,
            "ocr": tesseract_available(),
            "officer_review": bool(OFFICER_API_KEY),
            "opencv_version": cv2.__version__,
        },
        "limits": {
            "max_upload_megabytes": MAX_CONTENT_LENGTH // (1024 * 1024),
            "verify_requests_per_minute": VERIFY_RATE_LIMIT,
            "read_requests_per_minute": READ_RATE_LIMIT,
        },
    }), 200


@app.route("/api/v1/verify/identity", methods=["POST"])
@rate_limited(VERIFY_RATE_LIMIT)
def verify_identity():
    started = time.monotonic()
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
    selfie_ok, selfie_quality, selfie_issues = assess_image_quality(
        selfie_img, MIN_FACE_DIMENSION)

    blocking = []
    for issue in doc_issues:
        if "blank" in issue or "Resolution too low" in issue:
            blocking.append(f"Document: {issue}")
    for issue in selfie_issues:
        if "blank" in issue or "Resolution too low" in issue:
            blocking.append(f"Selfie: {issue}")

    # --- Stage 2: face detection, embeddings, 1:1 match ---------------------
    doc_faces, doc_engine = detect_faces(doc_img)
    selfie_faces, selfie_engine = detect_faces(selfie_img)

    if not selfie_faces:
        blocking.append("Selfie: no human face detected")
    if not doc_faces:
        blocking.append("Document: no photograph detected on the ID")

    doc_embedding = compute_embedding(doc_img, doc_faces[0]) if doc_faces else None
    selfie_embedding = compute_embedding(selfie_img, selfie_faces[0]) if selfie_faces else None

    face_match_score, face_breakdown = 0.0, {"method": "not run", "is_deep_model": False}
    if doc_faces and selfie_faces:
        face_match_score, face_breakdown = match_faces(
            doc_img, doc_faces[0], selfie_img, selfie_faces[0],
            doc_embedding, selfie_embedding,
        )

    # Only an embedding match counts as verified (absent on the fallback path).
    face_verified = face_breakdown.get("identity_verified") is True

    # --- Stage 3: OCR + document forensics ----------------------------------
    ocr = extract_document_text(doc_img, declared_type)
    document_score = score_document(doc_ok, doc_quality, doc_issues, ocr)
    liveness_score, liveness_notes = score_liveness(
        selfie_ok, selfie_quality, selfie_issues, selfie_faces, selfie_img
    )

    # --- Stage 4 + 5: 1:N de-duplication, risk decision, persistence --------
    submission_id = str(uuid.uuid4())
    persisted, error = _persist_screening(
        submission_id=submission_id, user_id=payload.get("user_id", "guest"),
        declared_type=declared_type, doc_faces=doc_faces, doc_embedding=doc_embedding,
        selfie_embedding=selfie_embedding, selfie_face_count=len(selfie_faces),
        document_score=document_score, liveness_score=liveness_score,
        face_match_score=face_match_score, face_verified=face_verified,
        ocr=ocr, blocking=blocking,
    )
    if error:
        return error
    overall, decision, reason = persisted["overall"], persisted["decision"], persisted["reason"]
    duplicate_hits = persisted["duplicate_hits"]
    conflicting, unresolved = persisted["conflicting"], persisted["unresolved"]
    appeal_url = persisted["appeal_url"]

    passed, failed = [], []
    (passed if not blocking else failed).append("Intake quality gate")
    (passed if face_verified else failed).append("1:1 face verification")
    (passed if liveness_score >= 60 else failed).append("Passive liveness")
    (passed if ocr["id_format_valid"] else failed).append("ID number format validation")
    (failed if conflicting else passed).append("1:N duplicate-identity screening")

    dedup_warnings = []
    if unresolved:
        dedup_warnings.append(
            f"Face matches {len(unresolved)} earlier submission(s) whose ID number "
            f"cannot be compared with this one"
        )

    elapsed_ms = int((time.monotonic() - started) * 1000)
    log.info("verification %s -> %s (overall %.2f, face %.2f, %d ms)",
             submission_id[:8], decision, overall, face_match_score, elapsed_ms)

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
        "duplicate_screening": {
            "enabled": DEDUP_ACTIVE,
            "threshold": DEDUP_THRESHOLD,
            "matches_found": len(duplicate_hits),
            "conflicting_identity": bool(conflicting),
            "unresolved_identity": bool(unresolved),
            "matches": duplicate_hits,
        },
        "ocr_data": ocr,
        "image_quality": {"document": doc_quality, "selfie": selfie_quality},
        "reasoning": {
            "passed_checks": passed,
            "failed_checks": failed,
            "warnings": doc_issues + selfie_issues + liveness_notes + dedup_warnings,
            "blocking_issues": blocking,
        },
        "appeal_url": appeal_url,
        "processing_time_ms": elapsed_ms,
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }), 200


@app.route("/api/v1/verify/live", methods=["POST"])
@rate_limited(VERIFY_RATE_LIMIT)
def verify_live():
    """Real-time verification: an active-liveness camera burst vs. the document.

    Body: {"document": {"type", "file"}, "biometric": {"frames": [dataURL, ...]}}
    The frames are a short head-turn capture from the browser camera.
    """
    started = time.monotonic()
    payload = request.get_json(silent=True) or {}
    document = payload.get("document") or {}
    biometric = payload.get("biometric") or {}

    doc_b64 = document.get("file")
    frames = biometric.get("frames")
    if not doc_b64 or not isinstance(frames, list) or len(frames) < LIVE_MIN_FRAMES:
        return jsonify({"error": (
            f"A document image and at least {LIVE_MIN_FRAMES} camera frames are required")}), 422

    doc_img = decode_base64_image(doc_b64)
    if doc_img is None:
        return jsonify({"error": "Invalid or unreadable document image"}), 422

    declared_type = str(document.get("type", "PASSPORT")).upper()

    # --- Stage 1: active-liveness analysis of the camera burst --------------
    live = analyse_live_frames(frames)
    selfie_embedding = live["best_embedding"]
    selfie_face = live["best_face"]
    selfie_img = live["best_face_img"]
    selfie_quality = live["best_quality"]

    # --- Stage 2: document quality + faces ----------------------------------
    doc_ok, doc_quality, doc_issues = assess_image_quality(doc_img, MIN_DOC_DIMENSION)
    blocking = list(live["blocking"])
    for issue in doc_issues:
        if "blank" in issue or "Resolution too low" in issue:
            blocking.append(f"Document: {issue}")

    doc_faces, doc_engine = detect_faces(doc_img)
    if not doc_faces:
        blocking.append("Document: no photograph detected on the ID")
    if live["best_face_count"] == 0 and not any("steadily visible" in b for b in blocking):
        blocking.append("Selfie: no human face detected in the live capture")

    doc_embedding = compute_embedding(doc_img, doc_faces[0]) if doc_faces else None

    # --- Stage 3: 1:1 match (best frontal live frame vs. document) ----------
    face_match_score, face_breakdown = 0.0, {"method": "not run", "is_deep_model": False}
    if doc_faces and selfie_face:
        face_match_score, face_breakdown = match_faces(
            doc_img, doc_faces[0], selfie_img, selfie_face,
            doc_embedding, selfie_embedding,
        )
    face_verified = face_breakdown.get("identity_verified") is True

    # --- Stage 4: OCR + scores ----------------------------------------------
    ocr = extract_document_text(doc_img, declared_type)
    document_score = score_document(doc_ok, doc_quality, doc_issues, ocr)
    liveness_score = live["liveness_score"]

    # --- Stage 5 + 6: de-dup, decision, persistence -------------------------
    submission_id = str(uuid.uuid4())
    persisted, error = _persist_screening(
        submission_id=submission_id, user_id=payload.get("user_id", "guest"),
        declared_type=declared_type, doc_faces=doc_faces, doc_embedding=doc_embedding,
        selfie_embedding=selfie_embedding, selfie_face_count=live["best_face_count"],
        document_score=document_score, liveness_score=liveness_score,
        face_match_score=face_match_score, face_verified=face_verified,
        ocr=ocr, blocking=blocking,
    )
    if error:
        return error
    overall, decision, reason = persisted["overall"], persisted["decision"], persisted["reason"]
    duplicate_hits = persisted["duplicate_hits"]
    conflicting, unresolved = persisted["conflicting"], persisted["unresolved"]
    appeal_url = persisted["appeal_url"]

    passed, failed = [], []
    (passed if not blocking else failed).append("Intake quality gate")
    (passed if face_verified else failed).append("1:1 face verification")
    (passed if live["ok"] else failed).append("Active liveness (head-turn challenge)")
    (passed if ocr["id_format_valid"] else failed).append("ID number format validation")
    (failed if conflicting else passed).append("1:N duplicate-identity screening")

    dedup_warnings = []
    if unresolved:
        dedup_warnings.append(
            f"Face matches {len(unresolved)} earlier submission(s) whose ID number "
            f"cannot be compared with this one")

    elapsed_ms = int((time.monotonic() - started) * 1000)
    log.info("live verification %s -> %s (overall %.2f, face %.2f, liveness %.2f, %d ms)",
             submission_id[:8], decision, overall, face_match_score, liveness_score, elapsed_ms)

    return jsonify({
        "submission_id": submission_id,
        "decision": decision,
        "reason": reason,
        "verification_mode": "live-active-liveness",
        "metrics": {
            "document_authenticity_score": document_score,
            "liveness_score": liveness_score,
            "face_match_score": face_match_score,
            "overall_score": overall,
        },
        "liveness_analysis": live["detail"],
        "face_verification": {
            "faces_on_document": len(doc_faces),
            "faces_on_selfie": live["best_face_count"],
            "detector": doc_engine,
            "document_face_confidence": doc_faces[0]["confidence"] if doc_faces else None,
            **face_breakdown,
        },
        "duplicate_screening": {
            "enabled": DEDUP_ACTIVE,
            "threshold": DEDUP_THRESHOLD,
            "matches_found": len(duplicate_hits),
            "conflicting_identity": bool(conflicting),
            "unresolved_identity": bool(unresolved),
            "matches": duplicate_hits,
        },
        "ocr_data": ocr,
        "image_quality": {"document": doc_quality, "selfie": selfie_quality},
        "reasoning": {
            "passed_checks": passed,
            "failed_checks": failed,
            "warnings": doc_issues + live["notes"] + dedup_warnings,
            "blocking_issues": blocking,
        },
        "appeal_url": appeal_url,
        "processing_time_ms": elapsed_ms,
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }), 200


@app.route("/api/v1/submissions", methods=["GET"])
@rate_limited(READ_RATE_LIMIT)
@require_officer_key(always=False)
def list_submissions():
    """Officer audit queue - newest first."""
    try:
        limit = min(int(request.args.get("limit", 100)), 500)
    except ValueError:
        limit = 100
    decision_filter = request.args.get("decision")
    awaiting = request.args.get("awaiting_review", "").lower() in ("1", "true", "yes")

    db = SessionLocal()
    try:
        query = db.query(VerificationSubmission)
        if decision_filter:
            query = query.filter(VerificationSubmission.decision == decision_filter.upper())
        if awaiting:
            query = query.filter(VerificationSubmission.decision == "REVIEW",
                                 VerificationSubmission.final_decision.is_(None))
        rows = query.order_by(VerificationSubmission.created_at.desc()).limit(limit).all()
        return jsonify([row.as_dict() for row in rows]), 200
    finally:
        db.close()


@app.route("/api/v1/submissions/<submission_id>", methods=["GET"])
@rate_limited(READ_RATE_LIMIT)
@require_officer_key(always=False)
def get_submission(submission_id):
    db = SessionLocal()
    try:
        row = db.query(VerificationSubmission).filter_by(id=submission_id).first()
        if row is None:
            return jsonify({"error": "Submission not found"}), 404
        logs = (db.query(AuditLog)
                  .filter_by(submission_id=submission_id)
                  .order_by(AuditLog.timestamp.asc()).all())
        return jsonify({
            **row.as_dict(include_embedding=True),
            "audit_trail": [entry.as_dict() for entry in logs],
        }), 200
    finally:
        db.close()


@app.route("/api/v1/submissions/<submission_id>/decision", methods=["POST"])
@rate_limited(READ_RATE_LIMIT)
@require_officer_key(always=True)
def officer_decision(submission_id):
    """Record a verification officer's ruling on a screening result.

    The automated decision is never overwritten - the officer's ruling is
    stored alongside it, so the audit trail shows both what the system said
    and what the human decided.
    """
    payload = request.get_json(silent=True) or {}
    decision = str(payload.get("decision", "")).upper().strip()
    officer_id = str(payload.get("officer_id", "")).strip()
    notes = str(payload.get("notes", "")).strip()

    if decision not in ("APPROVED", "REJECTED"):
        return jsonify({
            "error": "decision must be APPROVED or REJECTED",
            "received": decision or None,
        }), 422
    if not officer_id:
        return jsonify({"error": "officer_id is required for the audit trail"}), 422
    if len(notes) > 2000:
        return jsonify({"error": "notes must be 2000 characters or fewer"}), 422

    db = SessionLocal()
    try:
        row = db.query(VerificationSubmission).filter_by(id=submission_id).first()
        if row is None:
            return jsonify({"error": "Submission not found"}), 404
        if row.final_decision:
            return jsonify({
                "error": "This submission has already been reviewed",
                "final_decision": row.final_decision,
                "reviewed_by": row.reviewed_by,
                "reviewed_at": row.reviewed_at.isoformat() if row.reviewed_at else None,
            }), 409

        overridden = decision != row.decision
        row.final_decision = decision
        row.reviewed_by = officer_id[:64]
        row.reviewed_at = datetime.datetime.utcnow()
        row.review_notes = notes or None

        db.add(AuditLog(
            submission_id=submission_id,
            action=f"OFFICER_{decision}",
            status="OVERRIDE" if overridden else "CONFIRMED",
            actor=officer_id[:64],
            detail=notes or f"Officer {decision.lower()} the automated "
                            f"{row.decision.lower()} result.",
        ))
        db.commit()
        log.info("officer %s set %s on %s (automated was %s)",
                 officer_id, decision, submission_id[:8], row.decision)
        return jsonify({
            "submission_id": submission_id,
            "automated_decision": row.decision,
            "final_decision": decision,
            "overrode_system": overridden,
            "reviewed_by": row.reviewed_by,
            "reviewed_at": row.reviewed_at.isoformat(),
        }), 200
    except Exception as exc:
        db.rollback()
        log.exception("officer decision failed")
        return jsonify({"error": f"Could not record decision: {exc}"}), 500
    finally:
        db.close()


@app.route("/api/v1/stats", methods=["GET"])
@rate_limited(READ_RATE_LIMIT)
@require_officer_key(always=False)
def stats():
    """Aggregate counters for the officer dashboard."""
    db = SessionLocal()
    try:
        rows = db.query(VerificationSubmission).all()
        total = len(rows)
        automated = {"APPROVED": 0, "REVIEW": 0, "REJECTED": 0}
        effective = {"APPROVED": 0, "REVIEW": 0, "REJECTED": 0}
        for row in rows:
            automated[row.decision] = automated.get(row.decision, 0) + 1
            final = row.final_decision or row.decision
            effective[final] = effective.get(final, 0) + 1

        awaiting = sum(1 for r in rows if r.decision == "REVIEW" and not r.final_decision)
        duplicates = sum(1 for r in rows if r.duplicate_of)
        overrides = sum(1 for r in rows if r.final_decision and r.final_decision != r.decision)
        avg = round(sum(r.overall_risk_score for r in rows) / total, 2) if total else 0.0

        return jsonify({
            "total_submissions": total,
            "decisions": automated,
            "effective_decisions": effective,
            "pending_review": awaiting,
            "duplicate_identities_flagged": duplicates,
            "officer_overrides": overrides,
            "average_overall_score": avg,
        }), 200
    finally:
        db.close()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    log.info("starting identity-screening-api on port %s", port)
    log.info("  face detector : %s", "yunet" if _YUNET else "haar")
    log.info("  face matcher  : %s", "sface" if _SFACE else "classical")
    log.info("  deduplication : %s", DEDUP_ACTIVE)
    log.info("  ocr           : %s", tesseract_available())
    log.info("  officer review: %s", bool(OFFICER_API_KEY))
    app.run(host="0.0.0.0", port=port, debug=bool(os.getenv("FLASK_DEBUG")))
