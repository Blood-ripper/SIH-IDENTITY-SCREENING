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
  * Heuristic passive-liveness assessment, and a guided live head-turn challenge
    (signed one-use challenge, every step re-measured on the server)
  * Document-type check from the OCR text (an Aadhaar is refused under Passport)
  * Verification report (HTML / CSV / JSON) for the officer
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
import copy
import csv
import threading
import io
import json
import html
import hmac
import time
import uuid
import base64
import hashlib
import secrets
import random
import logging
import datetime
import functools
from collections import OrderedDict, defaultdict, deque

import cv2
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, g, Response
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


def _normalise_database_url(url):
    """Hosting dashboards hand out `postgres://...`; SQLAlchemy 2 only knows
    `postgresql://`, and we want the psycopg2 driver explicitly."""
    url = (url or "").strip()
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg2://" + url[len(prefix):]
    return url


# An empty DATABASE_URL (a dashboard field left blank) counts as "not set".
DATABASE_URL = _normalise_database_url(
    os.getenv("DATABASE_URL") or "sqlite:///identity_screening.db")
IS_SQLITE = DATABASE_URL.startswith("sqlite")
IS_POSTGRES = DATABASE_URL.startswith("postgresql")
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
LIVE_IDENTITY_MIN = float(os.getenv("LIVE_IDENTITY_MIN", "0.30"))   # same person across frames
LIVE_MOTION_MIN = float(os.getenv("LIVE_MOTION_MIN", "1.5"))        # frames must not be frozen
# Guided challenge: centre -> turn -> centre -> turn the other way. Distances are in
# units of the eye-to-eye distance, measured from the centred (baseline) position.
LIVE_TURN_MIN = float(os.getenv("LIVE_TURN_MIN", "0.12"))           # a turn must move at least this far
LIVE_CENTER_TOL = float(os.getenv("LIVE_CENTER_TOL", "0.10"))       # "centred" means within this
LIVE_STEP_MIN_FRAMES = int(os.getenv("LIVE_STEP_MIN_FRAMES", "2"))  # usable frames per step
LIVE_CHALLENGE_TTL = int(os.getenv("LIVE_CHALLENGE_TTL_SEC", "180"))
# Signs the challenge tokens. Random per process unless pinned, so a restart voids
# any challenge that is still outstanding (the page just asks for a new one).
LIVE_CHALLENGE_SECRET = (os.getenv("LIVE_CHALLENGE_SECRET") or "").encode() or secrets.token_bytes(32)
POSE_RATE_LIMIT = int(os.getenv("POSE_RATE_LIMIT_PER_MIN", "400"))      # guided capture polls often
DOCCHECK_RATE_LIMIT = int(os.getenv("DOCCHECK_RATE_LIMIT_PER_MIN", "30"))

# Security
MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_MB", "12")) * 1024 * 1024
OFFICER_API_KEY = os.getenv("OFFICER_API_KEY", "").strip()       # shared key (reads, legacy)
OFFICER_KEY_MIN_LENGTH = 16


def parse_officer_keys(raw):
    """OFFICER_KEYS="OFFICER-01:key,OFFICER-02:key" -> [(officer_id, key), ...].

    One key per officer, so a ruling is attributed by the server and not by
    whatever the person typed. Bad entries are skipped with a loud log line."""
    entries, seen_ids, seen_keys = [], set(), set()
    for part in re.split(r"[,;\n]", raw or ""):
        part = part.strip()
        if not part:
            continue
        officer_id, sep, key = part.partition(":")
        officer_id, key = officer_id.strip(), key.strip()
        if not sep or not re.fullmatch(r"[A-Za-z0-9._@-]{1,64}", officer_id):
            logging.getLogger("identity-screening").error(
                "OFFICER_KEYS: skipped an entry with an unusable officer ID")
            continue
        if len(key) < OFFICER_KEY_MIN_LENGTH or not key.isascii():
            logging.getLogger("identity-screening").error(
                "OFFICER_KEYS: key for %s is shorter than %d characters (or not plain "
                "ASCII); skipped", officer_id, OFFICER_KEY_MIN_LENGTH)
            continue
        if officer_id in seen_ids or key in seen_keys:
            logging.getLogger("identity-screening").error(
                "OFFICER_KEYS: duplicate ID or key for %s; skipped", officer_id)
            continue
        seen_ids.add(officer_id)
        seen_keys.add(key)
        entries.append((officer_id, key))
    return entries


OFFICER_KEYS = parse_officer_keys(os.getenv("OFFICER_KEYS", ""))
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

if IS_SQLITE:
    _engine_options = {"connect_args": {"check_same_thread": False}}
else:
    # Managed Postgres closes idle connections (and free tiers pause): test a
    # pooled connection before using it, and do not keep one for long.
    _engine_options = {
        "pool_pre_ping": True,
        "pool_recycle": 280,
        "pool_size": 5,
        "max_overflow": 5,
    }
    if IS_POSTGRES:
        _engine_options["connect_args"] = {"connect_timeout": 10}

engine = create_engine(DATABASE_URL, **_engine_options)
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
    verification_mode = Column(String(20), nullable=True)     # "upload" | "live"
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
            "verification_mode": self.verification_mode,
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

    # Column types differ between databases (SQLite has no BYTEA / TIMESTAMP).
    blob = "BYTEA" if IS_POSTGRES else "BLOB"
    stamp = "TIMESTAMP" if IS_POSTGRES else "DATETIME"
    additions = {
        "verification_submissions": {
            "face_match_score": "FLOAT",
            "ocr_confidence": "FLOAT",
            "masked_id_number": "VARCHAR(64)",
            "detected_id_type": "VARCHAR(50)",
            "verification_mode": "VARCHAR(20)",
            "faces_detected_document": "INTEGER",
            "faces_detected_selfie": "INTEGER",
            "face_embedding": blob,
            "duplicate_of": "VARCHAR(36)",
            "duplicate_similarity": "FLOAT",
            "final_decision": "VARCHAR(20)",
            "reviewed_by": "VARCHAR(64)",
            "reviewed_at": stamp,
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


def _init_database(attempts=6, delay=4.0):
    """Create / migrate the tables. A managed database that was asleep needs a
    few seconds to wake, so retry before giving up (and say why, without
    printing the password)."""
    shown = engine.url.render_as_string(hide_password=True)
    for attempt in range(1, attempts + 1):
        try:
            _ensure_schema()
            log.info("database ready: %s", shown)
            return
        except Exception as exc:        # connection refused, DNS, auth, ...
            if attempt == attempts:
                log.error("cannot use the database %s: %s", shown, exc)
                raise
            log.warning("database not ready (%s), retry %d/%d in %.0fs",
                        type(exc).__name__, attempt, attempts - 1, delay)
            time.sleep(delay)


_init_database()


def database_status():
    """Where the audit trail lives and whether it can be reached right now."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        reachable = True
    except Exception:
        reachable = False
    return {
        "engine": "postgresql" if IS_POSTGRES else ("sqlite" if IS_SQLITE else "other"),
        "persistent": bool(IS_POSTGRES),
        "reachable": reachable,
    }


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


def officers_configured():
    return bool(OFFICER_API_KEY or OFFICER_KEYS)


def identify_officer(supplied):
    """Who does this key belong to? -> ("personal", officer_id) | ("shared", None)
    | None. Every comparison is constant-time and none exits early, so the time
    taken does not reveal how much of a key was right."""
    if not supplied:
        return None
    candidate = supplied.encode("utf-8", "ignore")
    matched = None
    for officer_id, key in OFFICER_KEYS:
        if hmac.compare_digest(candidate, key.encode("utf-8")):
            matched = officer_id
    shared_ok = bool(OFFICER_API_KEY) and hmac.compare_digest(
        candidate, OFFICER_API_KEY.encode("utf-8", "ignore"))
    if matched:
        return "personal", matched
    if shared_ok:
        return "shared", None
    return None


def require_officer_key(always):
    """Protect an officer endpoint with the X-API-Key header.

    The key is either one officer's personal key (the server then knows who is
    acting) or the shared OFFICER_API_KEY (reading only, once personal keys
    exist).

    always=True  -> the endpoint is unusable unless a key is configured
                    (used for anything that mutates a decision).
    always=False -> only enforced when a key is configured, so a
                    read-only demo works out of the box.
    """
    def decorator(view):
        @functools.wraps(view)
        def wrapper(*args, **kwargs):
            if not officers_configured():
                if always:
                    return jsonify({
                        "error": "Officer review is not configured on this deployment",
                        "detail": "Set OFFICER_KEYS (one key per officer) or OFFICER_API_KEY.",
                    }), 503
                if not PROTECT_READS:
                    g.officer_role, g.officer_id = "open", None
                    return view(*args, **kwargs)
                return jsonify({"error": "Read endpoints are protected but no API key is set"}), 503

            who = identify_officer(request.headers.get("X-API-Key", ""))
            if who is None:
                log.warning("rejected officer request to %s from %s",
                            request.path, _client_ip())
                return jsonify({"error": "Invalid or missing X-API-Key"}), 401
            g.officer_authenticated = True
            g.officer_role, g.officer_id = who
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


def _ocr_text(image):
    """OCR a document. A small card in a big photo gives the engine too few pixels
    per letter, so when the first pass reads almost nothing it is retried on an
    enlarged, contrast-equalised copy and the better reading is kept."""
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    text_out = pytesseract.image_to_string(Image.fromarray(rgb)) or ""
    if len(text_out.split()) >= 12:
        return text_out
    height, width = image.shape[:2]
    scale = min(2.0, 2400.0 / max(height, width))
    if scale <= 1.15:
        return text_out
    big = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    retry = pytesseract.image_to_string(Image.fromarray(gray)) or ""
    return retry if len(retry.split()) > len(text_out.split()) else text_out


# What each kind of Indian ID says about itself. Each entry is (pattern, weight,
# what to tell the user). A kind needs DOC_CONFIRM_SCORE points to count as
# recognised; a single shared phrase like "Government of India" proves nothing.
DOC_KINDS = ("PASSPORT", "AADHAAR", "DRIVING_LICENSE", "VOTER_ID")
DOC_LABELS = {
    "PASSPORT": "a passport",
    "AADHAAR": "an Aadhaar card",
    "DRIVING_LICENSE": "a driving licence",
    "VOTER_ID": "a voter ID (EPIC) card",
}
DOC_CONFIRM_SCORE = 3
_DOC_EVIDENCE = {
    "AADHAAR": [
        (re.compile(r"A+DH?A+R"), 3, "the word 'Aadhaar'"),
        (re.compile(r"UIDAI|UNIQUE\s+IDENTIFICATION\s+AUTHORITY"), 3, "UIDAI wording"),
        (re.compile(r"\u0906\u0927\u093e\u0930"), 3, "the word 'Aadhaar' in Hindi"),
        (re.compile(r"\bVID\b\s*:?\s*\d"), 1, "a Virtual ID"),
    ],
    "PASSPORT": [
        (re.compile(r"PASS?PORT|PASSEPORT"), 3, "the word 'Passport'"),
        (re.compile(r"P\s*<\s*IND"), 4, "the passport machine-readable zone"),
        (re.compile(r"REPUBLIC\s+OF\s+INDIA"), 1, "'Republic of India'"),
        (re.compile(r"PLACE\s+OF\s+(ISSUE|BIRTH)"), 1, "passport page fields"),
        (re.compile(r"DATE\s+OF\s+EXPIRY"), 1, "an expiry-date field"),
    ],
    "DRIVING_LICENSE": [
        (re.compile(r"DRIVING\s+LICEN[CS]E"), 3, "the words 'Driving Licence'"),
        (re.compile(r"\bDL\s*(NO|NUMBER)\b"), 2, "a DL number field"),
        (re.compile(r"\b(LMV|MCWG|MCWOG|HMV|HGMV)\b"), 1, "vehicle classes"),
        (re.compile(r"TRANSPORT"), 1, "transport-department wording"),
    ],
    "VOTER_ID": [
        (re.compile(r"ELECTION\s+COMMISSION"), 3, "'Election Commission'"),
        (re.compile(r"\bEPIC\b"), 2, "an EPIC number field"),
        (re.compile(r"ELECTOR|VOTER"), 2, "elector wording"),
        (re.compile(r"IDENTITY\s+CARD"), 1, "'Identity Card'"),
    ],
}


def score_document_kinds(lines):
    """Score every kind of ID against the OCR text. Returns (scores, evidence)."""
    blob = "\n".join(lines)
    scores = {kind: 0 for kind in DOC_KINDS}
    evidence = {kind: [] for kind in DOC_KINDS}
    for kind, rules in _DOC_EVIDENCE.items():
        for pattern, weight, label in rules:
            if pattern.search(blob):
                scores[kind] += weight
                evidence[kind].append(label)

    # The ID number itself is strong evidence for some kinds, weak for others.
    aadhaar = next((m for m in map(ID_PATTERNS["AADHAAR"].search, lines) if m), None)
    if aadhaar and aadhaar_checksum_ok(aadhaar.group(0)):
        scores["AADHAAR"] += 4
        evidence["AADHAAR"].append("a 12-digit number with a valid Aadhaar checksum")
    for kind, weight, label in (("VOTER_ID", 2, "an EPIC-style number"),
                                ("DRIVING_LICENSE", 2, "a driving-licence number"),
                                ("PASSPORT", 1, "a passport-style number")):
        if any(ID_PATTERNS[kind].search(line) for line in lines):
            scores[kind] += weight
            evidence[kind].append(label)
    return scores, {k: v for k, v in evidence.items() if v}


def check_document_type(declared, ocr):
    """Does the uploaded document look like what the person said it is?

    status: "match"       - the text shows the declared kind
            "mismatch"    - the text clearly shows a DIFFERENT kind
            "unconfirmed" - not enough readable text to say either way
    """
    scores = ocr.get("document_type_scores") or {}
    declared_score = scores.get(declared, 0)
    other = {k: v for k, v in scores.items() if k != declared}
    best_other, best_other_score = (max(other.items(), key=lambda kv: kv[1])
                                    if other else (None, 0))

    if best_other and best_other_score >= DOC_CONFIRM_SCORE and best_other_score > declared_score:
        return {
            "status": "mismatch",
            "detected": best_other,
            "message": (f"This looks like {DOC_LABELS[best_other]}, not "
                        f"{DOC_LABELS.get(declared, declared.lower())}."),
        }
    if declared_score >= DOC_CONFIRM_SCORE:
        return {
            "status": "match",
            "detected": declared,
            "message": f"Recognised as {DOC_LABELS[declared]}.",
        }
    if not ocr.get("ocr_available"):
        why = "The text reader is not available on this server."
    elif ocr.get("words_read", 0) < 8:
        why = "Almost no text could be read - the card is too small, blurry or dark."
    else:
        why = "The card text did not match any supported document."
    return {"status": "unconfirmed", "detected": None,
            "message": f"Could not confirm the document type. {why}"}


# Reading a card is by far the slowest step (about half a minute on a free-tier
# CPU), and the page checks the document at upload and again when the person
# presses Run. The expensive analysis is therefore remembered for a while, keyed
# by the picture itself. Only the DERIVED, already-masked result is kept - never
# the raw text of the card - and nothing is written to disk.
_DOC_ANALYSIS_CACHE = OrderedDict()
_DOC_ANALYSIS_LOCK = threading.Lock()
DOC_ANALYSIS_CACHE_SIZE = 16
DOC_ANALYSIS_CACHE_TTL = 900            # seconds


def _analyse_document_text(image):
    """The expensive part: OCR, then everything derivable from the text for ALL
    kinds of ID at once, so the result does not depend on which kind the person
    chose. Returns a masked, text-free summary. Raises on OCR failure."""
    raw_text = _ocr_text(image)
    words = raw_text.split()
    # Keep line breaks: joining lines would fuse unrelated numbers together.
    lines = [" ".join(line.split()) for line in raw_text.upper().splitlines()]
    scores, evidence = score_document_kinds(lines)

    found, checksum_failed = {}, False
    for kind, pattern in ID_PATTERNS.items():
        match = next((m for m in map(pattern.search, lines) if m), None)
        if match and kind == "AADHAAR" and not aadhaar_checksum_ok(match.group(0)):
            checksum_failed = True
        elif match:
            found[kind] = mask_identifier(kind, match.group(0))
    return {
        "characters_read": len(" ".join(words)),
        "words_read": len(words),
        "scores": scores,
        "evidence": evidence,
        "ids": found,
        "checksum_failed": checksum_failed,
    }


def _document_analysis(image):
    key = hashlib.sha256(image.tobytes() + str(image.shape).encode()).hexdigest()
    now = time.monotonic()
    with _DOC_ANALYSIS_LOCK:
        hit = _DOC_ANALYSIS_CACHE.get(key)
        if hit and now - hit[0] < DOC_ANALYSIS_CACHE_TTL:
            _DOC_ANALYSIS_CACHE.move_to_end(key)
            return copy.deepcopy(hit[1])
    analysis = _analyse_document_text(image)
    with _DOC_ANALYSIS_LOCK:
        _DOC_ANALYSIS_CACHE[key] = (now, analysis)
        while len(_DOC_ANALYSIS_CACHE) > DOC_ANALYSIS_CACHE_SIZE:
            _DOC_ANALYSIS_CACHE.popitem(last=False)
    return copy.deepcopy(analysis)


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
        "document_type_scores": {},
        "document_type_evidence": {},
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
        analysis = _document_analysis(image)
    except Exception as exc:
        result["note"] = f"OCR failed: {exc}"
        return result

    result["ocr_available"] = True
    result["characters_read"] = analysis["characters_read"]
    result["words_read"] = analysis["words_read"]
    # Confidence proxy: how much legible text the engine actually recovered.
    result["ocr_confidence"] = round(min(99.0, analysis["words_read"] * 4.0), 2)
    result["document_type_scores"] = analysis["scores"]
    result["document_type_evidence"] = analysis["evidence"]

    # The kind the person chose is looked for first.
    search_order = ([declared_type] if declared_type in ID_PATTERNS else []) + \
                   [k for k in ID_PATTERNS if k != declared_type]
    for kind in search_order:
        if kind in analysis["ids"]:
            result["detected_id_type"] = kind
            result["masked_id_number"] = analysis["ids"][kind]
            result["id_format_valid"] = True
            break

    if not result["id_format_valid"]:
        result["note"] = ("Aadhaar number failed its checksum (misread or invalid)"
                          if analysis["checksum_failed"]
                          else "No recognisable ID number format found in the document text")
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


# Direction convention. The camera frame is NOT mirrored, so the person's own
# right side appears on the LEFT of the image. Turning your head to your right
# moves the nose toward image-left, which makes yaw_proxy() go NEGATIVE.
#   RIGHT  -> yaw falls below the centred baseline
#   LEFT   -> yaw rises above the centred baseline
# (the on-screen preview is mirrored like a mirror, so "right" means your right.)

_used_challenges = {}        # nonce -> expiry, so a challenge works exactly once


def issue_challenge():
    """A random head-turn sequence. It is signed, so the server keeps no session:
    centre, turn one way, centre, turn the other way (which way first is random,
    so a pre-recorded clip does not fit)."""
    first = random.SystemRandom().choice(("LEFT", "RIGHT"))
    second = "RIGHT" if first == "LEFT" else "LEFT"
    body = {
        "steps": ["CENTER", first, "CENTER", second],
        "exp": int(time.time()) + LIVE_CHALLENGE_TTL,
        "nonce": secrets.token_hex(8),
    }
    raw = base64.urlsafe_b64encode(
        json.dumps(body, separators=(",", ":")).encode()).decode().rstrip("=")
    signature = hmac.new(LIVE_CHALLENGE_SECRET, raw.encode(), hashlib.sha256).hexdigest()
    return f"{raw}.{signature}", body


def open_challenge(token):
    """Check a token. Returns (body, None) when usable, else (None, reason)."""
    try:
        raw, signature = str(token).rsplit(".", 1)
        expected = hmac.new(LIVE_CHALLENGE_SECRET, raw.encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return None, "invalid"
        body = json.loads(base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4)))
        steps, nonce, exp = body["steps"], body["nonce"], float(body["exp"])
    except Exception:
        return None, "invalid"
    if not (isinstance(steps, list) and steps and all(x in LIVE_POSES for x in steps)):
        return None, "invalid"
    if exp < time.time():
        return None, "expired"
    if nonce in _used_challenges:
        return None, "already used"
    return body, None


def consume_challenge(body):
    now = time.time()
    for nonce in [n for n, exp in _used_challenges.items() if exp < now]:
        del _used_challenges[nonce]
    _used_challenges[body["nonce"]] = float(body["exp"])


LIVE_POSES = ("CENTER", "LEFT", "RIGHT")


def check_challenge_sequence(per, steps):
    """Did the person really do each step, measured by the SERVER from the frames
    (the browser's own opinion is never trusted)? Each step's typical yaw is
    compared with the person's own centred baseline from the first step.
    Returns (baseline, [per-step result])."""
    by_step = {i: [p["yaw"] for p in per if p["step"] == i and p["yaw"] is not None]
               for i in range(len(steps))}
    first = by_step.get(0, [])
    baseline = float(np.median(first)) if len(first) >= LIVE_STEP_MIN_FRAMES else None

    results = []
    for index, pose in enumerate(steps):
        values = by_step[index]
        entry = {"step": index, "pose": pose, "frames": len(values), "ok": False}
        if baseline is not None and len(values) >= LIVE_STEP_MIN_FRAMES:
            offset = float(np.median(values)) - baseline
            entry["offset"] = round(offset, 3)
            if pose == "CENTER":
                entry["ok"] = abs(offset) <= LIVE_CENTER_TOL
            elif pose == "RIGHT":
                entry["ok"] = offset <= -LIVE_TURN_MIN
            else:
                entry["ok"] = offset >= LIVE_TURN_MIN
        results.append(entry)
    return baseline, results


def analyse_live_frames(frames_b64, frame_steps, steps):
    """Score a guided head-turn capture.

    frames_b64 : camera frames in capture order
    frame_steps: which challenge step each frame belongs to (same length)
    steps      : the signed challenge, e.g. [CENTER, RIGHT, CENTER, LEFT]

    Checks, all measured on the server: one steady face stayed in view; it was
    the same person throughout; the frames were not frozen; and the head really
    went to each requested position in order. Returns the candidate frames for
    the 1:1 match (the centred ones) and the liveness score.

    NOTE: this is an *active* liveness heuristic, not a trained anti-spoofing
    model. It defeats a still photo held to the camera; a replayed video, a 3-D
    mask or a live relay of someone else's face can still get through.
    """
    detail = {"frames_received": len(frames_b64), "challenge": steps}
    blank = {
        "ok": False, "blocking": [], "notes": [], "liveness_score": 0.0,
        "candidates": [], "detail": detail,
    }

    items, ordered, last_step = [], True, -1
    for index, frame in enumerate(frames_b64[:LIVE_MAX_FRAMES]):
        step = frame_steps[index] if index < len(frame_steps) else None
        if isinstance(step, bool) or not isinstance(step, int) or not 0 <= step < len(steps):
            continue
        if step < last_step:
            ordered = False
        last_step = max(last_step, step)
        image = decode_base64_image(frame)
        if image is not None:
            items.append((step, image))
    detail["frames_decoded"] = len(items)

    if len(items) < LIVE_MIN_FRAMES:
        blank["blocking"] = ["Liveness: not enough camera frames were captured"]
        return blank
    if not ordered:
        blank["blocking"] = ["Liveness: the capture steps were submitted out of order"]
        return blank

    grays = [cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (96, 96)).astype(np.int16)
             for _, img in items]
    per = []
    for step, img in items:
        faces, _ = detect_faces(img)
        if faces and faces[0].get("row") is not None:
            face = faces[0]
            per.append({
                "step": step, "img": img, "face": face, "count": len(faces),
                "emb": compute_embedding(img, face),
                "yaw": yaw_proxy(face["row"]),
                "conf": face["confidence"] or 0.0,
            })

    face_ratio = len(per) / len(items)
    detail["frames_with_face"] = len(per)
    detail["face_ratio"] = round(face_ratio, 2)

    blocking, notes = [], []
    if len(per) < LIVE_MIN_FRAMES or face_ratio < LIVE_FACE_RATIO:
        blocking.append("Liveness: a face was not steadily visible during the check")

    # One person throughout: every frame against the sharpest one.
    ref = max(per, key=lambda p: p["conf"]) if per else None
    min_cos = 1.0
    if ref is not None and ref["emb"] is not None:
        for p in per:
            if p["emb"] is not None:
                min_cos = min(min_cos, cosine_similarity(ref["emb"], p["emb"]))
    detail["identity_min_cosine"] = round(min_cos, 3)
    if per and min_cos < LIVE_IDENTITY_MIN:
        blocking.append("Liveness: a different face appeared during the check")

    # Not frozen: some pair of consecutive frames must differ.
    peak_motion = max((float(np.mean(np.abs(grays[k] - grays[k - 1])))
                       for k in range(1, len(grays))), default=0.0)
    detail["peak_frame_motion"] = round(peak_motion, 2)

    baseline, step_results = check_challenge_sequence(per, steps)
    detail["baseline_yaw"] = None if baseline is None else round(baseline, 3)
    detail["step_results"] = step_results
    steps_ok = sum(1 for r in step_results if r["ok"])
    if per and peak_motion < LIVE_MOTION_MIN:
        blocking.append("Liveness: the camera frames were frozen (possible photo or replay)")
    if per and steps_ok < len(steps):
        wanted = [f"{r['pose'].lower()} (step {r['step'] + 1})"
                  for r in step_results if not r["ok"]]
        blocking.append("Liveness: the head-turn challenge was not completed - missed "
                        + ", ".join(wanted))

    sequence_score = (steps_ok / len(steps)) * 100.0
    consistency_score = max(0.0, min(1.0, (min_cos - 0.2) / 0.4)) * 100.0 if per else 0.0
    liveness_score = round(
        0.55 * sequence_score + 0.25 * consistency_score + 0.20 * (face_ratio * 100.0), 2)
    if blocking:
        liveness_score = min(liveness_score, 35.0)
    detail["components"] = {
        "challenge_steps_passed": f"{steps_ok}/{len(steps)}",
        "identity_consistency": round(consistency_score, 1),
        "face_presence": round(face_ratio * 100.0, 1),
    }

    candidates = [p for p in per if steps[p["step"]] == "CENTER"]
    return {
        "ok": not blocking, "blocking": blocking, "notes": notes,
        "liveness_score": liveness_score, "candidates": candidates, "detail": detail,
    }


def match_live_candidates(doc_img, doc_face, doc_embedding, candidates):
    """1:1 match of the document photo against the CENTRED live frames.

    Uses the mean of the best three cosines instead of the single best, so one
    lucky frame cannot carry a match and one blurry frame cannot sink it.
    Returns (best candidate or None, score 0-100, breakdown)."""
    usable = [c for c in candidates if c["emb"] is not None]
    if doc_embedding is not None and usable:
        scored = sorted(((cosine_similarity(doc_embedding, c["emb"]), c) for c in usable),
                        key=lambda pair: pair[0], reverse=True)
        top = scored[:3]
        cosine = float(np.mean([pair[0] for pair in top]))
        return top[0][1], round(_cosine_to_score(cosine), 2), {
            "method": "SFace 128-d embedding, cosine similarity "
                      "(mean of the best 3 centred live frames)",
            "is_deep_model": True,
            "cosine_similarity": round(cosine, 4),
            "best_frame_cosine": round(top[0][0], 4),
            "frames_compared": len(scored),
            "same_identity_threshold": SFACE_COSINE_THRESHOLD,
            "identity_verified": bool(cosine >= SFACE_COSINE_THRESHOLD),
            "embedding_dimensions": int(np.asarray(doc_embedding).size),
        }
    best = max(candidates, key=lambda c: c["conf"]) if candidates else None
    if best is None or doc_face is None:
        return best, 0.0, {"method": "not run", "is_deep_model": False}
    score, breakdown = match_faces(doc_img, doc_face, best["img"], best["face"], None, None)
    return best, score, breakdown


UNRESOLVED_RELATIONSHIPS = ("unknown_identity", "other_document_type")


def evaluate_risk(document_score, liveness_score, face_match_score,
                  blocking_issues, duplicate_hits, face_verified,
                  document_type_confirmed=True):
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

    if overall >= APPROVE_THRESHOLD and not document_type_confirmed:
        return overall, "REVIEW", (
            "The document type could not be confirmed from its text, so it cannot be "
            "approved automatically. Referred to an officer.")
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


MIN_USEFUL_FACE_PX = 70


def face_size_warnings(doc_faces, selfie_faces):
    """Tell the person WHY a match may fail: the portrait on a card photographed
    from far away is only a few dozen pixels wide, which no matcher can use."""
    notes = []
    if doc_faces and doc_faces[0]["box"][2] < MIN_USEFUL_FACE_PX:
        notes.append(
            f"The photo on the ID is small ({doc_faces[0]['box'][2]} px wide). "
            f"Photograph the card from closer, flat and sharp, so the portrait fills more of the picture.")
    if selfie_faces and selfie_faces[0]["box"][2] < MIN_USEFUL_FACE_PX:
        notes.append(
            f"Your face is small in the selfie ({selfie_faces[0]['box'][2]} px wide). Move closer.")
    return notes


def _persist_screening(*, submission_id, user_id, declared_type, doc_faces,
                       doc_embedding, selfie_embedding, selfie_face_count,
                       document_score, liveness_score, face_match_score, face_verified,
                       ocr, blocking, document_type_confirmed=True,
                       verification_mode="upload"):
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
            face_verified, document_type_confirmed)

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
            verification_mode=verification_mode,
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
        "version": "3.2.0",
        "timestamp": datetime.datetime.utcnow().isoformat(),
        "capabilities": {
            "face_detector": "yunet" if _YUNET is not None else (
                "haar" if not _FACE_CASCADE.empty() else "none"),
            "face_matcher": "sface-embeddings" if _SFACE is not None else "classical-correlation",
            "deep_face_models_loaded": bool(_YUNET is not None and _SFACE is not None),
            "active_liveness": bool(_YUNET is not None),
            "deduplication": DEDUP_ACTIVE,
            "ocr": tesseract_available(),
            "officer_review": officers_configured(),
            "personal_officer_keys": len(OFFICER_KEYS),
            "opencv_version": cv2.__version__,
        },
        "storage": database_status(),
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
    type_check = check_document_type(declared_type, ocr)
    if type_check["status"] == "mismatch":
        blocking.append(f"Document: {type_check['message']} Pick the matching document "
                        f"type, or upload the right document.")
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
        document_type_confirmed=(type_check["status"] == "match"),
        verification_mode="upload",
    )
    if error:
        return error
    overall, decision, reason = persisted["overall"], persisted["decision"], persisted["reason"]
    duplicate_hits = persisted["duplicate_hits"]
    conflicting, unresolved = persisted["conflicting"], persisted["unresolved"]
    appeal_url = persisted["appeal_url"]

    passed, failed = [], []
    (passed if not blocking else failed).append("Intake quality gate")
    (passed if type_check["status"] == "match" else failed).append(
        "Document type matches the selection")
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
            "document_face_width_px": doc_faces[0]["box"][2] if doc_faces else None,
            "selfie_face_width_px": selfie_faces[0]["box"][2] if selfie_faces else None,
            **face_breakdown,
        },
        "document_type_check": type_check,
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
            "warnings": (doc_issues + selfie_issues + liveness_notes + dedup_warnings
                         + face_size_warnings(doc_faces, selfie_faces)
                         + ([type_check["message"]] if type_check["status"] == "unconfirmed" else [])),
            "blocking_issues": blocking,
        },
        "appeal_url": appeal_url,
        "processing_time_ms": elapsed_ms,
        "timestamp": datetime.datetime.utcnow().isoformat(),
    }), 200


@app.route("/api/v1/document/check", methods=["POST"])
@rate_limited(DOCCHECK_RATE_LIMIT)
def document_check():
    """Instant check at upload time: is this the kind of document the person
    chose? Nothing is stored. Body: {"document": {"type", "file"}}."""
    payload = request.get_json(silent=True) or {}
    document = payload.get("document") or {}
    image = decode_base64_image(document.get("file"))
    if image is None:
        return jsonify({"error": "Invalid or unreadable document image"}), 422

    declared = str(document.get("type", "PASSPORT")).upper()
    _, _, issues = assess_image_quality(image, MIN_DOC_DIMENSION)
    faces, _ = detect_faces(image)
    ocr = extract_document_text(image, declared)
    check = check_document_type(declared, ocr)
    return jsonify({
        "declared": declared,
        **check,
        "evidence": ocr["document_type_evidence"].get(check["detected"], []),
        "ocr_available": ocr["ocr_available"],
        "face_on_document": bool(faces),
        "document_face_width_px": faces[0]["box"][2] if faces else None,
        "hints": issues + face_size_warnings(faces, []),
    }), 200


@app.route("/api/v1/liveness/challenge", methods=["GET"])
@rate_limited(POSE_RATE_LIMIT)
def liveness_challenge():
    """Start a guided check: returns the (random) steps and a signed token that
    /verify/live requires. A token works once and expires after a few minutes."""
    token, body = issue_challenge()
    return jsonify({
        "token": token,
        "steps": body["steps"],
        "expires_in_seconds": LIVE_CHALLENGE_TTL,
        "turn_threshold": LIVE_TURN_MIN,
        "center_tolerance": LIVE_CENTER_TOL,
    }), 200


@app.route("/api/v1/liveness/pose", methods=["POST"])
@rate_limited(POSE_RATE_LIMIT)
def liveness_pose():
    """Where is the head pointing in this frame? The page polls this while it
    guides the person, to know when each turn has been completed. Stateless and
    nothing is stored. Body: {"frame": dataURL}."""
    payload = request.get_json(silent=True) or {}
    image = decode_base64_image(payload.get("frame"))
    if image is None:
        return jsonify({"error": "Invalid or unreadable frame"}), 422

    faces, _ = detect_faces(image)
    if not faces or faces[0].get("row") is None:
        return jsonify({"face_found": False, "faces": len(faces)}), 200
    face = faces[0]
    yaw = yaw_proxy(face["row"])
    height, width = image.shape[:2]
    x, y, box_w, box_h = face["box"]
    return jsonify({
        "face_found": yaw is not None,
        "faces": len(faces),
        "yaw": None if yaw is None else round(yaw, 4),
        "box": [round(x / width, 3), round(y / height, 3),
                round(box_w / width, 3), round(box_h / height, 3)],
    }), 200


@app.route("/api/v1/verify/live", methods=["POST"])
@rate_limited(VERIFY_RATE_LIMIT)
def verify_live():
    """Real-time verification: a guided head-turn capture vs. the document.

    Body: {"document": {"type", "file"},
           "biometric": {"frames": [dataURL, ...],        # in capture order
                         "frame_steps": [0, 0, 1, ...],   # step of each frame
                         "challenge": "<token from /liveness/challenge>"}}
    """
    started = time.monotonic()
    payload = request.get_json(silent=True) or {}
    document = payload.get("document") or {}
    biometric = payload.get("biometric") or {}

    doc_b64 = document.get("file")
    frames = biometric.get("frames")
    frame_steps = biometric.get("frame_steps")
    token = biometric.get("challenge")
    if (not doc_b64 or not isinstance(frames, list) or not isinstance(frame_steps, list)
            or not token):
        return jsonify({"error": (
            "A document image, the camera frames, their step labels and a liveness "
            "challenge token are required")}), 422
    if len(frames) < LIVE_MIN_FRAMES:
        return jsonify({"error": f"At least {LIVE_MIN_FRAMES} camera frames are required"}), 422

    doc_img = decode_base64_image(doc_b64)
    if doc_img is None:
        return jsonify({"error": "Invalid or unreadable document image"}), 422

    challenge, why = open_challenge(token)
    if challenge is None:
        return jsonify({
            "error": f"The liveness challenge is {why}. Repeat the head-turn check.",
            "challenge_error": why,
        }), 422
    consume_challenge(challenge)        # one attempt per challenge

    declared_type = str(document.get("type", "PASSPORT")).upper()

    # --- Stage 1: server-side check of the guided head-turn -----------------
    live = analyse_live_frames(frames, frame_steps, challenge["steps"])

    # --- Stage 2: document quality + faces ----------------------------------
    doc_ok, doc_quality, doc_issues = assess_image_quality(doc_img, MIN_DOC_DIMENSION)
    blocking = list(live["blocking"])
    for issue in doc_issues:
        if "blank" in issue or "Resolution too low" in issue:
            blocking.append(f"Document: {issue}")

    doc_faces, doc_engine = detect_faces(doc_img)
    if not doc_faces:
        blocking.append("Document: no photograph detected on the ID")
    if not live["candidates"] and not any("Liveness" in b for b in blocking):
        blocking.append("Selfie: no centred face was captured")

    doc_embedding = compute_embedding(doc_img, doc_faces[0]) if doc_faces else None

    # --- Stage 3: 1:1 match (centred live frames vs. document) --------------
    best, face_match_score, face_breakdown = match_live_candidates(
        doc_img, doc_faces[0] if doc_faces else None, doc_embedding, live["candidates"])
    face_verified = face_breakdown.get("identity_verified") is True
    selfie_embedding = best["emb"] if best else None
    selfie_faces = [best["face"]] if best else []
    selfie_quality = (assess_image_quality(best["img"], MIN_FACE_DIMENSION)[1]
                      if best else {})

    # --- Stage 4: OCR, document type, scores --------------------------------
    ocr = extract_document_text(doc_img, declared_type)
    type_check = check_document_type(declared_type, ocr)
    if type_check["status"] == "mismatch":
        blocking.append(f"Document: {type_check['message']} Pick the matching document "
                        f"type, or upload the right document.")
    document_score = score_document(doc_ok, doc_quality, doc_issues, ocr)
    liveness_score = live["liveness_score"]

    # --- Stage 5 + 6: de-dup, decision, persistence -------------------------
    submission_id = str(uuid.uuid4())
    persisted, error = _persist_screening(
        submission_id=submission_id, user_id=payload.get("user_id", "guest"),
        declared_type=declared_type, doc_faces=doc_faces, doc_embedding=doc_embedding,
        selfie_embedding=selfie_embedding, selfie_face_count=best["count"] if best else 0,
        document_score=document_score, liveness_score=liveness_score,
        face_match_score=face_match_score, face_verified=face_verified,
        ocr=ocr, blocking=blocking,
        document_type_confirmed=(type_check["status"] == "match"),
        verification_mode="live",
    )
    if error:
        return error
    overall, decision, reason = persisted["overall"], persisted["decision"], persisted["reason"]
    duplicate_hits = persisted["duplicate_hits"]
    conflicting, unresolved = persisted["conflicting"], persisted["unresolved"]
    appeal_url = persisted["appeal_url"]

    passed, failed = [], []
    (passed if not blocking else failed).append("Intake quality gate")
    (passed if type_check["status"] == "match" else failed).append(
        "Document type matches the selection")
    (passed if face_verified else failed).append("1:1 face verification")
    (passed if live["ok"] else failed).append("Active liveness (guided head-turn)")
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
            "faces_on_selfie": best["count"] if best else 0,
            "detector": doc_engine,
            "document_face_confidence": doc_faces[0]["confidence"] if doc_faces else None,
            "document_face_width_px": doc_faces[0]["box"][2] if doc_faces else None,
            "selfie_face_width_px": best["face"]["box"][2] if best else None,
            **face_breakdown,
        },
        "document_type_check": type_check,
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
            "warnings": (doc_issues + live["notes"] + dedup_warnings
                         + face_size_warnings(doc_faces, selfie_faces)
                         + ([type_check["message"]] if type_check["status"] == "unconfirmed" else [])),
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


@app.route("/api/v1/officer/whoami", methods=["GET"])
@rate_limited(READ_RATE_LIMIT)
@require_officer_key(always=False)
def officer_whoami():
    """Tells the page who the key belongs to, so it can show the name and stop
    asking the officer to type one."""
    role = getattr(g, "officer_role", "open")
    return jsonify({
        "role": role,                               # personal | shared | open
        "officer_id": getattr(g, "officer_id", None),
        "can_rule": role == "personal" or (role == "shared" and not OFFICER_KEYS),
        "needs_typed_officer_id": role == "shared" and not OFFICER_KEYS,
    }), 200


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

    if g.officer_role == "personal":
        # The server knows who this is. A different typed name is refused so
        # nobody can sign a ruling in someone else's name.
        if officer_id and officer_id != g.officer_id:
            return jsonify({
                "error": f"This key belongs to {g.officer_id}; rulings cannot be made "
                         f"in the name of {officer_id[:64]}",
            }), 403
        officer_id = g.officer_id
    elif OFFICER_KEYS:
        return jsonify({
            "error": "Rulings need your own officer key",
            "detail": "The shared key can only read. Ask the administrator for a personal key.",
        }), 403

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


# --------------------------------------------------------------------------
# Verification log report (for the officer: how many checks, what happened)
# --------------------------------------------------------------------------

def _csv_safe(value):
    """Stop spreadsheet formula injection: a cell starting with = + - @ is run
    as a formula when the file is opened in Excel."""
    text_value = "" if value is None else str(value)
    return "'" + text_value if text_value[:1] in ("=", "+", "-", "@", "\t", "\r") else text_value


def _report_data(db):
    rows = (db.query(VerificationSubmission)
              .order_by(VerificationSubmission.created_at.asc()).all())
    audit_total = db.query(AuditLog).count()
    officer_events = (db.query(AuditLog)
                        .filter(AuditLog.actor.isnot(None), AuditLog.actor != "system").count())

    def tally(key):
        out = {}
        for row in rows:
            out[key(row)] = out.get(key(row), 0) + 1
        return dict(sorted(out.items(), key=lambda kv: (-kv[1], str(kv[0]))))

    per_day = {}
    for row in rows:
        day = row.created_at.date().isoformat() if row.created_at else "unknown"
        bucket = per_day.setdefault(day, {"total": 0, "APPROVED": 0, "REVIEW": 0, "REJECTED": 0})
        bucket["total"] += 1
        bucket[row.decision] = bucket.get(row.decision, 0) + 1

    per_id = {}
    for row in rows:
        if not row.masked_id_number:
            continue
        entry = per_id.setdefault(row.masked_id_number, {
            "masked_id": row.masked_id_number, "attempts": 0, "approved": 0,
            "review": 0, "rejected": 0, "last_seen": None})
        entry["attempts"] += 1
        final = row.final_decision or row.decision
        entry[final.lower()] = entry.get(final.lower(), 0) + 1
        if row.created_at:
            entry["last_seen"] = row.created_at.isoformat(timespec="seconds")
    repeat_ids = sorted(per_id.values(), key=lambda e: (-e["attempts"], e["masked_id"]))

    def mean(attr):
        values = [getattr(r, attr) for r in rows if getattr(r, attr) is not None]
        return round(sum(values) / len(values), 2) if values else None

    rulings_by_officer = {}
    for row in rows:
        if not row.final_decision:
            continue
        entry = rulings_by_officer.setdefault(row.reviewed_by or "unknown", {
            "rulings": 0, "approved": 0, "rejected": 0, "overrides": 0})
        entry["rulings"] += 1
        entry[row.final_decision.lower()] += 1
        if row.final_decision != row.decision:
            entry["overrides"] += 1
    rulings_by_officer = dict(sorted(rulings_by_officer.items(),
                                     key=lambda kv: (-kv[1]["rulings"], kv[0])))

    reasons = [(r.decision_reason or "") for r in rows]
    return {
        "generated_at_utc": datetime.datetime.utcnow().isoformat(timespec="seconds"),
        "service_version": "3.2.0",
        "storage": ("PostgreSQL database (kept across restarts and redeploys)"
                    if IS_POSTGRES else
                    "SQLite file (lost when a free-tier host restarts or redeploys)"
                    if IS_SQLITE else "External database"),
        "period_start": rows[0].created_at.isoformat(timespec="seconds") if rows and rows[0].created_at else None,
        "period_end": rows[-1].created_at.isoformat(timespec="seconds") if rows and rows[-1].created_at else None,
        "total_verifications": len(rows),
        "automated_decisions": tally(lambda r: r.decision),
        "effective_decisions": tally(lambda r: r.final_decision or r.decision),
        "by_document_type": tally(lambda r: r.document_type),
        "by_mode": tally(lambda r: r.verification_mode or "unknown"),
        "officer_rulings": sum(1 for r in rows if r.final_decision),
        "rulings_by_officer": rulings_by_officer,
        "officer_overrides": sum(1 for r in rows if r.final_decision and r.final_decision != r.decision),
        "awaiting_officer": sum(1 for r in rows if r.decision == "REVIEW" and not r.final_decision),
        "duplicate_identities_flagged": sum(1 for r in rows if r.duplicate_of),
        "liveness_failures": sum(1 for t in reasons if "Liveness:" in t),
        "wrong_document_type": sum(1 for t in reasons if "This looks like" in t),
        "audit_log_entries": audit_total,
        "officer_audit_entries": officer_events,
        "average_scores": {
            "overall": mean("overall_risk_score"), "document": mean("document_score"),
            "liveness": mean("liveness_score"), "face_match": mean("face_match_score"),
        },
        "per_day": per_day,
        "repeat_ids": repeat_ids[:25],
        "rows": rows,
    }


_CSV_COLUMNS = (
    "submission_id", "created_at_utc", "mode", "document_selected", "id_type_found",
    "masked_id", "automated_decision", "officer_decision", "effective_decision",
    "reviewed_by", "reviewed_at_utc", "overall_score", "document_score",
    "liveness_score", "face_match_score", "duplicate_of", "reason", "officer_notes",
)


def _report_csv(rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(_CSV_COLUMNS)
    for r in rows:
        writer.writerow([_csv_safe(v) for v in (
            r.id, r.created_at.isoformat(timespec="seconds") if r.created_at else "",
            r.verification_mode, r.document_type, r.detected_id_type, r.masked_id_number,
            r.decision, r.final_decision, r.final_decision or r.decision, r.reviewed_by,
            r.reviewed_at.isoformat(timespec="seconds") if r.reviewed_at else "",
            r.overall_risk_score, r.document_score, r.liveness_score, r.face_match_score,
            r.duplicate_of, r.decision_reason, r.review_notes)])
    return buffer.getvalue()


def _report_html(data):
    e = html.escape

    def table(headers, body_rows):
        head = "".join(f"<th>{e(h)}</th>" for h in headers)
        body = "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in row) + "</tr>"
                       for row in body_rows) or f'<tr><td colspan="{len(headers)}">None</td></tr>'
        return f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"

    def kv(mapping):
        return table(["", "Count"], [(k, v) for k, v in mapping.items()])

    days = [(d, v["total"], v.get("APPROVED", 0), v.get("REVIEW", 0), v.get("REJECTED", 0))
            for d, v in sorted(data["per_day"].items())]
    repeats = [(r["masked_id"], r["attempts"], r["approved"], r["review"], r["rejected"], r["last_seen"])
               for r in data["repeat_ids"]]
    log_rows = [(
        r.created_at.strftime("%Y-%m-%d %H:%M:%S") if r.created_at else "",
        r.id[:8], r.verification_mode or "", r.document_type, r.masked_id_number or "",
        r.decision, r.final_decision or "", r.reviewed_by or "",
        r.overall_risk_score, r.face_match_score if r.face_match_score is not None else "",
        r.liveness_score) for r in reversed(data["rows"])]

    avg = data["average_scores"]
    cards = "".join(f'<div class="card"><b>{e(str(v))}</b><span>{e(k)}</span></div>' for k, v in (
        ("Total verifications", data["total_verifications"]),
        ("Officer rulings", data["officer_rulings"]),
        ("Officer overrides", data["officer_overrides"]),
        ("Awaiting officer", data["awaiting_officer"]),
        ("Duplicate identities flagged", data["duplicate_identities_flagged"]),
        ("Liveness failures", data["liveness_failures"]),
        ("Wrong document type", data["wrong_document_type"]),
        ("Audit log entries", data["audit_log_entries"])))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>Verification activity report</title>
<style>
body{{font:14px/1.45 system-ui,Segoe UI,Arial,sans-serif;color:#111;margin:32px auto;max-width:1000px;padding:0 16px}}
h1{{margin:0 0 4px}} h2{{margin:28px 0 8px;border-bottom:2px solid #222;padding-bottom:4px}}
.meta{{color:#555}} .cards{{display:flex;flex-wrap:wrap;gap:10px;margin:14px 0}}
.card{{border:1px solid #bbb;border-radius:6px;padding:10px 14px;min-width:150px}}
.card b{{display:block;font-size:22px}} .card span{{color:#555;font-size:12px}}
table{{border-collapse:collapse;width:100%;margin:6px 0 4px;font-size:12px}}
th,td{{border:1px solid #ccc;padding:4px 6px;text-align:left}} th{{background:#f0f0f0}}
.note{{background:#fff7e0;border:1px solid #e6c667;padding:8px 10px;border-radius:6px;font-size:12px}}
@media print{{body{{margin:12px}}}}
</style></head><body>
<h1>AI Identity &amp; Document Screening - verification activity report</h1>
<div class="meta">SIH26188 &middot; generated {e(data['generated_at_utc'])} UTC &middot; service v{e(data['service_version'])}<br>
Covers {e(str(data['period_start'] or 'no records'))} to {e(str(data['period_end'] or 'no records'))} (UTC)</div>
<div class="cards">{cards}</div>
<div class="note"><b>Storage:</b> {e(data['storage'])}. ID numbers appear only in masked form; face signatures
and images are not part of this report.</div>
<h2>Decisions</h2>
<p>Automated decision (what the system said):</p>{kv(data['automated_decisions'])}
<p>Effective decision (after officer rulings):</p>{kv(data['effective_decisions'])}
<h2>Officer rulings</h2>
{table(['Officer', 'Rulings', 'Approved', 'Rejected', 'Overrode the system'],
       [(o, v['rulings'], v['approved'], v['rejected'], v['overrides'])
        for o, v in data['rulings_by_officer'].items()])}
<h2>By document type</h2>{kv(data['by_document_type'])}
<h2>By capture mode</h2>{kv(data['by_mode'])}
<h2>Average scores</h2>{table(['Overall','Document','Liveness','Face match'],
    [(avg['overall'],avg['document'],avg['liveness'],avg['face_match'])])}
<h2>Verifications per day</h2>{table(['Date','Total','Approved','Review','Rejected'], days)}
<h2>Verifications per ID number (masked)</h2>
{table(['Masked ID','Attempts','Approved','Review','Rejected','Last seen (UTC)'], repeats)}
<h2>Full log (newest first)</h2>
{table(['Time (UTC)','Id','Mode','Document','Masked ID','Automated','Officer','Officer ID','Overall','Face','Liveness'], log_rows)}
</body></html>"""


@app.route("/api/v1/report", methods=["GET"])
@rate_limited(READ_RATE_LIMIT)
@require_officer_key(always=False)
def report():
    """The verification log as a document: ?format=html (printable), csv or json."""
    fmt = request.args.get("format", "json").lower()
    if fmt not in ("json", "csv", "html"):
        return jsonify({"error": "format must be json, csv or html"}), 422
    db = SessionLocal()
    try:
        data = _report_data(db)
        stamp = datetime.datetime.utcnow().strftime("%Y%m%d-%H%M")
        headers = {"X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"}
        if fmt == "csv":
            headers["Content-Disposition"] = f'attachment; filename="verification-log-{stamp}.csv"'
            return Response(_report_csv(data["rows"]), mimetype="text/csv", headers=headers)
        if fmt == "html":
            headers["Content-Security-Policy"] = "default-src 'none'; style-src 'unsafe-inline'"
            headers["Content-Disposition"] = f'attachment; filename="verification-report-{stamp}.html"'
            return Response(_report_html(data), mimetype="text/html", headers=headers)
        data.pop("rows")
        return jsonify(data), 200
    finally:
        db.close()


if __name__ == "__main__":
    port = int(os.getenv("PORT", "5000"))
    log.info("starting identity-screening-api on port %s", port)
    log.info("  face detector : %s", "yunet" if _YUNET else "haar")
    log.info("  face matcher  : %s", "sface" if _SFACE else "classical")
    log.info("  deduplication : %s", DEDUP_ACTIVE)
    log.info("  ocr           : %s", tesseract_available())
    log.info("  officer review: %s (%d personal keys)", officers_configured(), len(OFFICER_KEYS))
    log.info("  database      : %s", database_status())
    app.run(host="0.0.0.0", port=port, debug=bool(os.getenv("FLASK_DEBUG")))
