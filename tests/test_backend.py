#!/usr/bin/env python3
"""
End-to-end test suite for the identity screening backend.

Runs against a throwaway SQLite database, so it never touches real data:

    python tests/test_backend.py                # everything
    python tests/test_backend.py --shard 1/4    # one quarter, to run in parallel

No pytest required. Exits non-zero if anything fails.

Face fixtures are two standard OpenCV sample photographs of different people,
downloaded on first run into tests/fixtures/.
"""

import base64
import os
import shutil
import sqlite3
import sys
import tempfile
import time
import traceback
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
FIXTURES = os.path.join(HERE, "fixtures")

sys.path.insert(0, PROJECT_ROOT)

# Point the backend at a scratch database BEFORE importing it.
_TMP_DIR = tempfile.mkdtemp(prefix="idscreen-tests-")
# TEST_DATABASE_URL runs the whole suite against another database (e.g. PostgreSQL).
os.environ["DATABASE_URL"] = os.environ.get("TEST_DATABASE_URL") or ("sqlite:///" + os.path.join(
    _TMP_DIR, "test.db").replace("\\", "/"))

# One thread per tesseract process, so parallel shards do not fight for cores.
os.environ.setdefault("OMP_THREAD_LIMIT", "1")

import identity_screening_backend as backend  # noqa: E402

app = backend.app
app.config["TESTING"] = True

# Published UIDAI sandbox numbers: valid checksums, not issued to anyone.
UID_1, UID_2, UID_3 = "9999 4105 7058", "9999 7165 8847", "9999 3311 9405"

FACE_SOURCES = {
    "personA.jpg": "https://github.com/opencv/opencv/raw/4.x/samples/data/lena.jpg",
    "personB.jpg": "https://github.com/opencv/opencv/raw/4.x/samples/data/messi5.jpg",
}


# --------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------

def ensure_fixtures():
    os.makedirs(FIXTURES, exist_ok=True)
    for name, url in FACE_SOURCES.items():
        path = os.path.join(FIXTURES, name)
        if not os.path.exists(path):
            print(f"  downloading fixture {name} ...")
            urllib.request.urlretrieve(url, path)
    return {name: cv2.imread(os.path.join(FIXTURES, name)) for name in FACE_SOURCES}


def b64(image):
    ok, buf = cv2.imencode(".png", image)
    assert ok, "failed to encode test image"
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def make_id_card(face, id_number, name="RAVI KUMAR", title="GOVERNMENT OF INDIA"):
    """Compose a synthetic ID card: printed text plus a portrait photo.

    Exercises OCR and document-face detection together, the way a real
    submission does.
    """
    card = np.full((620, 1050, 3), 252, dtype=np.uint8)
    cv2.rectangle(card, (8, 8), (1042, 612), (120, 120, 120), 3)

    photo = cv2.resize(face, (300, 360), interpolation=cv2.INTER_AREA)
    card[150:510, 50:350] = photo
    cv2.rectangle(card, (50, 150), (350, 510), (90, 90, 90), 2)

    cv2.putText(card, title, (400, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 3)
    cv2.putText(card, f"Name: {name}", (400, 230), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2)
    cv2.putText(card, "DOB: 14/03/1998", (400, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2)
    cv2.putText(card, id_number, (400, 400), cv2.FONT_HERSHEY_SIMPLEX, 1.25, (0, 0, 0), 3)

    # Mild texture so the card is not a flat synthetic block.
    noise = np.random.default_rng(3).normal(0, 4, card.shape).astype(np.int16)
    return np.clip(card.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def degrade(image, angle=7, scale=0.6, brightness=20, quality=60):
    """Simulate a different capture of the same person."""
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    out = cv2.warpAffine(image, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE)
    out = cv2.GaussianBlur(out, (5, 5), 0)
    out = cv2.convertScaleAbs(out, alpha=1.12, beta=brightness)
    out = cv2.resize(out, (int(w * scale), int(h * scale)))
    ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def verify(client, document, selfie, doc_type="AADHAAR"):
    return client.post("/api/v1/verify/identity", json={
        "document": {"type": doc_type, "file": b64(document)},
        "biometric": {"selfie": b64(selfie)},
    })


def reset_database():
    backend.Base.metadata.drop_all(bind=backend.engine)
    backend._ensure_schema()


def reset_rate_limits():
    backend._rate_buckets.clear()


# --------------------------------------------------------------------------
# Tests
# --------------------------------------------------------------------------

def test_health(client, faces):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.get_json()
    caps = body["capabilities"]
    assert body["status"] == "healthy"
    print(f"    detector={caps['face_detector']} matcher={caps['face_matcher']} "
          f"ocr={caps['ocr']} dedup={caps['deduplication']}")
    assert caps["deep_face_models_loaded"] is True, \
        "deep face models are not loaded - run python download_models.py"
    assert "max_upload_megabytes" in body["limits"]
    assert body["storage"]["reachable"] is True and "persistent" in body["storage"]
    raw = response.get_data(as_text=True)
    assert backend.DATABASE_URL not in raw and "://" not in raw, \
        "/health must not expose where the database is"
    assert str(backend.engine.url.database or "x") not in raw


def test_input_validation(client, faces):
    assert client.post("/api/v1/verify/identity", json={}).status_code == 422

    response = client.post("/api/v1/verify/identity", json={
        "document": {"file": "data:image/png;base64,!!!not-base64!!!"},
        "biometric": {"selfie": "data:image/png;base64,!!!nope!!!"},
    })
    assert response.status_code == 422


def test_quality_gates_reject_blank_and_noise(client, faces):
    blank = np.full((400, 400, 3), 200, dtype=np.uint8)
    body = verify(client, blank, blank).get_json()
    assert body["decision"] == "REJECTED"
    assert any("blank" in issue for issue in body["reasoning"]["blocking_issues"])

    noise = np.random.default_rng(7).integers(0, 255, (500, 500, 3), dtype=np.uint8)
    body = verify(client, noise, noise).get_json()
    assert body["decision"] == "REJECTED"
    assert any("no human face" in i for i in body["reasoning"]["blocking_issues"])


def test_face_verification_separates_identities(client, faces):
    a, b = faces["personA.jpg"], faces["personB.jpg"]

    faces_a, engine = backend.detect_faces(a)
    faces_b, _ = backend.detect_faces(b)
    assert engine == "yunet" and faces_a and faces_b

    emb_a = backend.compute_embedding(a, faces_a[0])
    emb_b = backend.compute_embedding(b, faces_b[0])
    assert emb_a is not None and emb_b is not None
    assert np.asarray(emb_a).size == 128

    a_degraded = degrade(a)
    faces_ad, _ = backend.detect_faces(a_degraded)
    assert faces_ad, "face lost after degradation"
    emb_ad = backend.compute_embedding(a_degraded, faces_ad[0])

    same = backend.cosine_similarity(emb_a, emb_a)
    robust = backend.cosine_similarity(emb_a, emb_ad)
    different = backend.cosine_similarity(emb_a, emb_b)
    print(f"    cosine: identical={same:.4f} degraded-same-person={robust:.4f} "
          f"different-people={different:.4f}")

    assert same > 0.99
    assert robust >= backend.SFACE_COSINE_THRESHOLD, "same person failed to verify"
    assert different < backend.SFACE_COSINE_THRESHOLD, "FALSE ACCEPT: two people matched"
    assert robust - different > 0.3, "separation margin too small to be reliable"


def test_ocr_extracts_and_masks_id(client, faces):
    if not backend.tesseract_available():
        print("    SKIPPED - tesseract binary not installed on this host")
        return

    card = make_id_card(faces["personA.jpg"], UID_1)
    ocr = backend.extract_document_text(card, "AADHAAR")
    print(f"    detected={ocr['detected_id_type']} masked={ocr['masked_id_number']} "
          f"words={ocr['words_read']}")

    assert ocr["ocr_available"] is True
    assert ocr["detected_id_type"] == "AADHAAR"
    assert ocr["masked_id_number"] == "XXXX-XXXX-7058"
    assert ocr["id_format_valid"] is True

    # The unmasked number must never appear anywhere in the returned payload.
    serialised = repr(ocr)
    assert UID_1 not in serialised and UID_1.replace(" ", "") not in serialised, \
        "raw ID number leaked in the OCR payload"


def test_masking_rules(client, faces):
    assert backend.mask_identifier("AADHAAR", "1234 5678 9218") == "XXXX-XXXX-9218"
    assert backend.mask_identifier("PASSPORT", "M1234567") == "XXXX4567"
    assert backend.mask_identifier("VOTER_ID", "ABC1234567") == "XXXXXX4567"
    assert backend.mask_identifier("AADHAAR", "12") == "XX"


def test_genuine_applicant_scores_above_impostor(client, faces):
    reset_database()
    card = make_id_card(faces["personA.jpg"], UID_1)

    genuine = verify(client, card, degrade(faces["personA.jpg"])).get_json()
    impostor = verify(client, card, faces["personB.jpg"]).get_json()

    print(f"    genuine: {genuine['decision']} overall={genuine['metrics']['overall_score']} "
          f"face={genuine['metrics']['face_match_score']}")
    print(f"    impostor: {impostor['decision']} overall={impostor['metrics']['overall_score']} "
          f"face={impostor['metrics']['face_match_score']}")

    assert genuine["face_verification"]["identity_verified"] is True
    assert impostor["face_verification"]["identity_verified"] is False
    assert genuine["metrics"]["overall_score"] > impostor["metrics"]["overall_score"]
    assert impostor["decision"] in ("REJECTED", "REVIEW")


def test_deduplication_same_person_same_id_is_allowed(client, faces):
    reset_database()
    if not backend.tesseract_available():
        print("    SKIPPED - needs OCR to read the ID number")
        return

    card = make_id_card(faces["personA.jpg"], UID_1)

    first = verify(client, card, faces["personA.jpg"]).get_json()
    second = verify(client, card, degrade(faces["personA.jpg"])).get_json()

    print(f"    first={first['decision']}  repeat={second['decision']} "
          f"matches={second['duplicate_screening']['matches_found']}")

    assert second["duplicate_screening"]["matches_found"] >= 1, "dedup did not see the first face"
    assert second["duplicate_screening"]["conflicting_identity"] is False, \
        "a legitimate repeat application was flagged as duplicate fraud"
    relationships = {m["relationship"] for m in second["duplicate_screening"]["matches"]}
    assert "same_identity" in relationships


def test_deduplication_same_face_different_id_is_rejected(client, faces):
    reset_database()
    if not backend.tesseract_available():
        print("    SKIPPED - needs OCR to read the ID number")
        return

    first_card = make_id_card(faces["personA.jpg"], UID_1, name="RAVI KUMAR")
    second_card = make_id_card(faces["personA.jpg"], UID_2, name="SURESH PATEL")

    first = verify(client, first_card, faces["personA.jpg"]).get_json()
    fraud = verify(client, second_card, degrade(faces["personA.jpg"])).get_json()

    print(f"    first={first['decision']}  second-identity={fraud['decision']}")
    print(f"    reason: {fraud['reason'][:110]}")

    assert fraud["duplicate_screening"]["conflicting_identity"] is True, \
        "same face under a different ID was NOT flagged"
    assert fraud["decision"] == "REJECTED"
    assert "Duplicate identity" in fraud["reason"]
    assert "1:N duplicate-identity screening" in fraud["reasoning"]["failed_checks"]

    detail = client.get(f"/api/v1/submissions/{fraud['submission_id']}").get_json()
    assert detail["duplicate_of"] == first["submission_id"]
    actions = [entry["action"] for entry in detail["audit_trail"]]
    assert "DUPLICATE_IDENTITY_FLAGGED" in actions


def test_deduplication_ignores_a_different_person(client, faces):
    reset_database()
    card_a = make_id_card(faces["personA.jpg"], UID_1)
    card_b = make_id_card(faces["personB.jpg"], UID_2)

    verify(client, card_a, faces["personA.jpg"])
    other = verify(client, card_b, faces["personB.jpg"]).get_json()

    print(f"    unrelated applicant matches={other['duplicate_screening']['matches_found']}")
    assert other["duplicate_screening"]["conflicting_identity"] is False
    assert other["duplicate_screening"]["matches_found"] == 0


def test_id_number_parsing(client, faces):
    aadhaar = backend.ID_PATTERNS["AADHAAR"]
    assert aadhaar.search(UID_1).group(0) == UID_1
    # A birth year beside the number, or a 16-digit VID, must not be absorbed.
    assert aadhaar.search(f"14/03/1998 {UID_1}") is None
    assert aadhaar.search(f"{UID_1} 1234") is None

    for uid in (UID_1, UID_2, UID_3):
        assert backend.aadhaar_checksum_ok(uid), uid
        digits = uid.replace(" ", "")
        for i, original in enumerate(digits):
            for wrong in "0123456789".replace(original, ""):
                assert not backend.aadhaar_checksum_ok(digits[:i] + wrong + digits[i + 1:])


def test_wrong_face_is_never_approved(client, faces):
    # Perfect scores everywhere else must not buy an approval.
    _, decision, _ = backend.evaluate_risk(99, 99, 69, [], [], False)
    assert decision == "REVIEW", decision
    _, decision, _ = backend.evaluate_risk(99, 99, 100, [], [], False)
    assert decision == "REVIEW", "correlation fallback approved someone"
    _, decision, _ = backend.evaluate_risk(99, 99, 90, [], [], True)
    assert decision == "APPROVED", decision


def test_passport_and_aadhaar_of_one_person_is_not_fraud(client, faces):
    reset_database()
    if not backend.tesseract_available():
        print("    SKIPPED - needs OCR to read the ID number")
        return
    a = faces["personA.jpg"]
    first = verify(client, make_id_card(a, "M1234567"), a, "PASSPORT").get_json()
    second = verify(client, make_id_card(a, UID_1), a).get_json()
    assert first["ocr_data"]["detected_id_type"] == "PASSPORT", first["ocr_data"]
    assert second["ocr_data"]["detected_id_type"] == "AADHAAR", second["ocr_data"]
    screening = second["duplicate_screening"]
    print(f"    {screening['matches'][0]['relationship']} -> {second['decision']}")
    assert screening["matches"][0]["relationship"] == "other_document_type"
    assert screening["conflicting_identity"] is False
    assert second["decision"] == "REVIEW", second["reason"]


def test_impostor_attempt_does_not_poison_the_real_person(client, faces):
    reset_database()
    if not backend.tesseract_available():
        print("    SKIPPED - needs OCR to read the ID number")
        return
    a, b = faces["personA.jpg"], faces["personB.jpg"]
    # B tries to use A's card and fails. B's later genuine application is fine.
    attempt = verify(client, make_id_card(a, UID_1), b).get_json()
    assert attempt["decision"] != "APPROVED"
    genuine = verify(client, make_id_card(b, UID_2), b).get_json()
    print(f"    attempt={attempt['decision']} genuine={genuine['decision']}")
    assert genuine["face_verification"]["identity_verified"] is True
    assert genuine["duplicate_screening"]["matches_found"] == 0


def test_forwarded_header_cannot_dodge_rate_limit(client, faces):
    codes = [client.get("/api/v1/stats", headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code
             for i in range(backend.READ_RATE_LIMIT + 1)]
    assert codes[-1] == 429, "spoofed X-Forwarded-For bypassed the limiter"

    original = backend.TRUSTED_PROXY_HOPS
    try:
        backend.TRUSTED_PROXY_HOPS = 1
        with app.test_request_context(headers={"X-Forwarded-For": "6.6.6.6, 203.0.113.9"}):
            assert backend._client_ip() == "203.0.113.9"
    finally:
        backend.TRUSTED_PROXY_HOPS = original


def test_original_database_is_migrated(client, faces):
    """A database made by the first version keeps its rows and gains columns."""
    path = os.path.join(_TMP_DIR, "old.db")
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE verification_submissions (id VARCHAR(36) PRIMARY KEY, "
                "user_id VARCHAR(50), document_type VARCHAR(50) NOT NULL, "
                "document_score FLOAT NOT NULL, liveness_score FLOAT NOT NULL, "
                "overall_risk_score FLOAT NOT NULL, decision VARCHAR(20) NOT NULL, "
                "decision_reason TEXT, appeal_url VARCHAR(255), created_at DATETIME)")
    con.execute("CREATE TABLE audit_logs (id VARCHAR(36) PRIMARY KEY, submission_id "
                "VARCHAR(36) NOT NULL, action VARCHAR(100) NOT NULL, status VARCHAR(50) "
                "NOT NULL, timestamp DATETIME)")
    con.execute("INSERT INTO verification_submissions VALUES ('old-1', 'u', 'PASSPORT', "
                "80, 90, 85, 'REVIEW', 'r', 'x', '2026-01-01 00:00:00.000000')")
    con.commit()
    con.close()

    old_engine = backend.create_engine("sqlite:///" + path.replace("\\", "/"))
    original = backend.engine
    try:
        backend.engine = old_engine
        backend._ensure_schema()
        backend.SessionLocal.configure(bind=old_engine)
        detail = client.get("/api/v1/submissions/old-1")
        assert detail.status_code == 200
        assert detail.get_json()["review_state"] == "AWAITING_REVIEW"
    finally:
        backend.engine = original
        backend.SessionLocal.configure(bind=original)
        old_engine.dispose()


def test_officer_review_requires_configuration(client, faces):
    reset_database()
    original = backend.OFFICER_API_KEY
    try:
        backend.OFFICER_API_KEY = ""
        card = make_id_card(faces["personA.jpg"], UID_1)
        submission = verify(client, card, faces["personA.jpg"]).get_json()

        response = client.post(
            f"/api/v1/submissions/{submission['submission_id']}/decision",
            json={"officer_id": "OFF-1", "decision": "APPROVED"},
        )
        assert response.status_code == 503, "review endpoint must be disabled without a key"

        # Read endpoints stay open when no key is configured (demo default).
        assert client.get("/api/v1/submissions").status_code == 200
    finally:
        backend.OFFICER_API_KEY = original


def test_officer_review_workflow(client, faces):
    reset_database()
    original = backend.OFFICER_API_KEY
    try:
        backend.OFFICER_API_KEY = "test-officer-key-123"
        card = make_id_card(faces["personA.jpg"], UID_1)
        submission = verify(client, card, faces["personA.jpg"]).get_json()
        sid = submission["submission_id"]
        url = f"/api/v1/submissions/{sid}/decision"
        good = {"X-API-Key": "test-officer-key-123"}

        # No key
        assert client.post(url, json={"officer_id": "O", "decision": "APPROVED"}).status_code == 401
        # Wrong key
        assert client.post(url, headers={"X-API-Key": "wrong"},
                           json={"officer_id": "O", "decision": "APPROVED"}).status_code == 401
        # Bad decision value
        assert client.post(url, headers=good,
                           json={"officer_id": "O", "decision": "MAYBE"}).status_code == 422
        # Missing officer id
        assert client.post(url, headers=good, json={"decision": "APPROVED"}).status_code == 422

        # Valid ruling
        response = client.post(url, headers=good, json={
            "officer_id": "OFFICER-07",
            "decision": "REJECTED",
            "notes": "Document edges inconsistent under magnification.",
        })
        assert response.status_code == 200, response.get_json()
        body = response.get_json()
        print(f"    automated={body['automated_decision']} -> officer={body['final_decision']} "
              f"override={body['overrode_system']}")
        assert body["final_decision"] == "REJECTED"
        assert body["reviewed_by"] == "OFFICER-07"

        # Second ruling on the same submission is refused
        assert client.post(url, headers=good, json={
            "officer_id": "OFFICER-08", "decision": "APPROVED"}).status_code == 409

        # The ruling and its reasoning are in the audit trail
        detail = client.get(f"/api/v1/submissions/{sid}", headers=good).get_json()
        assert detail["final_decision"] == "REJECTED"
        assert detail["effective_decision"] == "REJECTED"
        assert detail["review_state"] == "REVIEWED"
        assert any(e["action"] == "OFFICER_REJECTED" for e in detail["audit_trail"])
        assert any(e["actor"] == "OFFICER-07" for e in detail["audit_trail"])

        # Protected reads need the key once one is configured
        backend.PROTECT_READS = True
        try:
            assert client.get("/api/v1/submissions").status_code == 401
            assert client.get("/api/v1/submissions", headers=good).status_code == 200
        finally:
            backend.PROTECT_READS = False
    finally:
        backend.OFFICER_API_KEY = original


def test_stats_reflect_overrides_and_duplicates(client, faces):
    reset_database()
    original = backend.OFFICER_API_KEY
    try:
        backend.OFFICER_API_KEY = "stats-key"
        headers = {"X-API-Key": "stats-key"}
        card = make_id_card(faces["personA.jpg"], UID_1)
        first = verify(client, card, faces["personA.jpg"]).get_json()

        client.post(f"/api/v1/submissions/{first['submission_id']}/decision",
                    headers=headers,
                    json={"officer_id": "OFF-9", "decision": "REJECTED", "notes": "manual"})

        body = client.get("/api/v1/stats", headers=headers).get_json()
        print(f"    total={body['total_submissions']} overrides={body['officer_overrides']} "
              f"effective={body['effective_decisions']}")
        assert body["total_submissions"] >= 1
        assert body["effective_decisions"]["REJECTED"] >= 1
        if first["decision"] != "REJECTED":
            assert body["officer_overrides"] >= 1
    finally:
        backend.OFFICER_API_KEY = original


def test_payload_size_limit(client, faces):
    limit = app.config["MAX_CONTENT_LENGTH"]
    oversized = "A" * (limit + 2048)
    response = client.post("/api/v1/verify/identity", json={
        "document": {"file": oversized},
        "biometric": {"selfie": oversized},
    })
    print(f"    limit={limit // (1024 * 1024)} MB -> HTTP {response.status_code}")
    assert response.status_code == 413


def test_rate_limiting(client, faces):
    reset_rate_limits()
    try:
        allowed, blocked = 0, 0
        for _ in range(backend.READ_RATE_LIMIT + 5):
            if client.get("/api/v1/stats").status_code == 429:
                blocked += 1
            else:
                allowed += 1
        print(f"    allowed={allowed} blocked={blocked} (limit {backend.READ_RATE_LIMIT}/min)")
        assert blocked >= 1, "rate limiter never triggered"
        assert allowed <= backend.READ_RATE_LIMIT

        response = client.get("/api/v1/stats")
        assert response.status_code == 429
        assert "Retry-After" in response.headers
    finally:
        reset_rate_limits()


def test_large_photo_is_scaled_down(client, faces):
    big = cv2.resize(faces["personA.jpg"], (4000, 4000))
    decoded = backend.decode_base64_image(b64(big))
    assert max(decoded.shape[:2]) == backend.MAX_IMAGE_SIDE
    assert backend.detect_faces(decoded)[0], "face lost on a large photo"


def test_submission_not_found(client, faces):
    reset_rate_limits()
    assert client.get("/api/v1/submissions/no-such-id").status_code == 404


# --------------------------------------------------------------------------
# Guided live capture (head-turn challenge), document type, report
# --------------------------------------------------------------------------

STEP_LABELS = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]


def get_challenge(client):
    body = client.get("/api/v1/liveness/challenge").get_json()
    return body["token"], body["steps"]


def verify_live(client, document, frames, token, labels=STEP_LABELS, doc_type="AADHAAR"):
    return client.post("/api/v1/verify/live", json={
        "document": {"type": doc_type, "file": b64(document)},
        "biometric": {"frames": [b64(f) for f in frames],
                      "frame_steps": list(labels), "challenge": token},
    })


def _yunet_row(nose_x, rex=100.0, lex=160.0):
    """A minimal YuNet-shaped row: box, 5 landmarks (right eye, left eye, nose,
    mouth corners), confidence. Right eye is the one on the image-left."""
    return np.array([80, 80, 90, 90, rex, 120.0, lex, 120.0, nose_x, 150.0,
                     110.0, 180.0, 150.0, 180.0, 0.95], dtype=np.float32)


def test_live_yaw_proxy_tracks_head_turn(client, faces):
    # Nose centred between the eyes ~ 0. A turn to the person's RIGHT moves the
    # nose toward image-LEFT (smaller x) -> negative; to the LEFT -> positive.
    assert abs(backend.yaw_proxy(_yunet_row(130.0))) < 0.01
    assert backend.yaw_proxy(_yunet_row(118.0)) < -0.15
    assert backend.yaw_proxy(_yunet_row(142.0)) > 0.15
    assert backend.yaw_proxy(_yunet_row(100.0, rex=100.0, lex=100.0)) is None


def test_challenge_is_random_signed_and_single_use(client, faces):
    orders = set()
    for _ in range(30):
        token, steps = get_challenge(client)
        assert steps[0] == "CENTER" and steps[2] == "CENTER"
        assert {steps[1], steps[3]} == {"LEFT", "RIGHT"}
        orders.add(steps[1])
    assert orders == {"LEFT", "RIGHT"}, "the first direction should vary"

    token, _ = get_challenge(client)
    body, why = backend.open_challenge(token)
    assert body is not None and why is None
    tampered = token[:-4] + ("0000" if token[-4:] != "0000" else "1111")
    assert backend.open_challenge(tampered)[1] == "invalid"
    assert backend.open_challenge("garbage")[1] == "invalid"

    backend.consume_challenge(body)
    assert backend.open_challenge(token)[1] == "already used"

    original = backend.LIVE_CHALLENGE_TTL
    try:
        backend.LIVE_CHALLENGE_TTL = -5
        stale, _ = backend.issue_challenge()
    finally:
        backend.LIVE_CHALLENGE_TTL = original
    assert backend.open_challenge(stale)[1] == "expired"


def test_live_requires_inputs_and_a_valid_challenge(client, faces):
    card = make_id_card(faces["personA.jpg"], UID_1)
    a = faces["personA.jpg"]
    token, _ = get_challenge(client)

    assert client.post("/api/v1/verify/live", json={}).status_code == 422
    # too few frames
    assert verify_live(client, card, [a] * 3, token, [0, 1, 2]).status_code == 422
    # no / forged token
    response = client.post("/api/v1/verify/live", json={
        "document": {"type": "AADHAAR", "file": b64(card)},
        "biometric": {"frames": [b64(a)] * 12, "frame_steps": STEP_LABELS}})
    assert response.status_code == 422
    forged = verify_live(client, card, [a] * 12, "abc.def")
    assert forged.status_code == 422 and forged.get_json()["challenge_error"] == "invalid"

    # A challenge is good for ONE attempt: the replay is refused.
    first = verify_live(client, card, [a] * 12, token)
    assert first.status_code == 200
    replay = verify_live(client, card, [a] * 12, token)
    assert replay.status_code == 422
    assert replay.get_json()["challenge_error"] == "already used"


def test_live_static_photo_is_rejected(client, faces):
    """A still photo repeated as frames never turns, so the challenge fails."""
    reset_database()
    card = make_id_card(faces["personA.jpg"], UID_1)
    token, _ = get_challenge(client)
    body = verify_live(client, card, [faces["personA.jpg"]] * 12, token).get_json()
    print(f"    static -> {body['decision']} liveness={body['metrics']['liveness_score']}")
    assert body["decision"] == "REJECTED"
    assert any("challenge was not completed" in i for i in body["reasoning"]["blocking_issues"])


def test_live_different_face_mid_capture_is_rejected(client, faces):
    reset_database()
    card = make_id_card(faces["personA.jpg"], UID_1)
    a, b = faces["personA.jpg"], faces["personB.jpg"]
    token, _ = get_challenge(client)
    frames = [a, a, a, b, b, a, a, b, a, a, b, a]
    body = verify_live(client, card, frames, token).get_json()
    print(f"    swap -> {body['decision']} min_cos={body['liveness_analysis']['identity_min_cosine']}")
    assert body["decision"] == "REJECTED"
    assert any("different face" in i for i in body["reasoning"]["blocking_issues"])


def test_live_out_of_order_steps_are_refused(client, faces):
    card = make_id_card(faces["personA.jpg"], UID_1)
    token, _ = get_challenge(client)
    body = verify_live(client, card, [faces["personA.jpg"]] * 12, token,
                       labels=[3, 3, 3, 2, 2, 2, 1, 1, 1, 0, 0, 0]).get_json()
    assert body["decision"] == "REJECTED"
    assert any("out of order" in i for i in body["reasoning"]["blocking_issues"])


def _analyse_with_yaws(steps, nose_by_step):
    """Run analyse_live_frames with the face detector stubbed, so the yaw in each
    frame is controlled. Real distinct frames still drive the motion check."""
    rng = np.random.default_rng(5)
    frames = [b64(rng.integers(0, 255, (160, 160, 3), dtype=np.uint8))
              for _ in STEP_LABELS]
    noses = iter([nose_by_step[step] for step in STEP_LABELS])
    emb = np.ones(128, dtype=np.float32)
    real_detect, real_embed = backend.detect_faces, backend.compute_embedding
    try:
        backend.detect_faces = lambda img: (
            [{"box": (80, 80, 90, 90), "row": _yunet_row(float(next(noses))),
              "confidence": 0.95}], "yunet")
        backend.compute_embedding = lambda img, face: emb
        return backend.analyse_live_frames(frames, STEP_LABELS, steps)
    finally:
        backend.detect_faces, backend.compute_embedding = real_detect, real_embed


def test_live_analysis_follows_the_challenge_direction(client, faces):
    centre, right, left = 130.0, 116.0, 144.0       # nose x: person's right = smaller x
    steps = ["CENTER", "RIGHT", "CENTER", "LEFT"]

    good = _analyse_with_yaws(steps, {0: centre, 1: right, 2: centre, 3: left})
    print(f"    correct turns -> ok={good['ok']} score={good['liveness_score']}")
    assert good["ok"] is True and not good["blocking"]
    assert good["liveness_score"] >= 80
    assert all(r["ok"] for r in good["detail"]["step_results"])
    assert len(good["candidates"]) == 6              # the two CENTER steps

    # The same head movements but the opposite way round must NOT pass.
    swapped = _analyse_with_yaws(steps, {0: centre, 1: left, 2: centre, 3: right})
    assert swapped["ok"] is False
    assert any("challenge was not completed" in b for b in swapped["blocking"])

    # Never leaving the centre fails both turns.
    still = _analyse_with_yaws(steps, {0: centre, 1: centre, 2: centre, 3: centre})
    assert still["ok"] is False

    # Not coming back to centre between the turns fails the centre step.
    no_return = _analyse_with_yaws(steps, {0: centre, 1: right, 2: right, 3: left})
    assert no_return["ok"] is False


def test_live_genuine_capture_is_verified_and_stored(client, faces):
    """End-to-end /verify/live wiring with the liveness analysis stubbed to a
    clean pass: 1:1 match of the centred frames, decision and persistence."""
    reset_database()
    a = faces["personA.jpg"]
    det, _ = backend.detect_faces(a)
    emb = backend.compute_embedding(a, det[0])
    candidate = {"step": 0, "img": a, "face": det[0], "count": 1, "emb": emb,
                 "yaw": 0.0, "conf": 0.95}

    real_analyse = backend.analyse_live_frames
    try:
        backend.analyse_live_frames = lambda frames, labels, steps: {
            "ok": True, "blocking": [], "notes": [], "liveness_score": 92.0,
            "candidates": [candidate] * 4,
            "detail": {"challenge": steps, "face_ratio": 1.0, "identity_min_cosine": 0.98},
        }
        token, _ = get_challenge(client)
        response = verify_live(client, make_id_card(a, UID_1), [a] * 12, token)
    finally:
        backend.analyse_live_frames = real_analyse

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    print(f"    live genuine -> {body['decision']} face={body['metrics']['face_match_score']}")
    assert body["verification_mode"] == "live-active-liveness"
    assert body["decision"] in ("APPROVED", "REVIEW")
    assert body["face_verification"]["identity_verified"] is True
    assert body["face_verification"]["frames_compared"] == 4
    assert body["document_type_check"]["status"] == "match"
    listed = client.get("/api/v1/submissions").get_json()
    row = next(s for s in listed if s["id"] == body["submission_id"])
    assert row["verification_mode"] == "live"


def test_live_wrong_person_is_not_verified(client, faces):
    reset_database()
    a, b = faces["personA.jpg"], faces["personB.jpg"]
    det_b, _ = backend.detect_faces(b)
    candidate = {"step": 0, "img": b, "face": det_b[0], "count": 1,
                 "emb": backend.compute_embedding(b, det_b[0]), "yaw": 0.0, "conf": 0.95}
    real_analyse = backend.analyse_live_frames
    try:
        backend.analyse_live_frames = lambda frames, labels, steps: {
            "ok": True, "blocking": [], "notes": [], "liveness_score": 92.0,
            "candidates": [candidate] * 3, "detail": {"challenge": steps}}
        token, _ = get_challenge(client)
        body = verify_live(client, make_id_card(a, UID_1), [b] * 12, token).get_json()
    finally:
        backend.analyse_live_frames = real_analyse
    assert body["face_verification"]["identity_verified"] is False
    assert body["decision"] != "APPROVED"


def test_pose_endpoint(client, faces):
    reset_rate_limits()
    ok = client.post("/api/v1/liveness/pose", json={"frame": b64(faces["personA.jpg"])}).get_json()
    assert ok["face_found"] is True and isinstance(ok["yaw"], float)
    assert len(ok["box"]) == 4 and all(0 <= v <= 1 for v in ok["box"])
    blank = np.full((300, 300, 3), 128, dtype=np.uint8)
    assert client.post("/api/v1/liveness/pose", json={"frame": b64(blank)}).get_json()["face_found"] is False
    assert client.post("/api/v1/liveness/pose", json={"frame": "nope"}).status_code == 422


def test_document_check_catches_the_wrong_kind(client, faces):
    reset_rate_limits()
    card = make_id_card(faces["personA.jpg"], UID_1, title="UNIQUE IDENTIFICATION AUTHORITY")

    def check(declared, image=card):
        return client.post("/api/v1/document/check", json={
            "document": {"type": declared, "file": b64(image)}}).get_json()

    wrong = check("PASSPORT")
    print(f"    aadhaar card under PASSPORT -> {wrong['status']} ({wrong['message']})")
    assert wrong["status"] == "mismatch" and wrong["detected"] == "AADHAAR"
    assert wrong["face_on_document"] is True

    right = check("AADHAAR")
    assert right["status"] == "match" and right["evidence"]

    # A photo with no readable text cannot be confirmed either way.
    photo = faces["personA.jpg"]
    unknown = check("AADHAAR", photo)
    assert unknown["status"] == "unconfirmed"
    assert client.post("/api/v1/document/check", json={"document": {"file": "x"}}).status_code == 422


def test_verification_refuses_the_wrong_document_kind(client, faces):
    reset_database()
    a = faces["personA.jpg"]
    aadhaar = make_id_card(a, UID_1, title="UNIQUE IDENTIFICATION AUTHORITY")
    body = verify(client, aadhaar, a, "PASSPORT").get_json()
    print(f"    aadhaar uploaded as passport -> {body['decision']}")
    assert body["decision"] == "REJECTED"
    assert any("looks like an Aadhaar card" in i for i in body["reasoning"]["blocking_issues"])
    assert body["document_type_check"]["status"] == "mismatch"
    # The same card under the right label is not turned away for its type.
    ok = verify(client, aadhaar, a, "AADHAAR").get_json()
    assert ok["document_type_check"]["status"] == "match"
    assert ok["decision"] != "REJECTED"


def test_a_document_is_read_once_and_the_cache_keeps_no_raw_text(client, faces):
    """The page checks at upload and again on Run; the slow OCR must not run twice
    for the same picture, and what is remembered must be masked, not the card text."""
    reset_database()
    backend._DOC_ANALYSIS_CACHE.clear()
    a = faces["personA.jpg"]
    card = make_id_card(a, UID_1, title="UNIQUE IDENTIFICATION AUTHORITY")
    calls = {"n": 0}
    real = backend._ocr_text

    def counting(image):
        calls["n"] += 1
        return real(image)

    backend._ocr_text = counting
    try:
        def check(declared):
            return client.post("/api/v1/document/check", json={
                "document": {"type": declared, "file": b64(card)}}).get_json()
        assert check("PASSPORT")["status"] == "mismatch"
        assert check("AADHAAR")["status"] == "match"        # another choice, same picture
        body = verify(client, card, a, "AADHAAR").get_json()
        assert body["ocr_data"]["masked_id_number"] == "XXXX-XXXX-7058"
        print(f"    OCR runs for 3 requests on one card: {calls['n']}")
        assert calls["n"] == 1
    finally:
        backend._ocr_text = real

    remembered = repr(list(backend._DOC_ANALYSIS_CACHE.values()))
    assert "7058" in remembered and "9999" not in remembered and "4105" not in remembered
    assert "RAVI" not in remembered and "UNIQUE" not in remembered     # no raw card text

    # The cache is bounded: the oldest entries are dropped.
    real_analyse = backend._analyse_document_text
    backend._analyse_document_text = lambda image: {"marker": int(image[0, 0, 0])}
    try:
        for n in range(backend.DOC_ANALYSIS_CACHE_SIZE + 5):
            backend._document_analysis(np.full((4, 4, 3), n, dtype=np.uint8))
        assert len(backend._DOC_ANALYSIS_CACHE) == backend.DOC_ANALYSIS_CACHE_SIZE
    finally:
        backend._analyse_document_text = real_analyse
        backend._DOC_ANALYSIS_CACHE.clear()


def test_officer_keys_are_parsed_strictly(client, faces):
    parse = backend.parse_officer_keys
    keys = parse("OFFICER-01:aaaaaaaaaaaaaaaa1, OFFICER-02:bbbbbbbbbbbbbbbb2\nOFFICER-03:cccccccccccccccc3")
    assert [k[0] for k in keys] == ["OFFICER-01", "OFFICER-02", "OFFICER-03"]
    assert parse("") == [] and parse(None) == []
    assert parse("OFF:short") == []                                   # key too short
    assert parse("bad id:aaaaaaaaaaaaaaaa1") == []                    # space in the ID
    assert parse("nocolon") == []
    two = parse("A:aaaaaaaaaaaaaaaa1,A:bbbbbbbbbbbbbbbb2,B:aaaaaaaaaaaaaaaa1")
    assert two == [("A", "aaaaaaaaaaaaaaaa1")]                        # duplicate ID / key dropped
    assert parse("A:key-with-colon:aaaaaaaaaaaaaaaa")[0][1] == "key-with-colon:aaaaaaaaaaaaaaaa"
    print("    bad entries skipped, colons inside a key kept")


def test_personal_officer_keys(client, faces):
    """Each officer has their own key; the server, not the typist, says who ruled."""
    reset_database()
    saved = (backend.OFFICER_API_KEY, backend.OFFICER_KEYS)
    try:
        backend.OFFICER_API_KEY = "shared-key-for-reading-1"
        backend.OFFICER_KEYS = [("OFFICER-01", "personal-key-for-officer-one"),
                                ("OFFICER-02", "personal-key-for-officer-two")]
        one = {"X-API-Key": "personal-key-for-officer-one"}
        two = {"X-API-Key": "personal-key-for-officer-two"}
        shared = {"X-API-Key": "shared-key-for-reading-1"}

        # who am I
        assert client.get("/api/v1/officer/whoami").status_code == 401
        assert client.get("/api/v1/officer/whoami", headers={"X-API-Key": "nope"}).status_code == 401
        me = client.get("/api/v1/officer/whoami", headers=one).get_json()
        assert me["role"] == "personal" and me["officer_id"] == "OFFICER-01" and me["can_rule"]
        sh = client.get("/api/v1/officer/whoami", headers=shared).get_json()
        assert sh["role"] == "shared" and sh["can_rule"] is False
        # a non-ASCII header must not crash the server
        assert client.get("/api/v1/officer/whoami",
                          headers={"X-API-Key": "k\u00e9y"}).status_code == 401
        assert client.get("/health").get_json()["capabilities"]["personal_officer_keys"] == 2

        def new_case():
            card = make_id_card(faces["personA.jpg"], UID_1)
            return verify(client, card, faces["personA.jpg"]).get_json()["submission_id"]

        # both kinds of key can read the log
        assert client.get("/api/v1/submissions", headers=shared).status_code == 200
        assert client.get("/api/v1/submissions", headers=one).status_code == 200

        sid = new_case()
        url = f"/api/v1/submissions/{sid}/decision"
        # the shared key can no longer rule
        assert client.post(url, headers=shared, json={
            "officer_id": "ANYONE", "decision": "APPROVED"}).status_code == 403
        # signing in somebody else's name is refused
        assert client.post(url, headers=one, json={
            "officer_id": "OFFICER-02", "decision": "APPROVED"}).status_code == 403
        # the typed ID is optional: the key decides
        ok = client.post(url, headers=one, json={"decision": "REJECTED", "notes": "checked"})
        assert ok.status_code == 200 and ok.get_json()["reviewed_by"] == "OFFICER-01"
        # a second ruling, by the other officer, is still refused as already reviewed
        assert client.post(url, headers=two, json={"decision": "APPROVED"}).status_code == 409

        sid2 = new_case()
        done = client.post(f"/api/v1/submissions/{sid2}/decision", headers=two,
                           json={"officer_id": "OFFICER-02", "decision": "APPROVED"})
        assert done.status_code == 200 and done.get_json()["reviewed_by"] == "OFFICER-02"

        # the audit trail and the report both name the real officer
        rows = {r["id"]: r for r in client.get("/api/v1/submissions", headers=one).get_json()}
        assert rows[sid]["reviewed_by"] == "OFFICER-01"
        data = client.get("/api/v1/report?format=json", headers=one).get_json()
        assert set(data["rulings_by_officer"]) == {"OFFICER-01", "OFFICER-02"}
        html_text = client.get("/api/v1/report?format=html", headers=one).get_data(as_text=True)
        assert "Officer rulings" in html_text and "OFFICER-02" in html_text
        print(f"    rulings by officer: { {k: v['rulings'] for k, v in data['rulings_by_officer'].items()} }")

        # personal keys alone (no shared key) work too
        backend.OFFICER_API_KEY = ""
        assert client.get("/api/v1/submissions", headers=one).status_code == 200
        assert client.get("/api/v1/submissions", headers=shared).status_code == 401
        assert client.get("/health").get_json()["capabilities"]["officer_review"] is True

        # shared key only, as before: the officer types an ID
        backend.OFFICER_KEYS = []
        backend.OFFICER_API_KEY = "shared-key-for-reading-1"
        sid3 = new_case()
        legacy = client.post(f"/api/v1/submissions/{sid3}/decision", headers=shared,
                             json={"officer_id": "TYPED-ID", "decision": "APPROVED"})
        assert legacy.status_code == 200 and legacy.get_json()["reviewed_by"] == "TYPED-ID"
        who = client.get("/api/v1/officer/whoami", headers=shared).get_json()
        assert who["needs_typed_officer_id"] is True and who["can_rule"] is True
    finally:
        backend.OFFICER_API_KEY, backend.OFFICER_KEYS = saved


def test_database_url_and_status(client, faces):
    norm = backend._normalise_database_url
    assert norm("postgres://u:p@h:5432/d") == "postgresql+psycopg2://u:p@h:5432/d"
    assert norm("postgresql://u:p@h/d?sslmode=require") == "postgresql+psycopg2://u:p@h/d?sslmode=require"
    assert norm("postgresql+psycopg2://u:p@h/d") == "postgresql+psycopg2://u:p@h/d"
    assert norm("sqlite:///x.db") == "sqlite:///x.db"
    assert norm("  postgres://a@b/c ") == "postgresql+psycopg2://a@b/c"
    status = backend.database_status()
    assert status["reachable"] is True
    assert status["engine"] == ("postgresql" if backend.IS_POSTGRES else "sqlite")
    assert status["persistent"] is backend.IS_POSTGRES
    print(f"    database: {status}")


def test_unconfirmed_document_type_is_never_auto_approved(client, faces):
    assert backend.evaluate_risk(95, 95, 95, [], [], True)[1] == "APPROVED"
    overall, decision, reason = backend.evaluate_risk(
        95, 95, 95, [], [], True, document_type_confirmed=False)
    assert decision == "REVIEW" and "document type" in reason


def test_small_face_warning(client, faces):
    small = [{"box": (0, 0, 40, 50)}]
    big = [{"box": (0, 0, 200, 220)}]
    assert len(backend.face_size_warnings(small, big)) == 1
    assert "photo on the ID is small" in backend.face_size_warnings(small, big)[0]
    assert len(backend.face_size_warnings(small, small)) == 2
    assert backend.face_size_warnings(big, big) == []


def test_report_documents_the_verification_log(client, faces):
    reset_database()
    original = backend.OFFICER_API_KEY
    try:
        backend.OFFICER_API_KEY = "report-key"
        headers = {"X-API-Key": "report-key"}
        a, b = faces["personA.jpg"], faces["personB.jpg"]
        verify(client, make_id_card(a, UID_1), a)
        second = verify(client, make_id_card(a, UID_1), a).get_json()
        verify(client, make_id_card(b, UID_2), b)
        client.post(f"/api/v1/submissions/{second['submission_id']}/decision", headers=headers,
                    json={"officer_id": "OFFICER-07", "decision": "REJECTED",
                          "notes": "=HYPERLINK(\"http://evil\")"})

        assert client.get("/api/v1/report").status_code == 401
        assert client.get("/api/v1/report?format=pdf", headers=headers).status_code == 422

        data = client.get("/api/v1/report", headers=headers).get_json()
        print(f"    total={data['total_verifications']} rulings={data['officer_rulings']} "
              f"repeat={data['repeat_ids'][0]}")
        assert data["total_verifications"] == 3
        assert data["officer_rulings"] == 1
        assert data["by_mode"] == {"upload": 3}
        assert data["repeat_ids"][0]["attempts"] == 2          # same ID presented twice
        assert data["repeat_ids"][0]["masked_id"] == "XXXX-XXXX-7058"
        assert "rows" not in data

        csv_response = client.get("/api/v1/report?format=csv", headers=headers)
        assert csv_response.status_code == 200
        assert csv_response.mimetype == "text/csv"
        assert "attachment" in csv_response.headers["Content-Disposition"]
        text_csv = csv_response.get_data(as_text=True)
        assert text_csv.splitlines()[0].startswith("submission_id,created_at_utc")
        assert len(text_csv.strip().splitlines()) == 4
        assert "'=HYPERLINK" in text_csv and ",=HYPERLINK" not in text_csv   # no formula injection
        assert "9999 4105 7058" not in text_csv and "99994105" not in text_csv

        page = client.get("/api/v1/report?format=html", headers=headers)
        html_text = page.get_data(as_text=True)
        assert page.mimetype == "text/html"
        assert "verification activity report" in html_text
        assert "XXXX-XXXX-7058" in html_text and "OFFICER-07" in html_text
        assert "<script" not in html_text.lower()
        assert "HYPERLINK" not in html_text                     # officer notes are not in the HTML
        assert "default-src 'none'" in page.headers["Content-Security-Policy"]
    finally:
        backend.OFFICER_API_KEY = original


# --------------------------------------------------------------------------
# Runner
# --------------------------------------------------------------------------

TESTS = [
    test_health,
    test_input_validation,
    test_quality_gates_reject_blank_and_noise,
    test_face_verification_separates_identities,
    test_ocr_extracts_and_masks_id,
    test_masking_rules,
    test_genuine_applicant_scores_above_impostor,
    test_deduplication_same_person_same_id_is_allowed,
    test_deduplication_same_face_different_id_is_rejected,
    test_deduplication_ignores_a_different_person,
    test_id_number_parsing,
    test_wrong_face_is_never_approved,
    test_passport_and_aadhaar_of_one_person_is_not_fraud,
    test_impostor_attempt_does_not_poison_the_real_person,
    test_forwarded_header_cannot_dodge_rate_limit,
    test_original_database_is_migrated,
    test_officer_review_requires_configuration,
    test_officer_review_workflow,
    test_stats_reflect_overrides_and_duplicates,
    test_payload_size_limit,
    test_rate_limiting,
    test_large_photo_is_scaled_down,
    test_submission_not_found,
    test_live_yaw_proxy_tracks_head_turn,
    test_challenge_is_random_signed_and_single_use,
    test_live_requires_inputs_and_a_valid_challenge,
    test_live_static_photo_is_rejected,
    test_live_different_face_mid_capture_is_rejected,
    test_live_out_of_order_steps_are_refused,
    test_live_analysis_follows_the_challenge_direction,
    test_live_genuine_capture_is_verified_and_stored,
    test_live_wrong_person_is_not_verified,
    test_pose_endpoint,
    test_document_check_catches_the_wrong_kind,
    test_verification_refuses_the_wrong_document_kind,
    test_a_document_is_read_once_and_the_cache_keeps_no_raw_text,
    test_officer_keys_are_parsed_strictly,
    test_personal_officer_keys,
    test_database_url_and_status,
    test_unconfirmed_document_type_is_never_auto_approved,
    test_small_face_warning,
    test_report_documents_the_verification_log,
]


def selected_tests():
    if "--shard" not in sys.argv:
        return TESTS
    index, total = map(int, sys.argv[sys.argv.index("--shard") + 1].split("/"))
    assert 1 <= index <= total, "use --shard i/n with 1 <= i <= n"
    return TESTS[index - 1::total]


def main():
    tests = selected_tests()
    print("=" * 74)
    print("Identity Screening Backend - test suite")
    print("=" * 74)
    faces = ensure_fixtures()
    for name, image in faces.items():
        assert image is not None, f"fixture {name} failed to load"

    client = app.test_client()
    passed, failed = [], []

    for index, test in enumerate(tests, 1):
        name = test.__name__.replace("test_", "").replace("_", " ")
        print(f"\n[{index:2}/{len(tests)}] {name}")
        reset_rate_limits()
        started = time.perf_counter()
        try:
            test(client, faces)
        except Exception:
            failed.append(test.__name__)
            print("    FAILED")
            traceback.print_exc()
        else:
            passed.append(test.__name__)
            print(f"    ok ({time.perf_counter() - started:.1f}s)")

    print("\n" + "=" * 74)
    print(f"passed: {len(passed)}    failed: {len(failed)}")
    if failed:
        for name in failed:
            print(f"  FAILED: {name}")
    print("=" * 74)
    return 1 if failed else 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    finally:
        backend.engine.dispose()
        shutil.rmtree(_TMP_DIR, ignore_errors=True)
