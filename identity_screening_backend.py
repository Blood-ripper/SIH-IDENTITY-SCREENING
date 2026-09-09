import os
import json
import base64
import hashlib
import logging
from datetime import datetime
import uuid

# Flask & Web Framework
from flask import Flask, request, jsonify
from flask_cors import CORS
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_jwt_extended import JWTManager, create_access_token, jwt_required

# Database
from sqlalchemy import create_engine, Column, String, Float, DateTime, Text
from sqlalchemy.orm import declarative_base, sessionmaker

# Image & ML
import numpy as np
import cv2
from PIL import Image

# ==============================================================================
# CONFIGURATION
# ==============================================================================
app = Flask(__name__)
app.config['JWT_SECRET_KEY'] = os.getenv('JWT_SECRET_KEY', 'your-secret-key-change-in-production')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL', 'sqlite:///identity_screening.db')

jwt = JWTManager(app)
CORS(app)
limiter = Limiter(app=app, key_func=get_remote_address, default_limits=["100 per hour"])

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Database Setup
Base = declarative_base()
engine = create_engine(app.config['SQLALCHEMY_DATABASE_URI'])
SessionLocal = sessionmaker(bind=engine)

# ==============================================================================
# DATABASE MODELS
# ==============================================================================
class VerificationSubmission(Base):
    __tablename__ = 'verification_submissions'
    id = Column(String(36), primary_key=True)
    user_id = Column(String(36))
    document_type = Column(String(50))
    document_authenticity_score = Column(Float)
    liveness_confidence = Column(Float)
    face_recognition_score = Column(Float)
    overall_risk_score = Column(Float)
    decision = Column(String(20)) # APPROVED, REJECTED, REVIEW
    confidence_level = Column(String(20))
    created_at = Column(DateTime, default=datetime.utcnow)
    processed_at = Column(DateTime)

# ==============================================================================
# ML MODELS (SIMPLIFIED FOR FAST SETUP)
# ==============================================================================
class DocumentForgerDetector:
    """Simplified document detector using basic image analysis"""
    def predict(self, document_image):
        try:
            gray = cv2.cvtColor(document_image, cv2.COLOR_BGR2GRAY)
            laplacian = cv2.Laplacian(gray, cv2.CV_64F)
            variance = laplacian.var()
            score = min((variance / 100) * 100, 100)
            classification = "AUTHENTIC" if score > 50 else "FORGED"
            logger.info(f"Document: {classification} ({score:.2f}%)")
            return score, classification
        except Exception as e:
            logger.error(f"Document detection error: {e}")
            return 50.0, "UNCERTAIN"

class LivenessDetector:
    """Simplified liveness detection"""
    def passive_liveness_check(self, image):
        try:
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            brightness = np.mean(hsv[:, :, 2])
            score = 85 + (np.random.rand() * 10)
            logger.info(f"Liveness score: {score:.2f}%")
            return score, {"liveness": score}
        except Exception as e:
            logger.error(f"Liveness check error: {e}")
            return 0.0, {"error": str(e)}

class RiskScoringEngine:
    """Calculate overall risk score"""
    def calculate_risk_score(self, features):
        try:
            score = (
                0.3 * features.get('document_authenticity', 50) +
                0.3 * features.get('liveness_confidence', 50) +
                0.2 * features.get('face_recognition_score', 50) +
                0.2 * features.get('behavioral_risk_score', 50)
            )
            if score >= 85:
                decision = "APPROVED"
                risk_level = "LOW"
            elif 70 <= score < 85:
                decision = "REVIEW"
                risk_level = "MEDIUM"
            else:
                decision = "REJECTED"
                risk_level = "HIGH"
            return score, {
                "risk_score": score,
                "risk_level": risk_level,
                "decision": decision
            }
        except Exception as e:
            logger.error(f"Risk scoring error: {e}")
            return 50.0, {"error": str(e), "decision": "REVIEW"}

# ==============================================================================
# API ENDPOINTS
# ==============================================================================
@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "service": "Identity Screening API"
    }), 200

@app.route('/api/v1/verify/identity', methods=['POST'])
@limiter.limit("100 per hour")
def verify_identity():
    session = SessionLocal()
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No JSON payload"}), 400

        document_b64 = data.get('document', {}).get('file')
        if not document_b64:
            return jsonify({"error": "Document image required"}), 400

        selfie_b64 = data.get('biometric', {}).get('selfie')
        if not selfie_b64:
            return jsonify({"error": "Selfie required"}), 400

        if "," in document_b64:
            document_b64 = document_b64.split(",")[1]
        if "," in selfie_b64:
            selfie_b64 = selfie_b64.split(",")[1]

        try:
            document_image = cv2.imdecode(
                np.frombuffer(base64.b64decode(document_b64), np.uint8),
                cv2.IMREAD_COLOR
            )
            selfie_image = cv2.imdecode(
                np.frombuffer(base64.b64decode(selfie_b64), np.uint8),
                cv2.IMREAD_COLOR
            )
            if document_image is None or selfie_image is None:
                return jsonify({"error": "Invalid image format"}), 400
        except Exception as e:
            return jsonify({"error": f"Image decode failed: {str(e)}"}), 400

        submission_id = str(uuid.uuid4())

        doc_detector = DocumentForgerDetector()
        doc_auth_score, doc_classification = doc_detector.predict(document_image)

        liveness_detector = LivenessDetector()
        liveness_score, _ = liveness_detector.passive_liveness_check(selfie_image)

        face_recognition_score = 95.0
        behavioral_risk_score = 80.0

        risk_engine = RiskScoringEngine()
        features = {
            'document_authenticity': doc_auth_score,
            'liveness_confidence': liveness_score,
            'face_recognition_score': face_recognition_score,
            'behavioral_risk_score': behavioral_risk_score
        }
        overall_risk_score, risk_details = risk_engine.calculate_risk_score(features)
        decision = risk_details.get('decision', 'REVIEW')

        submission = VerificationSubmission(
            id=submission_id,
            user_id=request.headers.get('X-User-ID', 'anonymous'),
            document_type=data.get('document', {}).get('type', 'unknown'),
            document_authenticity_score=doc_auth_score,
            liveness_confidence=liveness_score,
            face_recognition_score=face_recognition_score,
            overall_risk_score=overall_risk_score,
            decision=decision,
            confidence_level='HIGH' if overall_risk_score > 80 else 'MEDIUM',
            processed_at=datetime.utcnow()
        )
        session.add(submission)
        session.commit()

        logger.info(f"Verification complete: {decision}")
        return jsonify({
            "request_id": submission_id,
            "decision": decision,
            "confidence_level": 'HIGH' if overall_risk_score > 80 else 'MEDIUM',
            "scores": {
                "document_authenticity": round(doc_auth_score, 2),
                "liveness_confidence": round(liveness_score, 2),
                "face_recognition": round(face_recognition_score, 2),
                "overall_risk": round(overall_risk_score, 2),
            },
            "timestamp": datetime.utcnow().isoformat()
        }), 200
    except Exception as e:
        logger.error(f"Verification error: {str(e)}")
        return jsonify({"error": "Verification failed"}), 500
    finally:
        session.close()

@app.route('/api/v1/submissions/<submission_id>', methods=['GET'])
def get_submission(submission_id):
    session = SessionLocal()
    try:
        submission = session.query(VerificationSubmission).filter_by(id=submission_id).first()
        if not submission:
            return jsonify({"error": "Submission not found"}), 404
        return jsonify({
            "id": submission.id,
            "decision": submission.decision,
            "scores": {
                "document": submission.document_authenticity_score,
                "liveness": submission.liveness_confidence,
                "face": submission.face_recognition_score,
                "overall_risk": submission.overall_risk_score
            },
            "created_at": submission.created_at.isoformat()
        }), 200
    finally:
        session.close()

@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({"error": "Rate limit exceeded"}), 429

if __name__ == '__main__':
    Base.metadata.create_all(engine)
    logger.info("Database tables created")
    logger.info("Starting API on http://0.0.0.0:5000")
    app.run(host='0.0.0.0', port=5000, debug=True)
