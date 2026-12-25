# 🛡️ AI-Assisted Identity & Document Screening System

[![Smart India Hackathon](https://img.shields.io/badge/SIH-2026-orange.svg)](https://sih.gov.in/)
[![Problem Statement](https://img.shields.io/badge/ID-SIH26188-blue.svg)](https://sih.gov.in/)
[![Stack](https://img.shields.io/badge/Stack-Python_|_OpenCV_|_Flask_|_React-brightgreen.svg)]()
[![Face Match](https://img.shields.io/badge/Face_Match-YuNet_%2B_SFace-success.svg)]()

> Automated identity verification for law-enforcement and border-control workflows:
> it compares the photograph on an ID document against a live selfie, reads and
> masks the document's ID number, scores capture quality, and records an auditable
> decision — approve, escalate, or reject.

* **Problem Statement ID:** SIH26188
* **Theme:** Smart Automation / Homeland Security & Law Enforcement
* **Executing Agency:** Ministry of Home Affairs (MHA)

---

## 1. What it actually does

| Stage | Technique | Implementation |
|-------|-----------|----------------|
| **Intake gating** | Resolution, blank/solid-colour, exposure and blur checks | Laplacian variance + standard-deviation gates |
| **Face detection** | YuNet DNN with 5-point facial landmarks | `cv2.FaceDetectorYN`, pre-trained (OpenCV Zoo) |
| **1:1 face verification** | 128-d face embeddings, cosine similarity | `cv2.FaceRecognizerSF` (SFace), threshold **0.363** |
| **1:N de-duplication** | The face is searched against earlier verified submissions | Same face + different number of the same ID type → REJECTED |
| **Document OCR** | Text extraction, ID-format and Aadhaar checksum validation | Tesseract via `pytesseract` |
| **Privacy masking** | Full ID numbers never persisted | `1234 5678 9218` → `XXXX-XXXX-9218` |
| **Passive liveness** | Focus, detail and colour-realism heuristics (upload mode) | OpenCV (see honesty note below) |
| **Active liveness** | Guided live-camera challenge, like a sign-in check: look straight, turn one way, look straight, turn the other way (random order, signed, one use). The server re-measures every step from the frames | YuNet landmarks + SFace consistency |
| **Document type check** | Reads the card text and refuses a document that is not the type chosen (an Aadhaar uploaded under Passport is flagged the moment it is uploaded) | Tesseract keywords + ID-number formats |
| **Activity report** | Printable HTML report and CSV of the verification log: counts per decision, document type, day and ID number, officer rulings | `GET /api/v1/report` |
| **Risk decision** | Weighted score → APPROVED / REVIEW / REJECTED | Document 40%, face match 35%, liveness 25% |
| **Officer review** | Officer approves or rejects; the automated result is kept | API-key protected endpoint |
| **Audit trail** | Submission records + append-only action log | SQLAlchemy (SQLite, or PostgreSQL via `DATABASE_URL`), UUID-keyed |

### Face-verification check

Reproduced by `tests/test_backend.py` on two sample photographs. This is a sanity
check on two people, **not** an accuracy figure: false-accept and false-reject
rates still need measuring on a proper dataset.

| Comparison | Cosine similarity | Verified? |
|------------|------------------:|-----------|
| Same image against itself | **1.000** | ✅ yes |
| **Same person**, capture rotated 7°, blurred, brightened, downscaled 40%, JPEG-60 | **0.831** | ✅ yes |
| **Two different people** | **0.130** | ❌ no (correctly refused) |

A **0.70 cosine separation** between the genuine and impostor case is wide
compared with the 0.363 threshold. The degraded-capture result matters most: a
pixel-correlation method collapses under rotation and blur, whereas an embedding
model does not — that gap is the evidence this is real face recognition and not
image similarity.

---

## 2. What is and is not claimed

Being precise about this is deliberate, because an identity system that
overstates its guarantees is worse than one that states its limits.

**Genuinely model-driven**
- Face **detection** — YuNet, a pre-trained DNN.
- Face **matching** — SFace, pre-trained, 128-dimensional embeddings compared by
  cosine similarity. Both run on CPU through OpenCV's DNN backend; no GPU needed.

**Heuristic, not trained classifiers**
- **Liveness** and **document authenticity** scores are *image forensics*: focus,
  detail richness, exposure and colour realism. They raise the cost of a careless
  attack and catch photocopies, blank frames and badly degraded captures. They
  will **not** stop a determined presentation attack (a high-quality printed
  face, a replayed video, or a deepfake).
- The **live camera** mode adds an *active* check: the person is guided through
  centre, turn, centre, turn the other way (the first direction is random and the
  challenge is a signed, single-use token). The server re-measures the head position
  in every frame, and checks that the same face stayed in view and the frames were
  not frozen. That defeats a still photo held up to the camera and a clip recorded for
  a different challenge, but not a live replay of someone else's video, a 3-D mask or
  a deepfake.
- The **document type check** is keyword and number-format matching on OCR text. A card
  too small or blurry to read is reported as "could not confirm" and can only reach an
  officer (never an automatic approval); it is not treated as a mismatch.
- Trained anti-spoofing / deepfake / document-forgery models are **future work**,
  documented in the project blueprint and deliberately not claimed here.

Every score returned is computed from the submitted pixels. Nothing is
hard-coded or simulated. If the model weights are missing the service still
runs — degrading to Haar detection plus correlation matching — and says so
honestly in `GET /health`.

---

## 3. Quick start

### Backend (Flask API)

```bash
# 1. Environment
python -m venv venv
# Windows PowerShell:  .\venv\Scripts\Activate.ps1
# Linux / macOS:       source venv/bin/activate
pip install -r requirements.txt

# 2. Face models (~38 MB, not committed to git)
python download_models.py

# 3. Run
python identity_screening_backend.py       # http://localhost:5000
```

**Tesseract OCR** is a separate system binary that `pytesseract` only wraps:

| Platform | Install |
|----------|---------|
| Windows | [UB-Mannheim installer](https://github.com/UB-Mannheim/tesseract/wiki), then add its folder to `PATH` |
| Debian / Ubuntu | `sudo apt install tesseract-ocr` |
| macOS | `brew install tesseract` |

Without it the API still runs and face verification is unaffected — OCR is
skipped, document scores are capped at 82 so an unreadable document can never be
auto-approved on appearance alone, and `/health` reports `"ocr": false`.

Confirm what is live:

```bash
curl http://localhost:5000/health
```

### Frontend (officer web console)

```bash
cd sih-mobile
npm install
npm run dev            # http://localhost:5173
```

To point a build at a deployed API, set `VITE_API_BASE_URL`:

```bash
VITE_API_BASE_URL=https://your-api.onrender.com npm run build
```

---

## 4. API reference

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/health` | Liveness probe + which engines (detector / matcher / OCR) are active |
| `POST` | `/api/v1/verify/identity` | Run a full screening from a document photo + a selfie photo |
| `POST` | `/api/v1/document/check` | Instant check at upload: is this the document type that was chosen? Nothing is stored |
| `GET` | `/api/v1/liveness/challenge` | Start a guided head-turn check: random steps and a signed one-use token |
| `POST` | `/api/v1/liveness/pose` | Head direction of one camera frame, polled while the person is guided |
| `POST` | `/api/v1/verify/live` | Real-time screening: document + the guided capture `{biometric: {frames, frame_steps, challenge}}` |
| `GET` | `/api/v1/report` | The verification log as a document: `?format=html` (printable), `csv` or `json`; needs `X-API-Key` |
| `GET` | `/api/v1/submissions` | Officer audit queue, newest first (`?limit=`, `?decision=`) |
| `GET` | `/api/v1/submissions/<id>` | One submission plus its audit trail |
| `POST` | `/api/v1/submissions/<id>/decision` | Officer ruling: `{officer_id, decision, notes}`, needs `X-API-Key` |
| `GET` | `/api/v1/stats` | Aggregate counters for the dashboard |

<details>
<summary><b>POST /api/v1/verify/identity</b> — request and response</summary>

**Request**
```json
{
  "document": { "type": "AADHAAR", "file": "data:image/png;base64,..." },
  "biometric": { "selfie": "data:image/png;base64,..." },
  "user_id": "optional-officer-or-applicant-ref"
}
```

**Response (abridged)**
```json
{
  "submission_id": "0f0b...",
  "decision": "REVIEW",
  "reason": "Moderate confidence: escalated to a verification officer.",
  "metrics": {
    "document_authenticity_score": 73.73,
    "liveness_score": 77.49,
    "face_match_score": 93.86,
    "overall_score": 81.72
  },
  "face_verification": {
    "method": "SFace 128-d embedding, cosine similarity",
    "cosine_similarity": 0.8697,
    "same_identity_threshold": 0.363,
    "identity_verified": true,
    "faces_on_document": 1,
    "faces_on_selfie": 1
  },
  "ocr_data": { "masked_id_number": "XXXX-XXXX-9218", "detected_id_type": "AADHAAR" },
  "reasoning": {
    "passed_checks": ["Intake quality gate", "1:1 face verification", "Passive liveness"],
    "failed_checks": ["ID number format validation"],
    "blocking_issues": []
  }
}
```

Returns `422` when either image is missing or undecodable. A submission that
fails intake gating still returns `200` with `decision: "REJECTED"` and the
reasons listed in `blocking_issues`, so the refusal is always explainable.
</details>

### Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `DATABASE_URL` | `sqlite:///identity_screening.db` | A PostgreSQL URL (`postgres://...` from Neon, Supabase, Render) keeps the log across restarts. Verified on PostgreSQL 16 |
| `MODEL_DIR` | `./ml_models` | Where the `.onnx` weights live |
| `PORT` | `5000` | Listen port |
| `CORS_ORIGINS` | `*` | Restrict to the frontend origin in production |
| `APPROVE_THRESHOLD` / `REVIEW_THRESHOLD` | `85` / `70` | Decision bands |
| `OFFICER_KEYS` | unset | One key per officer: `OFFICER-01:key,OFFICER-02:key`. The server reads who is acting from the key, so a ruling cannot be signed in someone else's name. Make keys with `python make_officer_keys.py OFFICER-01 OFFICER-02` |
| `OFFICER_API_KEY` | unset | A shared key. Alone it behaves as before (officer types an ID). Together with `OFFICER_KEYS` it can only *read* |
| `PROTECT_READ_ENDPOINTS` | `false` | Refuse reads when no key is configured |
| `ENABLE_DEDUP` | `true` | `false` stops storing face embeddings |
| `MAX_CONTENT_MB` | `12` | Largest accepted request |
| `VERIFY_RATE_LIMIT_PER_MIN` / `READ_RATE_LIMIT_PER_MIN` | `20` / `120` | Per-IP limits |
| `TRUSTED_PROXY_HOPS` | `0` | Proxies that append to `X-Forwarded-For`. At `0` behind a proxy, all clients share one limit |

> **Without `OFFICER_KEYS` or `OFFICER_API_KEY`, anyone who can reach the API can read the audit log.**

#### Officer keys

1. `python make_officer_keys.py OFFICER-01 OFFICER-02` prints the `OFFICER_KEYS` line and each officer's own key.
2. Paste the line into the server environment (Render → Environment). Give each officer **only their key**, privately.
3. In the page's *Officer Audit Log* tab the officer pastes their key; the page shows *Signed in as OFFICER-01* and
   fills the ID in itself. `GET /api/v1/officer/whoami` answers that question.
4. With personal keys in place the shared `OFFICER_API_KEY` can only read: a ruling with it, or with a typed
   name that is not the key owner's, is refused (403). To revoke an officer, delete their entry and redeploy.

Keys are at least 16 characters; shorter or duplicate entries are skipped and logged. Keys live in the
server environment, never in git.

### Tests

```bash
python tests/test_backend.py               # everything
python tests/test_backend.py --shard 1/4   # one quarter, to run in parallel
```

---

## 5. Deployment

**API — Docker / Render.** The `Dockerfile` installs Tesseract and the OpenCV
runtime libraries, bakes in the face weights, drops to a non-root user and serves
via gunicorn. `render.yaml` is a ready blueprint (Render → New → Blueprint).

```bash
docker build -t sih-identity-api .
docker run -p 5000:5000 sih-identity-api
```

**Frontend — any static host.** `cd sih-mobile && npm run build` emits `dist/`.
Build with `VITE_API_BASE_URL` set to the deployed API.

### Keeping the log (PostgreSQL)

Without `DATABASE_URL` the audit trail is a SQLite file, which a free host **wipes on every restart or
redeploy**. To keep it:

1. Create a free PostgreSQL database (Neon: neon.tech, or Supabase). Copy its connection string
   (`postgresql://user:password@host/dbname?sslmode=require`).
2. Render → the service → Environment → set `DATABASE_URL` to that string. Redeploy.
3. Check `/health`: `"storage": {"engine": "postgresql", "persistent": true, "reachable": true}`, and the
   report says *PostgreSQL database (kept across restarts and redeploys)*.

Tables are created and older schemas migrated on start-up. If the database is not reachable the server retries
for about 25 seconds (managed databases wake slowly), then stops with a clear error that does not print the
password. A full test run against PostgreSQL 16 is done with `TEST_DATABASE_URL=postgresql://... python tests/test_backend.py`.

> Render's own free Postgres is deleted after 30 days; Neon / Supabase free databases are not.
> The log holds only masked IDs, scores and decisions, never images or raw ID numbers.
>
> ⚠️ **Concurrency.** The container runs a single gunicorn worker on purpose:
> OpenCV DNN nets are not safe to call concurrently, and each extra worker holds
> its own copy of the weights. Scale with memory, not optimism.

---

## 6. Project structure

```
.
├── identity_screening_backend.py   # Flask API: CV pipeline, scoring, audit trail
├── download_models.py              # Fetches YuNet + SFace from OpenCV Zoo
├── requirements.txt                # Pinned backend dependencies
├── Dockerfile / .dockerignore      # API container (Tesseract + OpenCV + gunicorn)
├── tests/test_backend.py           # End-to-end test suite
├── render.yaml                     # Render blueprint
├── ml_models/                      # .onnx weights (git-ignored, downloaded)
└── sih-mobile/                     # Officer web console (Vite + React Native Web)
    ├── index.html / index.web.js
    ├── App.jsx
    ├── vite.config.js              # aliases react-native -> react-native-web
    └── src/
        ├── screens/ScreeningScreen.jsx
        └── services/api.js
```

---

## 7. Roadmap

- [ ] Trained passive anti-spoofing model (replace the liveness heuristic)
- [ ] Document-forgery CNN — tamper, splice and reprint detection
- [ ] Deepfake detection (frequency-domain + transformer)
- [ ] Vector index (FAISS) for de-duplication; it currently scans the latest 5,000 records
- [x] Active liveness: head-turn challenge from the live camera (done, heuristic)
- [x] Active liveness: guided head-turn challenge with a random, signed, one-use sequence (done, heuristic)
- [ ] More challenge types (blink, smile) and a trained anti-spoofing model
- [x] Per-officer keys: the server decides who ruled, the officer ID cannot be typed freely
- [x] PostgreSQL support so the log survives restarts (set `DATABASE_URL`)
- [ ] Key rotation without a redeploy, and an officer-management page
- [ ] Role-based officer auth (JWT + MFA) and per-decision SHAP explanations
- [ ] Postgres + object storage for retained, encrypted evidence

---

## 8. Privacy & compliance notes

Full ID numbers are masked before storage — only the last four digits survive.
Submitted images are held in memory for the duration of the request and are
never written to disk. **A 128-number face embedding is stored per submission**
for de-duplication. That is biometric data; `ENABLE_DEDUP=false` turns it off. Any real deployment handling live citizen
data additionally needs encryption at rest, retention limits, access logging and
a DPIA; those are **not** satisfied by this prototype.

---

*Built for Smart India Hackathon 2026 — Problem Statement SIH26188.*
