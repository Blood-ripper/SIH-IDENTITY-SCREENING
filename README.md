cd C:\Users\Shiva\sih-hackathon

Set-Content -Path "README.md" -Value @'
# 🛡️ AI-Powered Identity & Document Screening System (SIH26188)

[![Smart India Hackathon](https://img.shields.io/badge/SIH-2026-orange.svg)](https://sih.gov.in/)
[![Problem Statement](https://img.shields.io/badge/ID-SIH26188-blue.svg)](https://sih.gov.in/)
[![Tech Stack](https://img.shields.io/badge/Stack-Python_|_OpenCV_|_Flask_|_React_Native-brightgreen.svg)]()
[![Status](https://img.shields.io/badge/Status-Fully_Operational-success.svg)]()

> **Automated, Zero-Trust Identity Verification via Computer Vision, OCR Heuristics, and Biometric Defense for Law Enforcement & Border Security.**

---

## 📖 1. Project Overview & Target Audience
* **Problem Statement ID:** SIH26188
* **Theme / Domain:** Smart Automation / Homeland Security & Law Enforcement
* **Executing Agency:** Ministry of Home Affairs (MHA)

Engineered for **Law Enforcement Officers, Border Control Personnel, and Government Portals**. It instantly catches forged documents, low-resolution photocopies, screen replay artifacts, and identity mismatches before manual human escalation is required.

---

## ✨ 2. Core Functional Modules
* **Multi-Artifact Ingestion & Validation:** Simultaneously ingests identity credentials (Aadhaar, Passport, Driving License, Voter ID) and live biometric selfies.
* **OpenCV Heuristic Edge Analysis:** Evaluates document crispness via Laplacian variance ($\nabla^2 I$) and filters out blank or solid-color spoofing attempts via standard deviation gates[cite: 2].
* **OCR & Field Data Extraction:** Parses text attributes (Name, DOB, ID Reference) while executing compliance-ready privacy masking (e.g., masking Aadhaar UIDs to `XXXX-XXXX-9218`).
* **1:1 Biometric Face Verification:** Leverages Haar Cascades to detect, crop, and normalize facial regions of interest (ROIs) for histogram correlation matching.
* **Persistent SQLite Audit Trail:** Commits immutable transaction records complete with submission UUIDs, individual risk component breakdowns, and timestamps[cite: 2].

---

## 🚀 3. Quick-Start Terminal Guide (Copy & Paste)

### Step A: Setup & Run Backend (Python Flask)
```powershell
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python identity_screening_backend.py
