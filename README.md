# PlaceBuddy

**AI-Driven Multimodal Analytics Platform for Student Skill Assessment and Placement Readiness Prediction**

---

## Overview

PlaceBuddy is a full-stack placement readiness and job-application acceleration platform designed to evaluate engineering students across resume quality, technical breadth, foundational cognitive aptitude, and spoken/behavioral interview delivery, unifying all four diagnostics into a Placement Readiness Score (PRS).

- **Module A — Cognitive ATS Insights:** Dual-stream PyMuPDF + Tesseract OCR resume ingestion, linear $O(N)$ FlashText Aho-Corasick skill extraction with synonym normalization, SpaCy NER timeline estimation, TF-IDF n-gram relevance, `all-MiniLM-L6-v2` semantic similarity, a 7-signal deterministic scoring engine, and two-stage progressive Gemini forensic auditing.
- **Module B — Technical Diagnostic:** Adaptive 10-question technical MCQ assessment streamed from PostgreSQL in sub-30ms via Server-Sent Events (SSE).
- **Module C — Foundational Aptitude & Reasoning:** Calibrated 10-question diagnostic spanning quantitative aptitude, logical reasoning, and verbal comprehension.
- **Module D — Video Mock Interview:** Browser WebRTC (`getUserMedia` / `MediaRecorder`) 5-question interview pipeline (30s prep → 2m recording) backed by a 405-prompt rubric bank, concurrent `FFmpeg` audio extraction, thread-safe `OpenCV` video quality inspection, singleton `faster-whisper` (`tiny.en`) speech-to-text, `librosa` acoustic analysis (WPM, pauses, filler density), batched LLM rubric grading, and difficulty-weighted scoring (`0.85×` / `1.00×` / `1.15×`).
- **Placement Readiness Score (PRS) Engine:** Unified telemetry pipeline (`assessment_events`) feeding a two-phase scoring architecture: **Phase 1** deterministic cold-start score synthesis across Modules A–D, followed by **Phase 2** hybrid XGBoost + LSTM longitudinal prediction.

---

## System Architecture

```
+-----------------------------------------------------------------------------------+
|                                CLIENT LAYER                                       |
|  React 18 + Vite Web App (Port 5173)        Chrome Manifest V3 Autofill Extension |
|  Onboarding -> 2x2 Bento Dashboard           (Extension_PlaceBuddy, sibling dir)  |
|  Modules A (ATS) | B (MCQ) | C (Aptitude) | D (Video Interview)                   |
+---------------------------------------+-------------------------------------------+
                                        | HTTP / FormData / SSE
                                        v
+-----------------------------------------------------------------------------------+
|                       FASTAPI BACKEND (Port 8080, Python 3.11+)                   |
|                                                                                   |
|  [Module A: ATS Pipeline]          [Modules B & C: Stream]   [Module D: Interview]|
|  PyMuPDF + Tesseract OCR           /api/assessment/stream    /api/interview/*     |
|  FlashText Trie + RapidFuzz        Sub-30ms Pure DB SSE      FFmpeg + OpenCV (cv2)|
|  TF-IDF + MiniLM-L6-v2 + SpaCy     (Zero live LLM calls)     Singleton tiny.en    |
|  7-Signal Formula + Core/Deep LLM                            Whisper + Librosa    |
|                                                              + LLM Rubric Grader  |
+---------------------------------------+-------------------------------------------+
                                        | SQLAlchemy ORM + Startup Migrations
                                        v
+-----------------------------------------------------------------------------------+
|                       DATA & PERSISTENCE LAYER (PostgreSQL 15+)                   |
|  • mcq_questions         (Technical MCQ bank)                                     |
|  • aptitude_questions    (Quantitative, Logical, Verbal bank)                     |
|  • interview_questions   (405 rubric-backed prompts: 210 role, 150 skill, 45 STAR)|
|  • interview_results     (Saved multimodal interview reports & scores)             |
|  • assessment_events     (Normalized cross-module PRS telemetry -> PRS Engine)    |
+-----------------------------------------------------------------------------------+
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18, Vite 5, Tailwind CSS, Lucide Icons, Recharts, jsPDF, WebRTC (`MediaRecorder`) |
| **Backend API** | FastAPI, Uvicorn, Pydantic V2, SQLAlchemy, Psycopg2 |
| **NLP & ML** | PyMuPDF (`fitz`), Tesseract OCR, FlashText, SpaCy (`en_core_web_sm`), Scikit-learn (TF-IDF), `sentence-transformers` (`all-MiniLM-L6-v2`), RapidFuzz |
| **Audio / Video & LLM** | `faster-whisper` (`tiny.en` CTranslate2), `FFmpeg`, OpenCV (`cv2`), `librosa`, Google Gemini API |
| **Database** | PostgreSQL 15+ |
| **Companion Subsystem** | Chrome Manifest V3 Extension (`Extension_PlaceBuddy` + FastAPI port `8000` micro-service) |

---

## Repository Structure

```
22CSP69_1_FINAL-YEAR-PROJECT/
├── README.md
├── PLACEBUDDY_SYSTEM_HANDOFF.md
├── backend/
│   ├── app/
│   │   ├── api/routes/
│   │   │   ├── assessment_router.py          # Dual-module SSE stream (Modules B & C)
│   │   │   ├── ats.py                        # /ats/score, /ats/score/core, /ats/score/deep
│   │   │   ├── interview_router.py           # Module D /questions, /submit, /latest
│   │   │   ├── mcq_router.py                 # AI-cached MCQ generation
│   │   │   ├── prs.py                        # PRS routes
│   │   │   ├── resume.py                     # /resume/upload text extraction
│   │   │   ├── roles.py                      # /roles/ standardized role catalog
│   │   │   └── skills.py                     # /skills/extract FlashText endpoint
│   │   ├── core/                             # Config & Gemini HTTP client
│   │   ├── data/                             # Roles, skills, synonyms & priority dictionaries
│   │   ├── db/                               # SQLAlchemy engine, ORM models & startup migrations
│   │   ├── services/                         # ATS, NLP, Role matching, Media, Whisper, LLM graders
│   │   └── main.py                           # FastAPI entrypoint & CORS setup
│   ├── data/interview_bank/                  # 405 Module D JSON prompts (role/skill/behavioral)
│   ├── scripts/
│   │   └── seed_interview_bank.py            # Seeder & --sync reconciliation for Module D
│   ├── requirements.txt
│   └── run.py
├── frontend/
│   ├── src/
│   │   ├── api/mcqService.js
│   │   ├── components/
│   │   │   ├── common/AmbientBackground.jsx
│   │   │   ├── interview/VideoInterview.jsx  # Module D multimodal interview UI
│   │   │   └── mcq/{Quiz.jsx,QuizResult.jsx}
│   │   ├── context/{AppContext.jsx,AssessmentContext.jsx,QuizContext.jsx}
│   │   ├── pages/{Dashboard.jsx,Onboarding.jsx}
│   │   ├── App.jsx
│   │   └── PlaceBuddyDashboard.jsx           # Module A ATS diagnostics UI
│   ├── package.json
│   └── tailwind.config.js
└── scripts/
    ├── seed_questions.py                     # Technical MCQ seeder
    ├── seed_aptitude.py                      # Aptitude MCQ seeder
    └── mega_hydrate_db.py                    # Bulk offline question bank hydration
```

---

## Local Setup & Database Seeding

### Prerequisites
- Python **3.11+**
- Node.js **18+** / **20+** LTS & `npm`
- PostgreSQL **15+** running locally (default port `5432`, database `placebuddy_db`)
- `ffmpeg` installed and accessible on system `PATH` (required for Module D audio extraction)
- *(Optional)* Tesseract OCR on system `PATH` for scanned image-only PDF resumes

### 1. Configure Backend Environment

Create `backend/app/.env`:

```env
DATABASE_URL="postgresql://postgres:your_password@localhost:5432/placebuddy_db"
GEMINI_API_KEY="AIzaSyYourGeminiApiKeyHere..."
```

### 2. Backend Setup, Database Seeding & Startup (Port 8080)

```powershell
cd backend
python -m venv venv
.\venv\Scripts\activate
pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Seed Module B, C, and D question banks (idempotent)
python ../scripts/seed_questions.py
python ../scripts/seed_aptitude.py
python scripts/seed_interview_bank.py --sync

# Start FastAPI server on http://127.0.0.1:8080
python run.py
```

Interactive OpenAPI / Swagger docs are served at `http://127.0.0.1:8080/docs`.

### 3. Frontend Setup & Startup (Port 5173)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in Chrome/Edge (with camera/microphone permission enabled for Module D).

---

## Authors & Project Guide

- **Authors:**
  - **Rishwik Mishra** (`1NT23CS195`)
  - **Kopal Vajpayee** (`1NT23CS114`)
- **Guide:** **Dr. Dileep Reddy Bolla**
- **Department:** Department of Computer Science & Engineering, **Nitte Meenakshi Institute of Technology (NMIT), Bengaluru**
