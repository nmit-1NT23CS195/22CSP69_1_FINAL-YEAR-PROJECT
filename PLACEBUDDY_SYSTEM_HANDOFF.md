# PlaceBuddy — Complete Technical Architecture & System Handoff Guide

> **Target Audience / Purpose**: Comprehensive technical handoff and system dossier for engineers, AI assistants, and evaluators. Documents the verified architectural blueprint, pipeline walkthrough, database schemas, API contracts, and current status across **System A (Main Web Platform & Multimodal ML Pipeline)** and **System B (Autonomous Browser Extension & Ghostwriter Subsystem)**.

---

## 1. Current System Status & Milestone Summary

| Component | Status | Verified Details |
|---|---|---|
| **Module A — Cognitive ATS Insights** | Complete & Verified | Fixed `'Full Stack'` (plus `'Frontend Engineer'`, `'Backend Developer'`, `'AI/ML Engineer'`, `'DevOps'`, `'Software Engineer'`) via canonical `ROLE_ALIASES`, `resolve_role_key()`, and case-insensitive `rapidfuzz` matching on `POST /ats/score/core`. Fixed missing `ChevronRight` import & `setResumeFile` wiring in `PlaceBuddyDashboard.jsx` / `AppContext.jsx`. |
| **Module B — Technical Diagnostic** | Complete & Verified | `POST /api/assessment/stream` serves 10 DB-backed technical MCQs in sub-30ms via SSE; `Quiz.jsx` consumes pre-streamed `technicalQuestions` directly with clean `err.detail` fallback handling. |
| **Module C — Aptitude & Reasoning** | Complete & Verified | `POST /api/assessment/stream` serves 10 DB-backed quantitative/logical/verbal MCQs; `Dashboard.jsx` & `AssessmentContext.jsx` cleanly reset stream state on error or EOF. |
| **Module D — Video Mock Interview** | **Complete** | 405-question rubric-backed bank (`210` role + `150` skill + `45` behavioral) synced via `backend/scripts/seed_interview_bank.py --sync`; canonical `normalize_role()` + strict difficulty routing in `interview_router.py`; thread-safe top-level `cv2`/`librosa` imports + `FFmpeg` + singleton `faster-whisper` (`tiny.en`) + batched LLM rubric grading; `interview_results` additive migrations + shared `assessment_events` table; unified light editorial UI theme in `VideoInterview.jsx`. |
| **Next Stage — PRS Engine** | Next Milestone | Final Placement Readiness Score (`PRSService`): **Phase 1** cold-start deterministic formula combining `assessment_events` across Modules A–D, followed by **Phase 2** XGBoost & LSTM hybrid ensemble. |

---

## 2. Codebase Cleanliness & Repository Lineage (`PathPilot` Clarification)

- **`PathPilot-main` was completely removed** from the workspace; neither System A nor System B imports or depends on it.
- The string `"PathPilot"` appears only as a sample student STAR project story fixture inside `Extension_PlaceBuddy/popup.js` and `Extension_PlaceBuddy/backend/main.py` prompt examples.

---

## 3. Executive Summary & Ecosystem Overview

```
┌────────────────────────────────────────────────────────────────────────────────────────┐
│                                   PLACEBUDDY ECOSYSTEM                                 │
├───────────────────────────────────────────┬────────────────────────────────────────────┤
│  SYSTEM A: Main Web Platform (Port 8080)  │  SYSTEM B: Autonomous Extension (Port 8000)│
├───────────────────────────────────────────┼────────────────────────────────────────────┤
│ • Module A: Two-Stage Progressive ATS     │ • Manifest V3 Autonomous Form Autofiller   │
│   - /ats/score/core: Deterministic + Core │ • 4-Slot Encrypted Client Vault            │
│   - /ats/score/deep: Forensic LLM Audit   │ • Local Regex Mapping (Zero Network Lag)   │
│ • Deterministic 7-Signal Scoring Formula  │ • Shadow DOM & Deep Iframe Piercer         │
│ • Module B & C: Dual-Module SSE Stream    │ • React Synthetic Event / VDOM Bypass      │
│ • Module D: Video Mock Interview          │ • Base64 PDF Resume Auto-Attachment        │
│   - WebRTC Capture -> FFmpeg + OpenCV     │ • Ghostwriter (Phase 4.0) HITL AI Generator│
│   - Singleton faster-whisper (tiny.en)    │ • Strict EuroProfile Pydantic Schema       │
│   - Batched LLM Rubric Evaluation         │ • Ephemeral RAM Processing (GDPR Art. 25)  │
│ • Unified PRS Telemetry (assessment_events)│ • Live SPA MutationObserver Retargeting   │
└───────────────────────────────────────────┴────────────────────────────────────────────┘
```

---

## 4. High-Level System Architecture

```mermaid
graph TD
    subgraph ClientLayer["Client Layer"]
        RF["React 18 + Vite Web App<br/>(Port 5173)<br/>Modules A, B, C, D (Light Theme)"]
        EXT["Chrome MV3 Extension<br/>(Extension_PlaceBuddy)"]
    end

    subgraph SystemA["System A: Main Backend (Port 8080)"]
        ATS_API["ATS API Routes<br/>(ats.py / resume.py / skills.py / roles.py)"]
        ASSESS_API["Dual-Module SSE Stream<br/>(assessment_router.py / mcq_router.py)"]
        IV_API["Video Interview API<br/>(interview_router.py)"]
        PRS_API["PRS Engine (Next Stage)<br/>(assessment_events -> PRSService)"]

        subgraph NLP_Pipeline["Module A: Deterministic NLP & ML Pipeline"]
            OCR["PyMuPDF + Tesseract OCR"]
            FT["FlashText Trie + Synonym Mapping"]
            NER["SpaCy NER YoE Extractor"]
            TFIDF["Scikit-Learn TF-IDF N-Grams"]
            EMB["all-MiniLM-L6-v2 Cosine Similarity"]
            SCORE["7-Signal Deterministic Engine"]
        end

        subgraph Media_Pipeline["Module D: Multimodal Media & Rubric Pipeline"]
            FFMPEG["FFmpeg 16kHz Mono WAV Extraction"]
            CV2["OpenCV Brightness & Blur Checks"]
            WHISPER["Singleton faster-whisper (tiny.en)"]
            LIBROSA["Librosa Acoustics (WPM, Pauses, Fillers)"]
            IV_LLM["Batched LLM Rubric Grader"]
        end
    end

    subgraph StorageLayer["PostgreSQL 15+ & Static Data Layer"]
        PG_MCQ[(mcq_questions & aptitude_questions)]
        PG_IV[(interview_questions: 405 rows<br/>interview_results & assessment_events)]
        ROLES_DB[(enriched_roles_dictionary.json<br/>+ interview_bank/*.json)]
    end

    RF -->|Module A| ATS_API
    ATS_API --> NLP_Pipeline
    RF -->|Modules B & C| ASSESS_API
    ASSESS_API --> PG_MCQ
    RF -->|Module D| IV_API
    IV_API --> Media_Pipeline
    IV_API --> PG_IV
    PG_IV -.->|Telemetry Handoff| PRS_API
    ATS_API --> ROLES_DB
    IV_API --> ROLES_DB
```

---

## 5. Repository Structure

```
PlaceBuddy_FYP/
├── 22CSP69_1_FINAL-YEAR-PROJECT/            # System A: Git-tracked Main Platform Repo
│   ├── README.md                            # Project overview, architecture & setup guide
│   ├── PLACEBUDDY_SYSTEM_HANDOFF.md         # This system handoff & architecture dossier
│   ├── backend/                             # FastAPI Backend Service (Port 8080)
│   │   ├── app/
│   │   │   ├── api/routes/
│   │   │   │   ├── assessment_router.py     # Pure DB Dual-Module SSE Stream (Modules B & C)
│   │   │   │   ├── ats.py                   # ATS endpoints: /score, /score/core, /score/deep
│   │   │   │   ├── interview_router.py      # Module D: /questions, /submit, /latest + normalize_role()
│   │   │   │   ├── mcq_router.py            # Self-populating AI cache MCQ generator
│   │   │   │   ├── prs.py                   # Legacy/PRS route scaffold
│   │   │   │   ├── resume.py                # Resume text extraction (/resume/upload)
│   │   │   │   ├── roles.py                 # Role listing (/roles/)
│   │   │   │   └── skills.py                # FlashText skill extraction (/skills/extract)
│   │   │   ├── core/
│   │   │   │   ├── config.py                # Environment configuration
│   │   │   │   └── llm_client.py            # Shared Gemini API client wrapper
│   │   │   ├── data/
│   │   │   │   ├── enriched_roles_dictionary.json
│   │   │   │   ├── skills_dictionary.json
│   │   │   │   ├── synonyms_mapping.json
│   │   │   │   └── priority_skills.json
│   │   │   ├── db/
│   │   │   │   ├── database.py              # SQLAlchemy engine, SessionLocal & get_db
│   │   │   │   ├── models.py                # Question, AptitudeQuestion, InterviewQuestion,
│   │   │   │   │                            # InterviewResult, AssessmentEvent + migrations
│   │   │   │   └── session.py
│   │   │   ├── services/
│   │   │   │   ├── ats_service.py           # 10-Stage ATS Orchestrator (Core & Deep)
│   │   │   │   ├── data_repository.py       # LRU-cached JSON repository layer
│   │   │   │   ├── experience_service.py    # SpaCy NER & regex YoE extractor
│   │   │   │   ├── interview_evaluation_service.py # Batched LLM rubric grader
│   │   │   │   ├── llm_service.py           # Dual concurrent Gemini ensemble
│   │   │   │   ├── media_processing_service.py # FFmpeg + cv2 + singleton tiny.en Whisper + librosa
│   │   │   │   ├── nlp_service.py           # FlashText Aho-Corasick keyword extractor
│   │   │   │   ├── resume_service.py        # PyMuPDF parser + Tesseract OCR fallback
│   │   │   │   ├── role_service.py          # ROLE_ALIASES + case-insensitive RapidFuzz matching
│   │   │   │   ├── scoring_service.py       # 7-Signal Deterministic & Hybrid Scoring Engine
│   │   │   │   ├── semantic_service.py      # all-MiniLM-L6-v2 cosine similarity
│   │   │   │   ├── skill_loader.py          # Priority skill loader
│   │   │   │   └── tfidf_service.py         # Scikit-learn TF-IDF n-gram relevance
│   │   │   └── main.py                      # FastAPI app, CORS, table creation & startup migrations
│   │   ├── data/interview_bank/             # 405 calibrated Module D prompts
│   │   │   ├── role_questions.json          # 210 role-specific technical prompts
│   │   │   ├── skill_questions.json         # 150 skill-specific technical prompts
│   │   │   └── behavioral_questions.json    # 45 behavioral STAR prompts
│   │   ├── scripts/
│   │   │   └── seed_interview_bank.py       # Idempotent seeder & --sync cleanup tool
│   │   ├── requirements.txt
│   │   └── run.py                           # Uvicorn entrypoint (Port 8080)
│   ├── frontend/                            # React 18 + Vite Web App (Port 5173)
│   │   ├── src/
│   │   │   ├── api/mcqService.js
│   │   │   ├── components/
│   │   │   │   ├── common/AmbientBackground.jsx
│   │   │   │   ├── interview/VideoInterview.jsx # Module D (Light Editorial Theme)
│   │   │   │   └── mcq/{Quiz.jsx,QuizResult.jsx}
│   │   │   ├── context/{AppContext.jsx,AssessmentContext.jsx,QuizContext.jsx}
│   │   │   ├── pages/{Dashboard.jsx,Onboarding.jsx}
│   │   │   ├── App.jsx
│   │   │   └── PlaceBuddyDashboard.jsx      # Module A ATS Dashboard
│   │   ├── package.json
│   │   ├── tailwind.config.js
│   │   └── vite.config.js
│   └── scripts/                             # MCQ & Aptitude seeders
│       ├── mega_hydrate_db.py
│       ├── seed_aptitude.py
│       └── seed_questions.py
│
└── Extension_PlaceBuddy/                    # System B: Autonomous Chrome MV3 Extension
    ├── manifest.json
    ├── background.js
    ├── content.js
    ├── popup.html & popup.js
    └── backend/                             # Extension FastAPI micro-service (Port 8000)
```

---

## 6. Module Walkthroughs & Core Mechanics

### Module A — Cognitive ATS Insights (`ats.py`, `ats_service.py`, `role_service.py`, `scoring_service.py`)
- **Role Resolution Fix**: `role_service.py` normalizes short/UI role strings (`"Full Stack"` → `"full stack developer"`, `"Frontend Engineer"` → `"front end developer"`, `"Backend Developer"` → `"back end developer"`, `"AI/ML Engineer"` → `"machine learning engineer"`, `"DevOps"` → `"devops engineer"`) via `ROLE_ALIASES`, `resolve_role_key()`, `get_role_entry()`, and case-insensitive `rapidfuzz` matching (`processor=utils.default_process`), with graceful skill extraction fallback for unknown role titles.
- **Deterministic 7-Signal ATS Formula**:
  $$S_{\text{deterministic}} = 0.40 S_{\text{tech}} + 0.15 S_{\text{sem}} + 0.10 S_{\text{tfidf}} + 0.10 S_{\text{soft}} + 0.10 S_{\text{action}} + 0.05 S_{\text{kw}} + 0.10 S_{\text{qual}}$$
- **Two-Stage Progressive Execution**: `/ats/score/core` returns deterministic scores + Core LLM audit (`CoreScoringSchema`) immediately; `/ats/score/deep` runs asynchronous forensic skill matrix, brutal interview questions, and DSA bridges (`ForensicAnalysisSchema`).

### Modules B & C — Technical Diagnostic & Foundational Aptitude (`assessment_router.py`, `AssessmentContext.jsx`, `Quiz.jsx`)
- `POST /api/assessment/stream` resolves 10 technical MCQs (`mcq_questions`) and 10 aptitude MCQs (`aptitude_questions`) in a single SSE stream (`active_module_ready`, `secondary_module_ready`, `stream_complete`) with zero live LLM latency.
- `Quiz.jsx` immediately consumes `technicalQuestions` or `aptitudeQuestions` from `AssessmentContext`, keeping `/ats/score/core` → `/api/mcq/generate` only as an ad-hoc fallback with parsed `err.detail` reporting.
- `Dashboard.jsx` resets `launchingModule` whenever `streamError` fires or no questions are returned so module cards never lock up.

### Module D — Video Mock Interview (`interview_router.py`, `media_processing_service.py`, `interview_evaluation_service.py`, `VideoInterview.jsx`)
- **405-Question Bank**: Synchronized into PostgreSQL `interview_questions` via `python scripts/seed_interview_bank.py --sync` (`210` role + `150` skill + `45` behavioral).
- **Skill-Aware & Strict Difficulty Routing**: `GET /api/interview/questions` applies `normalize_role()` and selects 5 prompts across resume skill tags, role-core technical questions, and behavioral STAR prompts while strictly preserving the requested difficulty (`easy`, `medium`, `hard`), falling back only to adjacent difficulty (`easy ↔ medium`, `hard ↔ medium`) as a last resort.
- **Local Multimodal Processing (`media_processing_service.py`)**:
  - Top-level thread-safe imports for `cv2`, `numpy`, and `librosa` (`CV2_AVAILABLE` / `LIBROSA_AVAILABLE` guards) to eliminate `asyncio.to_thread` lazy-import races.
  - Concurrent `FFmpeg` 16kHz mono WAV extraction, OpenCV brightness/Laplacian blur inspection, singleton `faster-whisper` (`tiny.en`, `int8`), and `librosa` WPM/pause/filler density computation.
- **Batched LLM Evaluation & Multipliers**: Evaluates all 5 transcripts against their rubrics (`technical_correctness`, `relevance`, `completeness`, `star_structure_score`), applies difficulty multipliers (`easy`: `0.85×`, `medium`: `1.00×`, `hard`: `1.15×`), persists full reports to `interview_results`, and writes a normalized `0.0–1.0` telemetry record to `assessment_events` (`module_type="interview"`).
- **Unified Light Editorial UI**: `VideoInterview.jsx` uses PlaceBuddy's light `#F5F4F8` canvas, `bg-white` cards (`border-slate-200/80`, `shadow-sm`), dark `#141418` headings, `bg-zinc-900` action buttons, light difficulty cards (`0.85×` / `1.00×` / `1.15×`), and color-coded `Technical` / `Behavioral` & `Easy` / `Medium` / `Hard` badges across all phases (Setup, Init, Prep, Recording, Submitting, Results).

---

## 7. Next Stage: Final Placement Readiness Score (PRS) Engine

All upstream data contracts are in place (`assessment_events` table + `/api/interview/latest` + ATS and MCQ scores):
1. **Phase 1 — Cold-Start Deterministic `PRSService`**: Aggregate normalized `[0.0, 1.0]` scores across Module A (ATS), Module B (Technical MCQ), Module C (Aptitude), and Module D (Video Mock Interview) from `assessment_events` with difficulty multipliers and domain weights to produce the live composite PRS dashboard score (`0–100`) and actionable gap breakdown.
2. **Phase 2 — Hybrid ML Ensemble**: Train and serve XGBoost (tabular cross-module readiness features) + LSTM (longitudinal assessment progression over repeated attempts) once user history accumulates.

---

## 8. Database Schema & API Quick Reference

### PostgreSQL Tables (`backend/app/db/models.py`)
- `mcq_questions` (`Question`): Technical MCQs keyed by `skill`, `forensic_tier`, `difficulty`, `seniority_tier`.
- `aptitude_questions` (`AptitudeQuestion`): Quantitative, logical, verbal MCQs keyed by `category`, `topic`, `difficulty`.
- `interview_questions` (`InterviewQuestion`): 405 calibrated Module D prompts (`role`, `question_type`, `difficulty`, `rubric`, `tags`).
- `interview_results` (`InterviewResult`): Full Module D evaluation reports (`user_id`, `target_role`, `difficulty`, `overall_score`, `normalized_score`, `detailed_report`, `created_at`) with idempotent `run_startup_migrations()` checks.
- `assessment_events` (`AssessmentEvent`): Unified PRS telemetry log (`user_id`, `module_type`, `raw_score`, `normalized_score`, `difficulty_multiplier`, `metadata_json`, `created_at`).

### Main Backend Endpoints (`http://127.0.0.1:8080`)
| Method | Endpoint | Purpose |
|---|---|---|
| `POST` | `/resume/upload` | Extract plain text from uploaded PDF/DOCX/TXT resume |
| `GET` | `/roles/` | Return standardized job role list |
| `POST` | `/skills/extract` | Extract normalized skills via FlashText |
| `POST` | `/ats/score/core` | Stage 1 ATS scoring (deterministic 7-signal + Core LLM) |
| `POST` | `/ats/score/deep` | Stage 2 asynchronous forensic LLM audit |
| `POST` | `/api/assessment/stream` | Dual-module SSE stream for Technical (B) & Aptitude (C) |
| `POST` | `/api/mcq/generate` | Ad-hoc DB-cached / Gemini-backed MCQ generation |
| `GET` | `/api/interview/questions` | Fetch 5 role/skill/difficulty-matched Module D prompts |
| `POST` | `/api/interview/submit` | Process 5 WebM video uploads & grade via Whisper + LLM |
| `GET` | `/api/interview/latest` | Fetch latest saved interview summary for Dashboard |
| `POST` | `/api/prs/...` | PRS Engine endpoints *(next stage)* |

---

## 9. Setup & Verification Checklist

```powershell
# Backend (Port 8080)
cd 22CSP69_1_FINAL-YEAR-PROJECT/backend
.\venv\Scripts\activate
pip install -r requirements.txt
python scripts/seed_interview_bank.py --sync
python run.py

# Frontend (Port 5173)
cd 22CSP69_1_FINAL-YEAR-PROJECT/frontend
npm install
npm run build   # verify zero bundle errors
npm run dev
```
- **Environment (`backend/app/.env`)**: `DATABASE_URL="postgresql://postgres:<password>@localhost:5432/placebuddy_db"` and `GEMINI_API_KEY="<your-key>"`.
- **FFmpeg Requirement**: `ffmpeg` must be installed and available on system `PATH` for Module D audio extraction.
