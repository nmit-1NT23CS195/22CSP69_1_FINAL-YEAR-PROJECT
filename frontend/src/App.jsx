import React, { useMemo, useState } from 'react';
import PlaceBuddyDashboard from './PlaceBuddyDashboard';
import Dashboard from './pages/Dashboard';
import Onboarding from './pages/Onboarding';
import Quiz from './components/mcq/Quiz';
import VideoInterview from './components/interview/VideoInterview';
import AmbientBackground from './components/common/AmbientBackground';
import { QuizProvider } from './context/QuizContext';
import { AppProvider, useApp } from './context/AppContext';
import { AssessmentProvider } from './context/AssessmentContext';

const KNOWN_INTERVIEW_SKILLS = [
  'python', 'java', 'sql', 'react', 'fastapi', 'dsa',
  'docker', 'kubernetes', 'aws', 'linux', 'git',
  'typescript', 'javascript', 'node.js', 'express.js', 'mongodb', 'postgresql', 'redis',
  'pytorch', 'tensorflow', 'scikit-learn', 'machine learning', 'deep learning', 'mlops', 'llm', 'rag',
  'tableau', 'pandas', 'bigquery', 'ci/cd', 'terraform', 'ansible', 'next.js', 'tailwind css',
  'rest api', 'graphql', 'pytest', 'unit testing', 'os', 'networking',
];

function extractResumeSkills(appContext, extractedResumeText) {
  const ordered = [];
  const seen = new Set();
  const pushSkill = (raw) => {
    const s = String(raw || '').trim();
    if (!s) return;
    const low = s.toLowerCase();
    if (!seen.has(low)) {
      seen.add(low);
      ordered.push(low);
    }
  };

  // 1. Check Module A structured state if exposed on AppContext or persisted in localStorage
  const readStoredJson = (key) => {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  };

  const candidates = [
    appContext?.deepResult,
    appContext?.coreResult,
    appContext?.atsResult,
    readStoredJson('placebuddy_deep_result'),
    readStoredJson('placebuddy_core_result'),
    readStoredJson('placebuddy_ats_result'),
  ].filter(Boolean);

  // Prioritize unverified_skills first
  for (const src of candidates) {
    const unverified =
      src?.skill_matrix?.unverified_skills ||
      src?.unverified_skills ||
      [];
    if (Array.isArray(unverified)) {
      unverified.forEach(pushSkill);
    }
  }

  // Next add top skill_matrix entries (array of objects/strings or verified_competencies)
  for (const src of candidates) {
    const sm = src?.cognitive_analysis?.skill_matrix || src?.skill_matrix;
    if (Array.isArray(sm)) {
      sm.forEach((item) => {
        if (typeof item === 'string') pushSkill(item);
        else pushSkill(item?.skill_name || item?.skill || item?.name);
      });
    } else if (sm && typeof sm === 'object') {
      (sm.verified_competencies || []).forEach(pushSkill);
    }
    if (Array.isArray(src?.matched_skills)) {
      src.matched_skills.forEach(pushSkill);
    }
  }

  if (Array.isArray(appContext?.unverifiedSkills)) {
    appContext.unverifiedSkills.forEach(pushSkill);
  }
  if (Array.isArray(appContext?.resumeSkills)) {
    appContext.resumeSkills.forEach(pushSkill);
  }

  // 2. Fallback: scan extractedResumeText captured during onboarding
  if (ordered.length === 0 && extractedResumeText) {
    const textLow = extractedResumeText.toLowerCase();
    for (const skill of KNOWN_INTERVIEW_SKILLS) {
      const escaped = skill.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const regex = new RegExp(`(^|[^a-z0-9])${escaped}([^a-z0-9]|$)`, 'i');
      if (regex.test(textLow)) {
        pushSkill(skill);
      }
    }
  }

  return ordered.slice(0, 12);
}

// ── Inner app — only rendered once onboarding is complete ────────────────────
function AppInner() {
  const appContext = useApp();
  const { isOnboarded, initialTargetRole, extractedResumeText } = appContext;
  const [view, setView] = useState('dashboard');

  const resumeSkills = useMemo(
    () => extractResumeSkills(appContext, extractedResumeText),
    [appContext, extractedResumeText]
  );

  // Gate: show onboarding until resume + role are captured
  if (!isOnboarded) {
    return (
      <div className="relative min-h-screen bg-[#E9E1F2] text-[#242424]">
        <AmbientBackground />
        <div className="relative z-10">
          <Onboarding />
        </div>
      </div>
    );
  }

  const renderView = () => {
    switch (view) {
      case 'dashboard':
        return <Dashboard onViewChange={setView} />;

      case 'ats':
        return <PlaceBuddyDashboard onBack={() => setView('dashboard')} />;

      case 'mcq':
        // Technical diagnostic — Quiz manages its own layout
        return (
          <Quiz
            key="mcq"
            moduleType="technical"
            onBackToDashboard={() => setView('dashboard')}
          />
        );

      case 'aptitude':
        // Aptitude assessment — reuses Quiz component with aptitude moduleType
        return (
          <Quiz
            key="aptitude"
            moduleType="aptitude"
            onBackToDashboard={() => setView('dashboard')}
          />
        );

      case 'interview':
        // Module D: Video Mock Interview
        return (
          <VideoInterview
            targetRole={initialTargetRole || 'Software Engineer'}
            resumeSkills={resumeSkills}
            userId={appContext?.userId || 'anonymous'}
            onBack={() => setView('dashboard')}
          />
        );

      default:
        return <Dashboard onViewChange={setView} />;
    }
  };

  return (
    <div className="relative min-h-screen bg-[#E9E1F2] text-[#242424]">
      <AmbientBackground />
      <div className="relative z-10">
        {renderView()}
      </div>
    </div>
  );
}

// ── Root — providers wrapping order: AppProvider > AssessmentProvider > QuizProvider ──
export default function App() {
  return (
    <AppProvider>
      <AssessmentProvider>
        <QuizProvider>
          <AppInner />
        </QuizProvider>
      </AssessmentProvider>
    </AppProvider>
  );
}
