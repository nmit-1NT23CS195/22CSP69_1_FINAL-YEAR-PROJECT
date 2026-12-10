import React, { useCallback, useEffect, useMemo, useState } from 'react';
import PlaceBuddyDashboard from './PlaceBuddyDashboard';
import Dashboard from './pages/Dashboard';
import Onboarding from './pages/Onboarding';
import LandingPage from './pages/LandingPage';
import LoginPage from './pages/LoginPage';
import Quiz from './components/mcq/Quiz';
import VideoInterview from './components/interview/VideoInterview';
import AmbientBackground from './components/common/AmbientBackground';
import { QuizProvider, useQuiz } from './context/QuizContext';
import { AppProvider, useApp } from './context/AppContext';
import { AssessmentProvider, useAssessment } from './context/AssessmentContext';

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

  for (const src of candidates) {
    const unverified =
      src?.skill_matrix?.unverified_skills ||
      src?.unverified_skills ||
      [];
    if (Array.isArray(unverified)) {
      unverified.forEach(pushSkill);
    }
  }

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

function readBrowserLocation() {
  return {
    pathname: (window.location.pathname || '/').replace(/\/+$/, '') || '/',
    search: window.location.search || '',
  };
}

function viewToPath(viewName) {
  switch (viewName) {
    case 'landing':    return '/';
    case 'login':      return '/login';
    case 'onboarding': return '/onboarding';
    case 'dashboard':  return '/dashboard';
    case 'ats':        return '/ats';
    case 'mcq':        return '/quiz';
    case 'aptitude':   return '/aptitude';
    case 'interview':  return '/interview';
    default:           return '/dashboard';
  }
}

function AppInner() {
  const appContext = useApp();
  const {
    isAuthenticated,
    authLoading,
    hasProfile,
    isOnboarded,
    initialTargetRole,
    extractedResumeText,
    userId,
    logout,
  } = appContext;
  const { resetQ10 } = useQuiz();
  const { resetAssessment } = useAssessment();

  const [loc, setLoc] = useState(readBrowserLocation);

  const navigate = useCallback((target) => {
    const [rawPath, rawSearch] = target.split('?');
    const cleanPath = (rawPath || '/').replace(/\/+$/, '') || '/';
    const cleanSearch = rawSearch ? `?${rawSearch}` : '';
    const full = `${cleanPath}${cleanSearch}`;
    if (window.location.pathname + window.location.search !== full) {
      window.history.pushState({}, '', full);
    }
    setLoc({ pathname: cleanPath, search: cleanSearch });
  }, []);

  const handleViewChange = useCallback((viewName) => {
    navigate(viewToPath(viewName));
  }, [navigate]);

  useEffect(() => {
    const onPopState = () => setLoc(readBrowserLocation());
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  const resumeSkills = useMemo(
    () => extractResumeSkills(appContext, extractedResumeText),
    [appContext, extractedResumeText]
  );

  const handleSignOut = useCallback(() => {
    resetQ10();
    resetAssessment();
    logout();
    navigate('/');
  }, [resetQ10, resetAssessment, logout, navigate]);

  const queryParams = new URLSearchParams(loc.search);
  const nextParam = queryParams.get('next') || '/onboarding';
  const normalizedNext = nextParam === '/ats' ? '/ats' : '/onboarding';

  const pathname = loc.pathname;
  const isProtected = ['/onboarding', '/dashboard', '/ats', '/quiz', '/mcq', '/aptitude', '/interview'].includes(pathname);

  // Guard protected routes while preserving intended destination for /ats vs /onboarding
  useEffect(() => {
    if (authLoading) return;
    if (!isAuthenticated && isProtected) {
      const targetNext = pathname === '/ats' ? '/ats' : '/onboarding';
      const loginUrl = `/login?next=${encodeURIComponent(targetNext)}`;
      window.history.replaceState({}, '', loginUrl);
      setLoc({ pathname: '/login', search: `?next=${encodeURIComponent(targetNext)}` });
    }
  }, [authLoading, isAuthenticated, isProtected, pathname]);

  if (authLoading && isProtected) {
    return (
      <div className="min-h-screen bg-[#F5F4F8] flex items-center justify-center text-sm font-bold text-slate-600">
        Restoring your PlaceBuddy session…
      </div>
    );
  }

  if (pathname === '/') {
    return <LandingPage onNavigate={navigate} />;
  }

  if (pathname === '/login') {
    if (isAuthenticated) {
      if (normalizedNext === '/ats') {
        return <PlaceBuddyDashboard onBack={() => navigate('/dashboard')} />;
      }
      return hasProfile || isOnboarded ? (
        <Dashboard
          onViewChange={handleViewChange}
          onEditProfile={() => navigate('/onboarding')}
          onSignOut={handleSignOut}
        />
      ) : (
        <Onboarding
          onCompleteRedirect={() => navigate('/dashboard')}
          onBack={hasProfile ? () => navigate('/dashboard') : undefined}
        />
      );
    }
    return <LoginPage nextTarget={normalizedNext} onNavigate={navigate} />;
  }

  if (!isAuthenticated) {
    return <LoginPage nextTarget={pathname === '/ats' ? '/ats' : '/onboarding'} onNavigate={navigate} />;
  }

  if (pathname === '/onboarding') {
    return (
      <div className="relative min-h-screen bg-[#F5F4F8] text-[#141418]">
        <AmbientBackground />
        <div className="relative z-10">
          <Onboarding
            onCompleteRedirect={() => navigate('/dashboard')}
            onBack={(hasProfile || initialTargetRole) ? () => navigate('/dashboard') : undefined}
          />
        </div>
      </div>
    );
  }

  if (pathname === '/ats') {
    return (
      <div className="relative min-h-screen bg-[#F5F4F8] text-[#141418]">
        <AmbientBackground />
        <div className="relative z-10">
          <PlaceBuddyDashboard onBack={() => navigate('/dashboard')} />
        </div>
      </div>
    );
  }

  if (pathname === '/quiz' || pathname === '/mcq') {
    return (
      <div className="relative min-h-screen bg-[#F5F4F8] text-[#141418]">
        <AmbientBackground />
        <div className="relative z-10">
          <Quiz
            key="mcq"
            moduleType="technical"
            onBackToDashboard={() => navigate('/dashboard')}
          />
        </div>
      </div>
    );
  }

  if (pathname === '/aptitude') {
    return (
      <div className="relative min-h-screen bg-[#F5F4F8] text-[#141418]">
        <AmbientBackground />
        <div className="relative z-10">
          <Quiz
            key="aptitude"
            moduleType="aptitude"
            onBackToDashboard={() => navigate('/dashboard')}
          />
        </div>
      </div>
    );
  }

  if (pathname === '/interview') {
    return (
      <VideoInterview
        targetRole={initialTargetRole || 'Software Engineer'}
        resumeSkills={resumeSkills}
        userId={userId || 'default_user'}
        onBack={() => navigate('/dashboard')}
      />
    );
  }

  return (
    <div className="relative min-h-screen bg-[#F5F4F8] text-[#141418]">
      <AmbientBackground />
      <div className="relative z-10">
        <Dashboard
          onViewChange={handleViewChange}
          onEditProfile={() => navigate('/onboarding')}
          onSignOut={handleSignOut}
        />
      </div>
    </div>
  );
}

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
