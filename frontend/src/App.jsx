import React, { useState } from 'react';
import PlaceBuddyDashboard from './PlaceBuddyDashboard';
import Dashboard from './pages/Dashboard';
import Onboarding from './pages/Onboarding';
import Quiz from './components/mcq/Quiz';
import VideoInterview from './components/interview/VideoInterview';
import AmbientBackground from './components/common/AmbientBackground';
import { QuizProvider } from './context/QuizContext';
import { AppProvider, useApp } from './context/AppContext';
import { AssessmentProvider } from './context/AssessmentContext';

// ── Inner app — only rendered once onboarding is complete ────────────────────
function AppInner() {
  const { isOnboarded, initialTargetRole } = useApp();
  const [view, setView] = useState('dashboard');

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
        return (
          <div className="relative min-h-screen bg-[#E9E1F2] text-[#242424]">
            {/* Floating back button — polished pill with subtle lift */}
            <button
              onClick={() => setView('dashboard')}
              className="fixed top-5 left-5 z-[9999] flex items-center gap-2 bg-white/95 backdrop-blur-md text-[#242424] hover:bg-[#242424] hover:text-white px-4 py-2.5 rounded-full border border-[#242424]/10 text-xs font-bold tracking-tight transition-all duration-200 shadow-soft hover:shadow-soft-lg group"
            >
              <span className="text-sm font-bold transition-transform duration-200 group-hover:-translate-x-1">←</span>
              <span>Back to Dashboard</span>
            </button>
            <PlaceBuddyDashboard />
          </div>
        );

      case 'mcq':
        // Technical diagnostic — Quiz manages its own layout
        return (
          <Quiz
            moduleType="technical"
            onBackToDashboard={() => setView('dashboard')}
          />
        );

      case 'aptitude':
        // Aptitude assessment — reuses Quiz component with aptitude moduleType
        return (
          <Quiz
            moduleType="aptitude"
            onBackToDashboard={() => setView('dashboard')}
          />
        );

      case 'interview':
        // Module D: Video Mock Interview
        return (
          <VideoInterview
            targetRole={initialTargetRole || 'Software Engineer'}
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
