import React, { useEffect, useState } from 'react';
import {
  Activity, AlertCircle, Brain, BrainCircuit, Calculator,
  CheckCircle2, ChevronRight, Loader2, LogOut, Shield,
  Target, Terminal, Video,
} from 'lucide-react';
import { API_BASE_URL } from '../config/api';
import { useApp } from '../context/AppContext';
import { useAssessment } from '../context/AssessmentContext';
import PRSPanel from '../components/prs/PRSPanel';

// ── Feature pill ──────────────────────────────────────────────────────────────
function FeaturePill({ label }) {
  return (
    <span className="text-[11px] font-semibold text-slate-600 bg-[#FAF9FC] border border-slate-200/80 rounded-lg px-2.5 py-1 transition-colors group-hover:text-[#141418]">
      {label}
    </span>
  );
}

// ── Streaming loading overlay shown on module cards while the stream resolves ──
function LoadingOverlay({ moduleLabel }) {
  return (
    <div className="absolute inset-0 rounded-2xl flex flex-col items-center justify-center gap-3 z-20 bg-white/92 backdrop-blur-md">
      <Loader2 className="w-8 h-8 animate-spin text-zinc-900" />
      <p className="text-sm font-bold text-[#141418]">Resolving {moduleLabel}…</p>
      <p className="text-xs text-slate-500 font-mono">Streaming questions from assessment engine</p>
    </div>
  );
}

// ── Error banner ──────────────────────────────────────────────────────────────
function StreamErrorBanner({ message, onDismiss }) {
  return (
    <div className="relative z-10 max-w-6xl mx-auto w-full px-6 mb-4">
      <div className="flex items-start gap-3 bg-[#FFF2EB] border border-[#F9CCA9] rounded-2xl px-4 py-3 shadow-sm">
        <AlertCircle className="w-4 h-4 text-rose-600 mt-0.5 shrink-0" />
        <div className="flex-1 min-w-0">
          <p className="text-xs font-bold text-rose-700">Assessment engine notice</p>
          <p className="text-xs text-[#141418] font-mono mt-0.5 break-all">{message}</p>
        </div>
        <button
          type="button"
          onClick={onDismiss}
          className="text-rose-700 hover:text-[#141418] text-xs font-bold transition-colors shrink-0 p-1"
        >
          ✕
        </button>
      </div>
    </div>
  );
}

const STEP_LABELS = [
  { key: 'ats',       num: 1, title: 'Cognitive ATS' },
  { key: 'technical', num: 2, title: 'Technical Quiz' },
  { key: 'aptitude',  num: 3, title: 'Aptitude Test' },
  { key: 'interview', num: 4, title: 'Video Interview' },
];

// ─────────────────────────────────────────────────────────────────────────────
//  DASHBOARD — Top Hero PRS + Guided 4-Module Assessment Suite
// ─────────────────────────────────────────────────────────────────────────────
export default function Dashboard({ onViewChange, onEditProfile, onSignOut }) {
  const { user, userId, initialTargetRole, resetOnboarding, authWarning } = useApp();
  const effectiveUser = userId || 'default_user';

  const {
    startAssessment,
    resetAssessment,
    isLoadingActive,
    isPrefetchingSecondary,
    activeModule,
    streamError,
    technicalQuestions,
    aptitudeQuestions,
  } = useAssessment();

  const [mounted, setMounted] = useState(false);
  const [launchingModule, setLaunchingModule] = useState(null); // 'technical' | 'aptitude' | null
  const [latestInterview, setLatestInterview] = useState(null);
  const [prsSummary, setPrsSummary] = useState(null);

  // ── Fetch latest Module D interview score scoped by authenticated userId ──
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${API_BASE_URL}/api/interview/latest?user_id=${encodeURIComponent(effectiveUser)}`, {
      signal: controller.signal,
    })
      .then(res => (res.ok ? res.json() : null))
      .then(data => {
        if (data && data.overall_score != null) {
          setLatestInterview(data);
        } else {
          setLatestInterview(null);
        }
      })
      .catch(() => {});
    return () => controller.abort();
  }, [effectiveUser]);

  // ── Entry animation ───────────────────────────────────────────────────────
  useEffect(() => {
    const t = setTimeout(() => setMounted(true), 40);
    return () => clearTimeout(t);
  }, []);

  // ── Transition to quiz when active module questions arrive ────────────────
  useEffect(() => {
    if (!launchingModule) return;
    if (streamError) {
      setLaunchingModule(null);
      return;
    }
    if (!isLoadingActive && activeModule === launchingModule) {
      const hasQs =
        launchingModule === 'technical'
          ? technicalQuestions.length > 0
          : aptitudeQuestions.length > 0;
      setLaunchingModule(null);
      if (hasQs) {
        onViewChange(launchingModule === 'technical' ? 'mcq' : 'aptitude');
      }
    }
  }, [
    isLoadingActive, activeModule, launchingModule, streamError,
    technicalQuestions, aptitudeQuestions, onViewChange,
  ]);

  // ── Launch handlers ───────────────────────────────────────────────────────
  const handleLaunchTechnical = () => {
    if (isLoadingActive || launchingModule) return;
    resetAssessment();
    setLaunchingModule('technical');
    startAssessment('technical', initialTargetRole, {
      green:  [],
      yellow: [],
      red:    [],
    });
  };

  const handleLaunchAptitude = () => {
    if (isLoadingActive || launchingModule) return;
    resetAssessment();
    setLaunchingModule('aptitude');
    startAssessment('aptitude', initialTargetRole, {
      green:  [],
      yellow: [],
      red:    [],
    });
  };

  const handleLaunchInterview = () => {
    if (isLoadingActive || launchingModule) return;
    onViewChange('interview');
  };

  const isBusy = isLoadingActive && !!launchingModule;

  // Map module completion / scores from PRS breakdown
  const breakdownMap = {};
  (prsSummary?.module_breakdown || []).forEach((item) => {
    breakdownMap[item.key] = item;
  });

  const completedCount = prsSummary?.completed_count ?? 0;
  const firstPendingStep = STEP_LABELS.find((s) => !breakdownMap[s.key]?.available)?.key || null;

  const firstName = user?.full_name ? user.full_name.trim().split(/\s+/)[0] : 'Student';

  return (
    <div className="relative min-h-screen bg-[#F5F4F8] text-[#141418] flex flex-col">
      {/* ── TOP COMMAND HEADER ─────────────────────────────────────────────── */}
      <header className="sticky top-0 z-20 px-6 sm:px-10 py-4 bg-white/85 backdrop-blur-md border-b border-slate-200/80">
        <div className="max-w-6xl mx-auto flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-zinc-900 flex items-center justify-center text-white font-black text-base shadow-sm">
              P
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-lg font-extrabold text-[#141418] tracking-tight">PlaceBuddy</span>
                <span className="hidden sm:inline-flex text-[10px] font-bold bg-[#FAF9FC] text-slate-600 px-2.5 py-0.5 rounded-full border border-slate-200/80 uppercase tracking-wider">
                  Placement Suite
                </span>
              </div>
              <p className="text-xs text-slate-500">Welcome back, <strong className="text-[#141418]">{firstName}</strong></p>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 text-xs font-semibold">
            {isPrefetchingSecondary && (
              <span className="hidden md:flex items-center gap-1.5 text-[#A36F16] bg-[#F8E9C8] px-3 py-1.5 rounded-full border border-[#EED9AC] text-[11px]">
                <Loader2 className="w-3 h-3 animate-spin" />
                Prefetching questions…
              </span>
            )}

            <button
              type="button"
              onClick={() => (onEditProfile ? onEditProfile() : resetOnboarding())}
              title="Update target role or resume"
              className="inline-flex items-center gap-1.5 bg-white hover:bg-slate-50 border border-slate-200/80 rounded-full px-3.5 py-1.5 text-xs font-bold text-[#141418] shadow-xs transition-colors"
            >
              <Target className="w-3.5 h-3.5 text-[#236767]" />
              <span>Targeting: <strong className="text-[#236767]">{initialTargetRole || 'Select Role'}</strong></span>
            </button>

            {onSignOut && (
              <button
                type="button"
                onClick={onSignOut}
                className="inline-flex items-center gap-1.5 bg-white hover:bg-slate-50 border border-slate-200/80 px-3.5 py-1.5 rounded-full text-xs font-bold text-slate-600 hover:text-[#141418] shadow-xs transition-colors"
              >
                <LogOut className="w-3.5 h-3.5" />
                <span>Sign Out</span>
              </button>
            )}
          </div>
        </div>
      </header>

      {/* ── Auth warning banner ───────────────────────────────────────────── */}
      {authWarning && (
        <div className="relative z-10 max-w-6xl mx-auto w-full px-6 mt-4">
          <div className="flex items-center gap-2.5 rounded-2xl bg-[#F8E9C8]/80 border border-[#EED9AC] px-4 py-2.5 text-xs font-semibold text-[#7A510B]">
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{authWarning}</span>
          </div>
        </div>
      )}

      {/* ── Stream error banner ───────────────────────────────────────────── */}
      {streamError && (
        <div className="mt-4">
          <StreamErrorBanner
            message={streamError}
            onDismiss={() => {
              setLaunchingModule(null);
              resetAssessment();
            }}
          />
        </div>
      )}

      {/* ── MAIN EDITORIAL CONTENT ────────────────────────────────────────── */}
      <main className={`relative z-10 flex-1 max-w-6xl mx-auto w-full px-6 py-8 sm:py-10 transition-all duration-500 ${mounted ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-3'}`}>

        {/* ── HERO CENTERPIECE: PRS PANEL ─────────────────────────────────── */}
        <section className="mb-10">
          <PRSPanel
            onPrsLoaded={setPrsSummary}
            onNavigateModule={(mod) => {
              if (mod === 'ats') onViewChange('ats');
              else if (mod === 'technical') handleLaunchTechnical();
              else if (mod === 'aptitude') handleLaunchAptitude();
              else if (mod === 'interview') handleLaunchInterview();
              else onViewChange('ats');
            }}
          />
        </section>

        {/* ── ASSESSMENT SUITE SECTION ────────────────────────────────────── */}
        <section>
          <div className="flex flex-wrap items-center justify-between gap-2 mb-4">
            <div>
              <h2 className="text-xs font-extrabold text-slate-500 uppercase tracking-widest">
                Assessment Suite
              </h2>
              <p className="text-sm font-bold text-[#141418]">
                {completedCount < 4
                  ? 'Complete all four instruments to calibrate your Hybrid Placement Readiness Score.'
                  : 'All 4 diagnostic modules completed — retake any module to sharpen your trajectory.'}
              </p>
            </div>
            <span className="text-xs font-mono font-bold px-3 py-1 rounded-full bg-white border border-slate-200/80 text-slate-700 shadow-xs">
              {completedCount} / 4 Completed
            </span>
          </div>

          {/* First-Time Guided Progression Stepper (hidden once all 4 are complete) */}
          {completedCount < 4 && (
            <div className="mb-6 bg-white rounded-2xl border border-slate-200/80 shadow-sm p-4">
              <div className="flex flex-wrap items-center justify-between gap-2 mb-3">
                <span className="text-[11px] font-bold uppercase tracking-wider text-slate-500">
                  Guided First-Time Path · Step {Math.min(completedCount + 1, 4)} of 4
                </span>
                <span className="text-[11px] text-slate-500 font-medium">
                  All 4 modules are unlocked — jump anywhere or follow the recommended path
                </span>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                {STEP_LABELS.map((step) => {
                  const done = Boolean(breakdownMap[step.key]?.available);
                  const isCurrent = firstPendingStep === step.key;
                  return (
                    <div
                      key={step.key}
                      className={`flex items-center gap-2.5 px-3 py-2 rounded-xl border text-xs font-bold transition-colors ${
                        done
                          ? 'bg-emerald-50/70 border-emerald-200 text-emerald-800'
                          : isCurrent
                            ? 'bg-zinc-900 border-zinc-900 text-white'
                            : 'bg-[#FAF9FC] border-slate-200/80 text-slate-600'
                      }`}
                    >
                      {done ? (
                        <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                      ) : (
                        <span className={`w-5 h-5 rounded-full text-[10px] font-black flex items-center justify-center shrink-0 ${
                          isCurrent ? 'bg-white text-zinc-900' : 'bg-white border border-slate-200 text-slate-500'
                        }`}>
                          {step.num}
                        </span>
                      )}
                      <span className="truncate">{step.title}</span>
                    </div>
                  );
                })}
              </div>
            </div>
          )}

          {/* ── 2×2 MODULE GRID ───────────────────────────────────────────── */}
          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">

            {/* ── CARD A: Cognitive ATS Insights ──────────────────────────── */}
            <button
              id="module-ats-btn"
              onClick={() => onViewChange('ats')}
              className="group relative p-7 rounded-2xl text-left bg-white border border-slate-200/80 shadow-sm hover:shadow-md hover:-translate-y-0.5 transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-zinc-900/15 overflow-hidden"
            >
              <div className="absolute top-0 left-0 right-0 h-1.5 bg-[#E9E1F2] group-hover:bg-[#C7B5DE] transition-colors" />

              <div className="relative z-10">
                <div className="flex items-center justify-between gap-2 mb-4">
                  <div className="w-11 h-11 rounded-xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center group-hover:scale-105 transition-transform">
                    <Activity className="w-5 h-5 text-[#141418]" />
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 justify-end">
                    {firstPendingStep === 'ats' && completedCount < 4 && (
                      <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-zinc-900 text-white uppercase tracking-wider">
                        Recommended Next
                      </span>
                    )}
                    <span className="text-[10px] font-bold text-[#141418] bg-[#E9E1F2] px-2.5 py-0.5 rounded-full border border-[#D6C7EA] uppercase tracking-wider">
                      Module A
                    </span>
                    <span className={`text-[10px] font-bold px-2.5 py-0.5 rounded-full border ${
                      breakdownMap.ats?.available
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-[#FAF9FC] text-slate-500 border-slate-200'
                    }`}>
                      {breakdownMap.ats?.available ? `Score: ${breakdownMap.ats.score_pct?.toFixed(1)}%` : 'Ready'}
                    </span>
                  </div>
                </div>

                <h3 className="text-xl font-black text-[#141418] mb-1.5 tracking-tight">
                  Cognitive ATS Insights
                </h3>
                <p className="text-slate-500 text-sm leading-relaxed mb-5">
                  Upload your resume and JD. Our forensic ML engine cross-analyses skill matrices, semantic similarity, and keyword signal strength.
                </p>

                <div className="flex flex-wrap gap-2 mb-5">
                  {['Semantic Analysis', 'Skill Matrix', 'PDF Report', 'Role Matching'].map(f => (
                    <FeaturePill key={f} label={f} />
                  ))}
                </div>

                <div className="flex items-center justify-between pt-4 border-t border-slate-100">
                  <div className="flex items-center gap-2 text-[#141418] font-bold text-sm">
                    <span>{breakdownMap.ats?.available ? 'Re-analyze Resume' : 'Analyze Resume'}</span>
                    <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                  </div>
                  <div className="flex items-center gap-1.5 text-slate-500 text-xs font-medium">
                    <Shield className="w-3.5 h-3.5 text-emerald-600" />
                    <span>7-Signal Engine</span>
                  </div>
                </div>
              </div>
            </button>

            {/* ── CARD B: Technical Diagnostic ────────────────────────────── */}
            <button
              id="module-technical-btn"
              onClick={handleLaunchTechnical}
              disabled={isBusy}
              className="group relative p-7 rounded-2xl text-left bg-white border border-slate-200/80 shadow-sm hover:shadow-md hover:-translate-y-0.5 transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-zinc-900/15 overflow-hidden disabled:cursor-not-allowed"
            >
              <div className="absolute top-0 left-0 right-0 h-1.5 bg-[#F8E9C8] group-hover:bg-[#F0D597] transition-colors" />

              {launchingModule === 'technical' && isLoadingActive && (
                <LoadingOverlay moduleLabel="Technical MCQ" />
              )}

              <div className="relative z-10">
                <div className="flex items-center justify-between gap-2 mb-4">
                  <div className="w-11 h-11 rounded-xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center group-hover:scale-105 transition-transform">
                    <BrainCircuit className="w-5 h-5 text-[#141418]" />
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 justify-end">
                    {firstPendingStep === 'technical' && completedCount < 4 && (
                      <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-zinc-900 text-white uppercase tracking-wider">
                        Recommended Next
                      </span>
                    )}
                    <span className="text-[10px] font-bold text-[#141418] bg-[#F8E9C8] px-2.5 py-0.5 rounded-full border border-[#EED9AC] uppercase tracking-wider">
                      Module B
                    </span>
                    <span className={`text-[10px] font-bold px-2.5 py-0.5 rounded-full border ${
                      breakdownMap.technical?.available
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-[#FAF9FC] text-slate-500 border-slate-200'
                    }`}>
                      {breakdownMap.technical?.available ? `Score: ${breakdownMap.technical.score_pct?.toFixed(1)}%` : 'Ready'}
                    </span>
                  </div>
                </div>

                <h3 className="text-xl font-black text-[#141418] mb-1.5 tracking-tight">
                  Dynamic 10-MCQ Diagnostic
                </h3>
                <p className="text-slate-500 text-sm leading-relaxed mb-5">
                  Curated 10-question technical diagnostic tailored to your resume skill profile. Timed, scored, and synced into your PRS profile.
                </p>

                <div className="flex flex-wrap gap-2 mb-5">
                  {['10 Questions', 'DSA & Systems', 'Timed Session', 'PRS Tracked'].map(f => (
                    <FeaturePill key={f} label={f} />
                  ))}
                </div>

                <div className="flex items-center justify-between pt-4 border-t border-slate-100">
                  <div className="flex items-center gap-2 text-[#141418] font-bold text-sm">
                    {launchingModule === 'technical' && isLoadingActive ? (
                      <span className="flex items-center gap-2 text-[#141418]">
                        <Loader2 className="w-4 h-4 animate-spin" /> Resolving questions…
                      </span>
                    ) : (
                      <>
                        <span>{breakdownMap.technical?.available ? 'Retake Technical Diagnostic' : 'Launch Technical Diagnostic'}</span>
                        <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                      </>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5 text-slate-500 text-xs font-mono">
                    <Terminal className="w-3.5 h-3.5" />
                    <span>10 Items</span>
                  </div>
                </div>
              </div>
            </button>

            {/* ── CARD C: Foundational Aptitude & Reasoning ───────────────── */}
            <button
              id="module-aptitude-btn"
              onClick={handleLaunchAptitude}
              disabled={isBusy}
              className="group relative p-7 rounded-2xl text-left bg-white border border-slate-200/80 shadow-sm hover:shadow-md hover:-translate-y-0.5 transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-zinc-900/15 overflow-hidden disabled:cursor-not-allowed"
            >
              <div className="absolute top-0 left-0 right-0 h-1.5 bg-[#DEECEC] group-hover:bg-[#B0D3D3] transition-colors" />

              {launchingModule === 'aptitude' && isLoadingActive && (
                <LoadingOverlay moduleLabel="Aptitude Assessment" />
              )}

              <div className="relative z-10">
                <div className="flex items-center justify-between gap-2 mb-4">
                  <div className="w-11 h-11 rounded-xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center group-hover:scale-105 transition-transform">
                    <Brain className="w-5 h-5 text-[#141418]" />
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 justify-end">
                    {firstPendingStep === 'aptitude' && completedCount < 4 && (
                      <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-zinc-900 text-white uppercase tracking-wider">
                        Recommended Next
                      </span>
                    )}
                    <span className="text-[10px] font-bold text-[#236767] bg-[#DEECEC] px-2.5 py-0.5 rounded-full border border-[#C3DFDF] uppercase tracking-wider">
                      Module C
                    </span>
                    <span className={`text-[10px] font-bold px-2.5 py-0.5 rounded-full border ${
                      breakdownMap.aptitude?.available
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-[#FAF9FC] text-slate-500 border-slate-200'
                    }`}>
                      {breakdownMap.aptitude?.available ? `Score: ${breakdownMap.aptitude.score_pct?.toFixed(1)}%` : 'Ready'}
                    </span>
                  </div>
                </div>

                <h3 className="text-xl font-black text-[#141418] mb-1.5 tracking-tight">
                  Foundational Aptitude & Reasoning
                </h3>
                <p className="text-slate-500 text-sm leading-relaxed mb-5">
                  10 questions spanning quantitative aptitude, logical reasoning, and verbal comprehension. Benchmarks your cognitive fitness.
                </p>

                <div className="flex flex-wrap gap-2 mb-5">
                  {['10 Questions', 'Quantitative', 'Logical', 'Verbal'].map(f => (
                    <FeaturePill key={f} label={f} />
                  ))}
                </div>

                <div className="flex items-center justify-between pt-4 border-t border-slate-100">
                  <div className="flex items-center gap-2 text-[#141418] font-bold text-sm">
                    {launchingModule === 'aptitude' && isLoadingActive ? (
                      <span className="flex items-center gap-2 text-[#141418]">
                        <Loader2 className="w-4 h-4 animate-spin" /> Resolving questions…
                      </span>
                    ) : (
                      <>
                        <span>{breakdownMap.aptitude?.available ? 'Retake Aptitude Assessment' : 'Launch Aptitude Assessment'}</span>
                        <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                      </>
                    )}
                  </div>
                  <div className="flex items-center gap-1.5 text-slate-500 text-xs font-mono">
                    <Calculator className="w-3.5 h-3.5" />
                    <span>3 Domains</span>
                  </div>
                </div>
              </div>
            </button>

            {/* ── CARD D: Video Mock Interview ────────────────────────────── */}
            <button
              id="module-interview-btn"
              onClick={handleLaunchInterview}
              disabled={isBusy}
              className="group relative p-7 rounded-2xl text-left bg-white border border-slate-200/80 shadow-sm hover:shadow-md hover:-translate-y-0.5 transition-all duration-200 focus:outline-none focus:ring-2 focus:ring-zinc-900/15 overflow-hidden disabled:cursor-not-allowed"
            >
              <div className="absolute top-0 left-0 right-0 h-1.5 bg-[#FDE4D3] group-hover:bg-[#F9CCA9] transition-colors" />

              <div className="relative z-10">
                <div className="flex items-center justify-between gap-2 mb-4">
                  <div className="w-11 h-11 rounded-xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center group-hover:scale-105 transition-transform">
                    <Video className="w-5 h-5 text-[#141418]" />
                  </div>
                  <div className="flex flex-wrap items-center gap-1.5 justify-end">
                    {firstPendingStep === 'interview' && completedCount < 4 && (
                      <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-zinc-900 text-white uppercase tracking-wider">
                        Recommended Next
                      </span>
                    )}
                    <span className="text-[10px] font-bold text-[#A65328] bg-[#FDE4D3] px-2.5 py-0.5 rounded-full border border-[#F9CCA9] uppercase tracking-wider">
                      Module D
                    </span>
                    <span className={`text-[10px] font-bold px-2.5 py-0.5 rounded-full border ${
                      (latestInterview?.overall_score != null || breakdownMap.interview?.available)
                        ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                        : 'bg-[#FAF9FC] text-slate-500 border-slate-200'
                    }`}>
                      {latestInterview?.overall_score != null
                        ? `Last: ${Number(latestInterview.overall_score).toFixed(1)}/100`
                        : breakdownMap.interview?.available
                          ? `Score: ${breakdownMap.interview.score_pct?.toFixed(1)}%`
                          : '● Ready'}
                    </span>
                  </div>
                </div>

                <h3 className="text-xl font-black text-[#141418] mb-1.5 tracking-tight">
                  Video Mock Interview
                </h3>
                <p className="text-slate-500 text-sm leading-relaxed mb-5">
                  Simulated behavioral and technical interview with WebRTC video recording, speech transcription, and STAR-framework rubric grading.
                </p>

                <div className="flex flex-wrap gap-2 mb-5">
                  {['5 Questions', 'WebRTC Capture', 'Whisper ASR', 'STAR Framework'].map(f => (
                    <FeaturePill key={f} label={f} />
                  ))}
                </div>

                <div className="flex items-center justify-between pt-4 border-t border-slate-100">
                  <div className="flex items-center gap-2 text-[#141418] font-bold text-sm">
                    <span>{(latestInterview?.overall_score != null || breakdownMap.interview?.available) ? 'Retake Mock Interview' : 'Start Mock Interview'}</span>
                    <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                  </div>
                  <div className="flex items-center gap-1.5 text-slate-500 text-xs font-mono">
                    <Video className="w-3.5 h-3.5" />
                    <span>Camera & Mic</span>
                  </div>
                </div>
              </div>
            </button>

          </div>
        </section>

        <p className="text-center text-xs text-slate-400 font-medium mt-12 tracking-wide">
          PLACEBUDDY · COGNITIVE PLACEMENT READINESS COMPANION · NMIT 22CSP69
        </p>
      </main>
    </div>
  );
}
