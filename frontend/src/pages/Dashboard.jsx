import React, { useEffect, useRef, useState } from 'react';
import {
  Activity, BrainCircuit, ChevronRight, Rocket, Target, Zap,
  BarChart2, Shield, Clock, TrendingUp, Star, Terminal, Cpu,
  Code2, RotateCcw, BookOpen, Brain, Calculator, Lightbulb,
  MessageSquare, Loader2, AlertCircle, Video, CheckCircle2,
  Sparkles
} from 'lucide-react';
import { useQuiz } from '../context/QuizContext';
import { useApp } from '../context/AppContext';
import { useAssessment } from '../context/AssessmentContext';

// ── Mini stat chip ────────────────────────────────────────────────────────────
function StatChip({ icon: Icon, label, value, colorClass = "text-charcoal" }) {
  return (
    <div className="flex items-center gap-2.5 bg-[#FAF8FD] border border-[#242424]/8 rounded-xl px-3.5 py-2.5 transition-all">
      <div className="w-7 h-7 rounded-lg bg-white border border-[#242424]/8 flex items-center justify-center shrink-0 shadow-soft-sm">
        <Icon className={`w-3.5 h-3.5 ${colorClass}`} />
      </div>
      <div className="min-w-0">
        <p className="text-[10px] font-bold text-charcoal-muted uppercase tracking-wider leading-none mb-0.5">{label}</p>
        <p className="text-xs font-extrabold text-charcoal leading-tight truncate">{value}</p>
      </div>
    </div>
  );
}

// ── Feature pill ──────────────────────────────────────────────────────────────
function FeaturePill({ label }) {
  return (
    <span className="text-[11px] font-semibold text-charcoal-muted bg-[#FAF8FD] border border-[#242424]/8 rounded-lg px-2.5 py-1 transition-colors group-hover:text-charcoal group-hover:border-[#242424]/15">
      {label}
    </span>
  );
}

// ── Streaming loading overlay shown on module cards while the stream resolves ──
function LoadingOverlay({ moduleLabel, accentBg = "bg-[#242424]/5" }) {
  return (
    <div className="absolute inset-0 rounded-3xl flex flex-col items-center justify-center gap-3 z-20 bg-white/92 backdrop-blur-md">
      <Loader2 className="w-8 h-8 animate-spin text-charcoal" />
      <p className="text-sm font-bold text-charcoal">Resolving {moduleLabel}…</p>
      <p className="text-xs text-charcoal-muted font-mono">Streaming questions from assessment engine</p>
    </div>
  );
}

// ── Error banner ──────────────────────────────────────────────────────────────
function StreamErrorBanner({ message, onDismiss }) {
  return (
    <div className="relative z-10 max-w-6xl mx-auto w-full px-6 mb-4">
      <div className="flex items-start gap-3 bg-[#FDE4D3] border border-[#F9CCA9] rounded-2xl px-4 py-3 shadow-soft-sm">
        <AlertCircle className="w-4 h-4 text-peach-dark mt-0.5 shrink-0" />
        <div className="flex-1 min-w-0">
          <p className="text-xs font-bold text-peach-dark">Assessment engine notice</p>
          <p className="text-xs text-charcoal font-mono mt-0.5 break-all">{message}</p>
        </div>
        <button
          onClick={onDismiss}
          className="text-peach-dark hover:text-charcoal text-xs font-bold transition-colors shrink-0 p-1"
        >
          ✕
        </button>
      </div>
    </div>
  );
}

// ─────────────────────────────────────────────────────────────────────────────
//  DASHBOARD
// ─────────────────────────────────────────────────────────────────────────────
export default function Dashboard({ onViewChange }) {
  const { q10Score } = useQuiz();
  const { initialTargetRole, resetOnboarding, resumeFile } = useApp();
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
  const [hoveredCard, setHoveredCard] = useState(null);
  const [prsValue, setPrsValue] = useState(0);
  const [launchingModule, setLaunchingModule] = useState(null); // 'technical' | 'aptitude' | null
  const [latestInterview, setLatestInterview] = useState(null);
  const canvasRef = useRef(null);

  // ── Fetch latest Module D interview score on mount / return ───────────────
  useEffect(() => {
    const controller = new AbortController();
    fetch('http://127.0.0.1:8080/api/interview/latest', { signal: controller.signal })
      .then(res => (res.ok ? res.json() : null))
      .then(data => {
        if (data && data.overall_score != null) {
          setLatestInterview(data);
        } else {
          setLatestInterview(null);
        }
      })
      .catch(() => {
        // Non-fatal if backend isn't reachable yet
      });
    return () => controller.abort();
  }, []);

  // ── Handler: Module D ──────────────────────────────────────────────────────
  const handleLaunchInterview = () => {
    if (isLoadingActive || launchingModule) return;
    onViewChange('interview');
  };

  // ── Entry animation ───────────────────────────────────────────────────────
  useEffect(() => {
    const t = setTimeout(() => setMounted(true), 40);
    return () => clearTimeout(t);
  }, []);

  // ── Animate PRS counter ───────────────────────────────────────────────────
  useEffect(() => {
    const target = Math.min(Math.round(q10Score), 100);
    if (target === 0) return;
    let current = 0;
    const step = Math.ceil(target / 40);
    const interval = setInterval(() => {
      current = Math.min(current + step, target);
      setPrsValue(current);
      if (current >= target) clearInterval(interval);
    }, 25);
    return () => clearInterval(interval);
  }, [q10Score]);

  // ── Subtle constellation canvas ───────────────────────────────────────────
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    canvas.width = canvas.offsetWidth;
    canvas.height = canvas.offsetHeight;
    const stars = Array.from({ length: 45 }, () => ({
      x: Math.random() * canvas.width,
      y: Math.random() * canvas.height,
      r: Math.random() * 1.5 + 0.5,
      a: Math.random(),
      speed: Math.random() * 0.002 + 0.001,
    }));
    let animId;
    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      stars.forEach(s => {
        s.a = Math.abs(Math.sin(Date.now() * s.speed));
        ctx.beginPath();
        ctx.arc(s.x, s.y, s.r, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(113, 81, 156, ${s.a * 0.35})`;
        ctx.fill();
      });
      animId = requestAnimationFrame(draw);
    };
    draw();
    return () => cancelAnimationFrame(animId);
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

  const prsLabel = prsValue >= 70 ? 'Placement Ready'
    : prsValue >= 40 ? 'Developing'
    : q10Score > 0 ? 'Needs Work' : 'Not Assessed';

  const prsBadgeClass = prsValue >= 70 ? 'bg-[#DEECEC] text-teal-deep border-[#C3DFDF]'
    : prsValue >= 40 ? 'bg-[#F8E9C8] text-cream-deep border-[#EED9AC]'
    : 'bg-[#FAF8FD] text-charcoal border-[#242424]/10';

  const isBusy = isLoadingActive && !!launchingModule;

  return (
    <div className="relative min-h-screen flex flex-col">
      {/* Subtle starfield */}
      <canvas ref={canvasRef} className="absolute inset-0 w-full h-full pointer-events-none z-0 opacity-40" />

      {/* ── TOP NAVIGATION ─────────────────────────────────────────────────── */}
      <nav className="relative z-20 flex items-center justify-between px-6 sm:px-10 py-5 bg-white/70 backdrop-blur-md border-b border-[#242424]/6">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-charcoal flex items-center justify-center shadow-soft-sm text-white font-black text-base">
            P
          </div>
          <div className="flex items-center gap-2">
            <span className="text-xl font-extrabold text-charcoal tracking-tight">
              PlaceBuddy
            </span>
            <span className="hidden sm:inline-block text-[10px] font-bold bg-[#E9E1F2] text-charcoal px-2.5 py-0.5 rounded-full border border-[#242424]/8 uppercase tracking-wider">
              Placement Suite
            </span>
          </div>
        </div>

        <div className="flex items-center gap-3 sm:gap-5 text-xs font-semibold text-charcoal-muted">
          {isPrefetchingSecondary && (
            <span className="hidden md:flex items-center gap-1.5 text-charcoal bg-[#F8E9C8] px-2.5 py-1 rounded-full border border-[#EED9AC] text-[11px]">
              <Loader2 className="w-3 h-3 animate-spin" />
              Prefetching questions…
            </span>
          )}

          <div className="flex items-center gap-1.5 bg-[#FAF8FD] border border-[#242424]/8 px-3 py-1.5 rounded-full">
            <span className="w-2 h-2 rounded-full bg-emerald-500 animate-pulse" />
            <span className="text-xs font-semibold text-charcoal">Systems Ready</span>
          </div>

          <button
            onClick={resetOnboarding}
            title="Change resume or target role"
            className="flex items-center gap-1.5 text-charcoal hover:text-black bg-white hover:bg-[#FAF8FD] border border-[#242424]/10 px-3 py-1.5 rounded-full transition-all shadow-soft-sm"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Re-onboard</span>
          </button>
        </div>
      </nav>

      {/* ── Stream error banner ───────────────────────────────────────────── */}
      {streamError && (
        <StreamErrorBanner
          message={streamError}
          onDismiss={() => {
            setLaunchingModule(null);
            resetAssessment();
          }}
        />
      )}

      {/* ── HERO SECTION ──────────────────────────────────────────────────── */}
      <div className={`relative z-10 text-center pt-10 sm:pt-14 pb-8 px-6 transition-all duration-700 ${mounted ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-4'}`}>
        <div className="inline-flex items-center gap-2 bg-[#F8E9C8] border border-[#EED9AC] rounded-full px-4 py-1.5 mb-5 text-xs font-bold text-charcoal shadow-soft-sm">
          <Sparkles className="w-3.5 h-3.5 text-cream-deep" />
          Placement Readiness Score Engine
        </div>

        <h1 className="text-4xl sm:text-5xl md:text-6xl font-black text-charcoal tracking-tight leading-[1.1] mb-3">
          Master Your{' '}
          <span className="inline-block relative">
            <span className="relative z-10 text-charcoal">Career Trajectory</span>
            <span className="absolute bottom-1.5 left-0 right-0 h-3 bg-[#DEECEC] -z-0 rounded-full opacity-80" />
          </span>
        </h1>

        <p className="text-charcoal-muted text-sm sm:text-base max-w-xl mx-auto leading-relaxed">
          Four precision instruments unified into your student placement score.
          <br className="hidden sm:inline" />
          <span className="text-charcoal-muted text-xs sm:text-sm">Forensic ATS Insights · Technical Diagnostic · Cognitive Index · Behavioral Video.</span>
        </p>

        {initialTargetRole && (
          <div className="inline-flex items-center gap-2 bg-white border border-[#242424]/10 rounded-full px-4 py-1.5 mt-5 text-xs font-bold text-charcoal shadow-soft-sm">
            <Target className="w-3.5 h-3.5 text-teal-deep" />
            <span>Targeting:</span>
            <span className="text-teal-deep underline underline-offset-2 decoration-[#DEECEC] decoration-2">{initialTargetRole}</span>
          </div>
        )}
      </div>

      {/* ── BENTO GRID SECTION ────────────────────────────────────────────── */}
      <div className={`relative z-10 flex-1 max-w-6xl mx-auto w-full px-6 pb-16 transition-all duration-700 delay-150 ${mounted ? 'opacity-100 translate-y-0' : 'opacity-0 translate-y-6'}`}>

        {/* ── 2×2 MODULE GRID ─────────────────────────────────────────── */}
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6 mb-8">

          {/* ── CARD A: Cognitive ATS Insights ────────────────────────────── */}
          <button
            id="module-ats-btn"
            onClick={() => onViewChange('ats')}
            onMouseEnter={() => setHoveredCard('ats')}
            onMouseLeave={() => setHoveredCard(null)}
            className="group relative p-8 rounded-3xl text-left bg-white border border-[#242424]/8 shadow-soft hover:shadow-soft-lg pb-card-hover focus:outline-none focus:ring-2 focus:ring-[#242424]/20 overflow-hidden"
          >
            {/* Top accent highlight bar */}
            <div className="absolute top-0 left-0 right-0 h-1.5 bg-[#E9E1F2] group-hover:bg-[#C7B5DE] transition-colors" />

            <div className="relative z-10">
              <div className="flex items-center justify-between mb-5">
                <div className="w-13 h-13 rounded-2xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center p-3 shadow-soft-sm group-hover:scale-105 transition-transform">
                  <Activity className="w-6 h-6 text-charcoal" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-bold text-charcoal bg-[#E9E1F2] px-3 py-1 rounded-full border border-[#242424]/8 uppercase tracking-wider">
                    Module A
                  </span>
                  <span className="text-[11px] font-bold text-charcoal-muted bg-[#FAF8FD] px-2.5 py-1 rounded-full border border-[#242424]/6">
                    ML-Engine
                  </span>
                </div>
              </div>

              <h2 className="text-2xl font-black text-charcoal mb-2 tracking-tight group-hover:text-black transition-colors">
                Cognitive ATS Insights
              </h2>
              <p className="text-charcoal-muted text-sm leading-relaxed mb-6">
                Upload your resume and JD. Our forensic ML engine cross-analyses skill matrices, semantic similarity, and keyword signal strength.
              </p>

              <div className="flex flex-wrap gap-2 mb-7">
                {['Semantic Analysis', 'Skill Matrix', 'PDF Report', 'Role Matching'].map(f => (
                  <FeaturePill key={f} label={f} />
                ))}
              </div>

              <div className="flex items-center justify-between pt-4 border-t border-[#242424]/6">
                <div className="flex items-center gap-2 text-charcoal font-bold text-sm group-hover:translate-x-0.5 transition-transform">
                  <span>Analyze Resume</span>
                  <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                </div>
                <div className="flex items-center gap-1.5 text-charcoal-muted text-xs font-medium">
                  <Shield className="w-3.5 h-3.5 text-sage-dark" />
                  <span>Local-only</span>
                </div>
              </div>
            </div>
          </button>

          {/* ── CARD B: Technical Diagnostic ──────────────────────────────── */}
          <button
            id="module-technical-btn"
            onClick={handleLaunchTechnical}
            onMouseEnter={() => setHoveredCard('mcq')}
            onMouseLeave={() => setHoveredCard(null)}
            disabled={isBusy}
            className="group relative p-8 rounded-3xl text-left bg-white border border-[#242424]/8 shadow-soft hover:shadow-soft-lg pb-card-hover focus:outline-none focus:ring-2 focus:ring-[#242424]/20 overflow-hidden disabled:cursor-not-allowed"
          >
            {/* Top accent highlight bar */}
            <div className="absolute top-0 left-0 right-0 h-1.5 bg-[#F8E9C8] group-hover:bg-[#F0D597] transition-colors" />

            {/* Loading overlay when resolving technical module */}
            {launchingModule === 'technical' && isLoadingActive && (
              <LoadingOverlay moduleLabel="Technical MCQ" />
            )}

            <div className="relative z-10">
              <div className="flex items-center justify-between mb-5">
                <div className="w-13 h-13 rounded-2xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center p-3 shadow-soft-sm group-hover:scale-105 transition-transform">
                  <BrainCircuit className="w-6 h-6 text-charcoal" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-bold text-charcoal bg-[#F8E9C8] px-3 py-1 rounded-full border border-[#EED9AC] uppercase tracking-wider">
                    Module B
                  </span>
                  <span className="text-[11px] font-bold text-charcoal-muted bg-[#FAF8FD] px-2.5 py-1 rounded-full border border-[#242424]/6">
                    Adaptive MCQ
                  </span>
                </div>
              </div>

              <h2 className="text-2xl font-black text-charcoal mb-2 tracking-tight group-hover:text-black transition-colors">
                Dynamic 10-MCQ Diagnostic
              </h2>
              <p className="text-charcoal-muted text-sm leading-relaxed mb-6">
                Curated 10-question technical diagnostic tailored to your resume skill profile. Timed, scored, and fed directly into your PRS profile.
              </p>

              <div className="flex flex-wrap gap-2 mb-7">
                {['10 Questions', 'DSA & Systems', 'Timed Sessions', 'PRS Tracked'].map(f => (
                  <FeaturePill key={f} label={f} />
                ))}
              </div>

              <div className="flex items-center justify-between pt-4 border-t border-[#242424]/6">
                <div className="flex items-center gap-2 text-charcoal font-bold text-sm group-hover:translate-x-0.5 transition-transform">
                  {launchingModule === 'technical' && isLoadingActive ? (
                    <span className="flex items-center gap-2 text-charcoal">
                      <Loader2 className="w-4 h-4 animate-spin" /> Resolving questions…
                    </span>
                  ) : (
                    <>
                      <span>Launch Technical Diagnostic</span>
                      <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                    </>
                  )}
                </div>
                <div className="flex items-center gap-1.5 text-charcoal-muted text-xs font-mono">
                  <Terminal className="w-3.5 h-3.5" />
                  <span>10 Items</span>
                </div>
              </div>
            </div>
          </button>

          {/* ── CARD C: Foundational Aptitude & Reasoning ─────────────────── */}
          <button
            id="module-aptitude-btn"
            onClick={handleLaunchAptitude}
            onMouseEnter={() => setHoveredCard('aptitude')}
            onMouseLeave={() => setHoveredCard(null)}
            disabled={isBusy}
            className="group relative p-8 rounded-3xl text-left bg-white border border-[#242424]/8 shadow-soft hover:shadow-soft-lg pb-card-hover focus:outline-none focus:ring-2 focus:ring-[#242424]/20 overflow-hidden disabled:cursor-not-allowed"
          >
            {/* Top accent highlight bar */}
            <div className="absolute top-0 left-0 right-0 h-1.5 bg-[#DEECEC] group-hover:bg-[#B0D3D3] transition-colors" />

            {/* Loading overlay when resolving aptitude module */}
            {launchingModule === 'aptitude' && isLoadingActive && (
              <LoadingOverlay moduleLabel="Aptitude Assessment" />
            )}

            <div className="relative z-10">
              <div className="flex items-center justify-between mb-5">
                <div className="w-13 h-13 rounded-2xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center p-3 shadow-soft-sm group-hover:scale-105 transition-transform">
                  <Brain className="w-6 h-6 text-charcoal" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-bold text-charcoal bg-[#DEECEC] px-3 py-1 rounded-full border border-[#C3DFDF] uppercase tracking-wider">
                    Module C
                  </span>
                  <span className="text-[11px] font-bold text-charcoal-muted bg-[#FAF8FD] px-2.5 py-1 rounded-full border border-[#242424]/6">
                    Cognitive Index
                  </span>
                </div>
              </div>

              <h2 className="text-2xl font-black text-charcoal mb-2 tracking-tight group-hover:text-black transition-colors">
                Foundational Aptitude & Reasoning
              </h2>
              <p className="text-charcoal-muted text-sm leading-relaxed mb-6">
                10 questions spanning quantitative aptitude, logical reasoning, and verbal comprehension. Benchmarks your baseline cognitive fitness.
              </p>

              <div className="flex flex-wrap gap-2 mb-7">
                {['10 Questions', 'Quantitative', 'Logical', 'Verbal', 'Cognitive Index'].map(f => (
                  <FeaturePill key={f} label={f} />
                ))}
              </div>

              <div className="flex items-center justify-between pt-4 border-t border-[#242424]/6">
                <div className="flex items-center gap-2 text-charcoal font-bold text-sm group-hover:translate-x-0.5 transition-transform">
                  {launchingModule === 'aptitude' && isLoadingActive ? (
                    <span className="flex items-center gap-2 text-charcoal">
                      <Loader2 className="w-4 h-4 animate-spin" /> Resolving questions…
                    </span>
                  ) : (
                    <>
                      <span>Launch Aptitude Assessment</span>
                      <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                    </>
                  )}
                </div>
                <div className="flex items-center gap-1.5 text-charcoal-muted text-xs font-mono">
                  <Calculator className="w-3.5 h-3.5" />
                  <span>3 Domains</span>
                </div>
              </div>
            </div>
          </button>

          {/* ── CARD D: Video Mock Interview ───────────────────────────────── */}
          <button
            id="module-interview-btn"
            onClick={handleLaunchInterview}
            onMouseEnter={() => setHoveredCard('interview')}
            onMouseLeave={() => setHoveredCard(null)}
            disabled={isBusy}
            className="group relative p-8 rounded-3xl text-left bg-white border border-[#242424]/8 shadow-soft hover:shadow-soft-lg pb-card-hover focus:outline-none focus:ring-2 focus:ring-[#242424]/20 overflow-hidden disabled:cursor-not-allowed"
          >
            {/* Top accent highlight bar */}
            <div className="absolute top-0 left-0 right-0 h-1.5 bg-[#FDE4D3] group-hover:bg-[#F9CCA9] transition-colors" />

            <div className="relative z-10">
              <div className="flex items-center justify-between mb-5">
                <div className="w-13 h-13 rounded-2xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center p-3 shadow-soft-sm group-hover:scale-105 transition-transform">
                  <Video className="w-6 h-6 text-charcoal" />
                </div>
                <div className="flex items-center gap-2">
                  <span className="text-[11px] font-bold text-charcoal bg-[#FDE4D3] px-3 py-1 rounded-full border border-[#F9CCA9] uppercase tracking-wider">
                    Module D
                  </span>
                  <span className="text-[11px] font-bold text-emerald-700 bg-[#EAF4EE] px-2.5 py-1 rounded-full border border-[#B2D8C0]">
                    {latestInterview?.overall_score != null
                      ? `Last: ${Number(latestInterview.overall_score).toFixed(1)}/100`
                      : '● Ready'}
                  </span>
                </div>
              </div>

              <h2 className="text-2xl font-black text-charcoal mb-2 tracking-tight group-hover:text-black transition-colors">
                Video Mock Interview
              </h2>
              <p className="text-charcoal-muted text-sm leading-relaxed mb-6">
                Simulated behavioral and technical interview with WebRTC video recording, speech transcription, and STAR-framework response analysis.
              </p>

              <div className="flex flex-wrap gap-2 mb-7">
                {['5 Questions', 'WebRTC Capture', 'Whisper ASR', 'STAR Framework', 'PRS Tracked'].map(f => (
                  <FeaturePill key={f} label={f} />
                ))}
              </div>

              <div className="flex items-center justify-between pt-4 border-t border-[#242424]/6">
                <div className="flex items-center gap-2 text-charcoal font-bold text-sm group-hover:translate-x-0.5 transition-transform">
                  <span>Start Mock Interview</span>
                  <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
                </div>
                <div className="flex items-center gap-1.5 text-charcoal-muted text-xs font-mono">
                  <Video className="w-3.5 h-3.5" />
                  <span>Camera & Mic</span>
                </div>
              </div>
            </div>
          </button>

        </div>{/* end 2×2 module grid */}

        {/* ── BOTTOM ROW: PRS SCORE CARD + SYSTEM STATUS CARD ─────────────── */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">

          {/* PRS Score Card */}
          <div className="relative p-8 rounded-3xl bg-white border border-[#242424]/8 shadow-soft">
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center">
                  <Target className="w-4 h-4 text-charcoal" />
                </div>
                <div>
                  <span className="text-xs font-bold text-charcoal uppercase tracking-widest block">PRS Score Profile</span>
                  <span className="text-[11px] text-charcoal-muted font-medium">Placement Readiness Score</span>
                </div>
              </div>
              <span className={`text-[11px] font-bold px-3 py-1 rounded-full border ${prsBadgeClass}`}>
                {q10Score > 0 ? prsLabel : 'Awaiting Diagnostic'}
              </span>
            </div>

            <div className="flex items-baseline gap-4 mb-5">
              <div className="text-6xl sm:text-7xl font-black text-charcoal tabular-nums tracking-tighter leading-none">
                {q10Score > 0 ? prsValue : '--'}
              </div>
              {q10Score > 0 && (
                <div>
                  <p className="text-base font-extrabold text-charcoal">{prsLabel}</p>
                  <p className="text-xs text-charcoal-muted font-mono">Calibrated across diagnostic modules</p>
                </div>
              )}
            </div>

            {/* Progress Track */}
            <div className="h-2.5 bg-[#FAF8FD] border border-[#242424]/6 rounded-full overflow-hidden mb-5">
              <div
                className="h-full rounded-full bg-charcoal transition-all duration-1000 ease-out"
                style={{ width: q10Score > 0 ? `${Math.min(prsValue, 100)}%` : '0%' }}
              />
            </div>

            {q10Score === 0 ? (
              <p className="text-xs text-charcoal-muted leading-relaxed">
                Take Module B (Technical Diagnostic) or Module C (Aptitude) to calculate your live placement score.
              </p>
            ) : (
              <div className="grid grid-cols-3 gap-2.5 pt-2">
                <StatChip icon={BarChart2} label="Q10 Raw" value={`${Math.round(q10Score)}%`} />
                <StatChip icon={TrendingUp} label="Status" value={prsLabel} />
                <StatChip icon={Star} label="Rank" value={q10Score >= 80 ? 'Elite' : q10Score >= 60 ? 'Strong' : 'Developing'} />
              </div>
            )}
          </div>

          {/* System Status Card */}
          <div className="relative p-8 rounded-3xl bg-white border border-[#242424]/8 shadow-soft">
            <div className="flex items-center justify-between mb-6">
              <div className="flex items-center gap-2.5">
                <div className="w-8 h-8 rounded-xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center">
                  <Cpu className="w-4 h-4 text-charcoal" />
                </div>
                <div>
                  <span className="text-xs font-bold text-charcoal uppercase tracking-widest block">System Diagnostics</span>
                  <span className="text-[11px] text-charcoal-muted font-medium">Core service operational health</span>
                </div>
              </div>
              <span className="text-[11px] font-mono font-semibold text-charcoal-muted bg-[#FAF8FD] px-2.5 py-1 rounded-full border border-[#242424]/6">
                FYP v2.0
              </span>
            </div>

            <div className="space-y-2.5">
              {[
                { label: 'ATS Core Forensic Engine', status: 'online',  icon: Activity },
                { label: 'MCQ Diagnostic Service',   status: 'online',  icon: BrainCircuit },
                { label: 'Aptitude Assessment',      status: 'online',  icon: Brain },
                { label: 'Video Interview Engine',   status: 'online',  icon: Video },
                { label: 'PDF Report Generator',     status: 'online',  icon: Code2 },
                { label: 'FastAPI Backend Core',     status: 'ready',   icon: Rocket },
              ].map(({ label, status, icon: Icon }) => (
                <div key={label} className="flex items-center justify-between py-2 border-b border-[#242424]/4 last:border-0">
                  <div className="flex items-center gap-2.5 min-w-0">
                    <Icon className="w-3.5 h-3.5 text-charcoal-muted shrink-0" />
                    <span className="text-xs font-semibold text-charcoal truncate">{label}</span>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <span className={`w-1.5 h-1.5 rounded-full ${status === 'online' ? 'bg-emerald-500 animate-pulse' : 'bg-[#A36F16]'}`} />
                    <span className={`text-[11px] font-mono font-bold capitalize ${status === 'online' ? 'text-emerald-700' : 'text-cream-deep'}`}>
                      {status}
                    </span>
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-4 pt-3 border-t border-[#242424]/6 flex items-center justify-between text-[11px] font-mono text-charcoal-muted">
              <span className="flex items-center gap-1.5">
                <Clock className="w-3 h-3" />
                Local Session
              </span>
              <span>22CSP69 Placement Suite</span>
            </div>
          </div>
        </div>

        {/* Footer tagline */}
        <p className="text-center text-xs text-charcoal-muted font-medium mt-12 tracking-wide">
          PLACEBUDDY · COGNITIVE PLACEMENT READINESS COMPANION · FINAL YEAR PROJECT
        </p>
      </div>
    </div>
  );
}
