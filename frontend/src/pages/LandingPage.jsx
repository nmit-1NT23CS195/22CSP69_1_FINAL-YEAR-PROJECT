import React from 'react';
import {
  Activity,
  ArrowRight,
  Brain,
  BrainCircuit,
  CheckCircle2,
  Chrome,
  ShieldCheck,
  Sparkles,
  Target,
  Video,
} from 'lucide-react';
import { useApp } from '../context/AppContext';

const PIPELINE_MODULES = [
  {
    code: 'Module A',
    title: 'Cognitive ATS Insights',
    desc: 'PyMuPDF & OCR ingestion, linear FlashText skill extraction, 7-signal deterministic scoring, and forensic LLM audit.',
    icon: Activity,
    tint: 'bg-[#E9E1F2] text-[#141418] border-[#D6C7EA]',
  },
  {
    code: 'Module B',
    title: 'Technical Diagnostic',
    desc: 'Sub-30ms database-streamed 10-MCQ evaluation personalized to your verified and missing role skills.',
    icon: BrainCircuit,
    tint: 'bg-[#F8E9C8] text-[#A36F16] border-[#EED9AC]',
  },
  {
    code: 'Module C',
    title: 'Aptitude & Reasoning',
    desc: 'Quantitative, logical reasoning, and verbal comprehension benchmark independent of your resume.',
    icon: Brain,
    tint: 'bg-[#DEECEC] text-[#236767] border-[#C3DFDF]',
  },
  {
    code: 'Module D',
    title: 'Video Mock Interview',
    desc: 'WebRTC video recording with FFmpeg, OpenCV, singleton Whisper ASR, and STAR-rubric LLM evaluation.',
    icon: Video,
    tint: 'bg-[#FDE4D3] text-[#A65328] border-[#F9CCA9]',
  },
];

export default function LandingPage({ onNavigate }) {
  const { isAuthenticated, hasProfile, user } = useApp();

  const handleCheckPrs = () => {
    if (isAuthenticated) {
      onNavigate(hasProfile ? '/dashboard' : '/onboarding');
    } else {
      onNavigate('/login?next=/onboarding');
    }
  };

  const handleCheckAts = () => {
    if (isAuthenticated) {
      onNavigate('/ats');
    } else {
      onNavigate('/login?next=/ats');
    }
  };

  return (
    <div className="min-h-screen bg-[#F5F4F8] text-[#141418] flex flex-col">
      {/* Top Navbar */}
      <nav className="sticky top-0 z-30 bg-white/85 backdrop-blur-md border-b border-slate-200/80 px-6 sm:px-10 py-4">
        <div className="max-w-6xl mx-auto flex items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="w-9 h-9 rounded-xl bg-zinc-900 flex items-center justify-center text-white font-black text-base shadow-sm">
              P
            </div>
            <div className="flex items-center gap-2">
              <span className="text-lg font-extrabold tracking-tight text-[#141418]">PlaceBuddy</span>
              <span className="hidden sm:inline-flex text-[10px] font-bold px-2.5 py-0.5 rounded-full bg-slate-100 border border-slate-200 text-slate-600 uppercase tracking-wider">
                Placement Readiness
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3">
            {isAuthenticated ? (
              <button
                type="button"
                onClick={handleCheckPrs}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white text-xs font-bold transition-colors shadow-sm"
              >
                <span>Open Dashboard ({user?.full_name?.split(' ')[0] || 'Student'})</span>
                <ArrowRight className="w-3.5 h-3.5" />
              </button>
            ) : (
              <button
                type="button"
                onClick={() => onNavigate('/login?next=/onboarding')}
                className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-white hover:bg-slate-50 border border-slate-200/80 text-[#141418] text-xs font-bold transition-colors shadow-sm"
              >
                Sign In
              </button>
            )}
          </div>
        </div>
      </nav>

      {/* Hero Section */}
      <main className="flex-1 max-w-6xl mx-auto w-full px-6 sm:px-10 pt-14 pb-20">
        <div className="text-center max-w-3xl mx-auto mb-16 animate-fade-up">
          <div className="inline-flex items-center gap-2 px-3.5 py-1.5 rounded-full bg-white border border-slate-200/80 shadow-sm text-xs font-bold text-slate-700 mb-6">
            <Sparkles className="w-3.5 h-3.5 text-[#A36F16]" />
            <span>AI-Driven Multimodal Placement Readiness Platform</span>
          </div>

          <h1 className="text-4xl sm:text-6xl font-black text-[#141418] tracking-tight leading-[1.08] mb-5">
            Quantify Your Placement Readiness Before Day Zero.
          </h1>

          <p className="text-slate-600 text-base sm:text-lg leading-relaxed max-w-2xl mx-auto mb-9">
            PlaceBuddy unifies resume forensics, adaptive technical and cognitive testing, and AI-evaluated video mock interviews into a single calibrated Placement Readiness Score (PRS).
          </p>

          {/* Dual Entry CTAs */}
          <div className="flex flex-col sm:flex-row items-center justify-center gap-4">
            <button
              type="button"
              onClick={handleCheckPrs}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2.5 px-7 py-4 rounded-2xl bg-zinc-900 hover:bg-zinc-800 text-white text-sm font-bold shadow-sm transition-all hover:-translate-y-0.5"
            >
              <Target className="w-4 h-4" />
              <span>Check Your PRS</span>
              <ArrowRight className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={handleCheckAts}
              className="w-full sm:w-auto inline-flex items-center justify-center gap-2.5 px-7 py-4 rounded-2xl bg-white hover:bg-slate-50 border border-slate-200/80 text-[#141418] text-sm font-bold shadow-sm transition-all hover:-translate-y-0.5"
            >
              <Activity className="w-4 h-4 text-slate-700" />
              <span>Cognitive ATS Insights</span>
            </button>
          </div>

          <div className="mt-6 flex flex-wrap items-center justify-center gap-5 text-xs text-slate-500 font-medium">
            <span className="inline-flex items-center gap-1.5">
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
              XGBoost + Temporal LSTM Hybrid Engine
            </span>
            <span className="inline-flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 text-emerald-600" />
              Per-Student Isolated Profiles
            </span>
          </div>
        </div>

        {/* 4-Module Pipeline Overview */}
        <section className="mb-12">
          <div className="flex items-center justify-between mb-5">
            <h2 className="text-xs font-extrabold text-slate-500 uppercase tracking-widest">
              4-Module Multimodal Pipeline → Hybrid PRS
            </h2>
            <span className="text-xs font-mono text-slate-500">NMIT CSE · 22CSP69</span>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-4">
            {PIPELINE_MODULES.map((mod) => {
              const Icon = mod.icon;
              return (
                <div
                  key={mod.code}
                  className="bg-white rounded-2xl border border-slate-200/80 p-5 shadow-sm flex flex-col gap-3"
                >
                  <div className="flex items-center justify-between">
                    <div className="w-10 h-10 rounded-xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center">
                      <Icon className="w-5 h-5 text-[#141418]" />
                    </div>
                    <span className={`text-[10px] font-bold px-2.5 py-0.5 rounded-full border uppercase tracking-wider ${mod.tint}`}>
                      {mod.code}
                    </span>
                  </div>
                  <h3 className="text-base font-extrabold text-[#141418] tracking-tight">{mod.title}</h3>
                  <p className="text-xs text-slate-500 leading-relaxed">{mod.desc}</p>
                </div>
              );
            })}
          </div>
        </section>

        {/* Chrome Extension Companion Highlight */}
        <section className="bg-white rounded-3xl border border-slate-200/80 shadow-sm p-6 sm:p-8 flex flex-col md:flex-row md:items-center justify-between gap-6">
          <div className="flex items-start gap-4">
            <div className="w-12 h-12 rounded-2xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center shrink-0">
              <Chrome className="w-6 h-6 text-[#141418]" />
            </div>
            <div>
              <span className="text-[10px] font-bold uppercase tracking-widest text-slate-500 block mb-1">
                Companion Subsystem
              </span>
              <h3 className="text-lg font-black text-[#141418] mb-1">
                PlaceBuddy Autonomous Chrome Extension (Manifest V3)
              </h3>
              <p className="text-xs text-slate-500 leading-relaxed max-w-2xl">
                Once your readiness profile is calibrated, pair it with the PlaceBuddy Autofill extension for instant ATS form mapping, Shadow DOM piercing, base64 PDF injection, and STAR-formatted Ghostwriter essay drafts.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={handleCheckPrs}
            className="shrink-0 inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white text-xs font-bold transition-colors"
          >
            <span>Get Started</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </section>
      </main>
    </div>
  );
}
