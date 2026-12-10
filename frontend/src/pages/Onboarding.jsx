import React, { useState, useRef, useCallback } from 'react';
import { useApp } from '../context/AppContext';
import { UploadCloud, FileText, Target, Zap, Shield, Sparkles, X, ChevronRight, CheckCircle2, ArrowLeft } from 'lucide-react';
import { API_BASE_URL } from '../config/api';

export default function Onboarding({ onCompleteRedirect, onBack }) {
  const { completeOnboarding, userId, initialTargetRole, cgpa } = useApp();

  const [resumeFile, setResumeFile] = useState(null);
  const [targetRole, setTargetRole] = useState(() => initialTargetRole || '');
  const [cgpaInput, setCgpaInput] = useState(() => (cgpa != null ? String(cgpa) : ''));
  const [isDragging, setIsDragging] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [error, setError] = useState('');
  const [loadingStage, setLoadingStage] = useState('');
  const fileInputRef = useRef(null);

  const handleDragOver = useCallback((e) => {
    e.preventDefault();
    setIsDragging(true);
  }, []);

  const handleDragLeave = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
  }, []);

  const handleDrop = useCallback((e) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && file.type === 'application/pdf') {
      setResumeFile(file);
      setError('');
    } else {
      setError('Please drop a valid PDF file.');
    }
  }, []);

  const handleFileSelect = useCallback((e) => {
    const file = e.target.files?.[0];
    if (file) {
      setResumeFile(file);
      setError('');
    }
  }, []);

  const handleSubmit = async () => {
    if (!resumeFile) { setError('Please upload your resume PDF.'); return; }
    if (!targetRole.trim()) { setError('Please enter your target role.'); return; }

    let parsedCgpa = null;
    if (cgpaInput.trim() !== '') {
      parsedCgpa = parseFloat(cgpaInput);
      if (!Number.isFinite(parsedCgpa) || parsedCgpa < 0 || parsedCgpa > 10) {
        setError('CGPA must be a valid number between 0.00 and 10.00.');
        return;
      }
      parsedCgpa = Math.round(parsedCgpa * 100) / 100;
    }

    setIsLoading(true);
    setError('');
    setLoadingStage('Extracting resume text...');

    try {
      const formData = new FormData();
      formData.append('file', resumeFile);

      const res = await fetch(`${API_BASE_URL}/resume/upload`, {
        method: 'POST',
        body: formData,
      });

      if (!res.ok) {
        const errText = await res.text().catch(() => '');
        let detail = errText || res.statusText || 'Resume extraction failed.';
        try {
          const parsed = JSON.parse(errText);
          if (parsed?.detail) {
            detail = typeof parsed.detail === 'string' ? parsed.detail : JSON.stringify(parsed.detail);
          }
        } catch {}
        throw new Error(`Resume extraction failed (${res.status}): ${detail}`);
      }

      const data = await res.json();
      const text = data.resume_text || '';

      setLoadingStage('Securing to vault...');
      const profRes = await fetch(`${API_BASE_URL}/api/prs/profile`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          user_id: userId || 'default_user',
          cgpa: parsedCgpa,
          target_role: targetRole.trim(),
        }),
      });
      if (!profRes.ok) {
        const profText = await profRes.text().catch(() => '');
        let profDetail = profText || profRes.statusText || 'Failed to save student profile.';
        try {
          const parsedProf = JSON.parse(profText);
          if (parsedProf?.detail) {
            profDetail = typeof parsedProf.detail === 'string'
              ? parsedProf.detail
              : JSON.stringify(parsedProf.detail);
          }
        } catch {}
        throw new Error(`Could not save profile (${profRes.status}): ${profDetail}`);
      }

      await new Promise(r => setTimeout(r, 400)); // brief UX moment

      completeOnboarding(resumeFile, text, targetRole.trim(), parsedCgpa);
      onCompleteRedirect?.();
    } catch (err) {
      setError(err.message || 'Resume upload failed.');
      setIsLoading(false);
    }
  };

  const canSubmit = resumeFile && targetRole.trim() && !isLoading;

  return (
    <div className="min-h-screen flex items-center justify-center p-6 py-12">
      <div className="w-full max-w-xl animate-fade-up">
        {onBack && (
          <div className="mb-4">
            <button
              type="button"
              onClick={onBack}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-white border border-slate-200/80 text-slate-700 hover:bg-slate-50 hover:text-slate-900 text-sm font-medium shadow-xs transition"
            >
              <ArrowLeft className="w-4 h-4" />
              <span>Back to Dashboard</span>
            </button>
          </div>
        )}

        {/* ── Brand Header ────────────────────────────────────────── */}
        <div className="text-center mb-8">
          {/* Logo badge */}
          <div className="inline-flex items-center gap-2.5 px-4 py-1.5 rounded-full bg-white/80 border border-[#242424]/10 shadow-soft-sm mb-5 backdrop-blur-sm">
            <div className="w-6 h-6 rounded-lg bg-[#242424] flex items-center justify-center text-white font-bold text-xs">
              P
            </div>
            <span className="text-xs font-bold tracking-tight text-[#242424]">PlaceBuddy</span>
            <span className="w-1 h-1 rounded-full bg-[#242424]/30" />
            <span className="text-[11px] font-semibold text-charcoal-muted">Placement Readiness</span>
          </div>

          <h1 className="text-4xl sm:text-5xl font-extrabold text-[#242424] tracking-tight leading-[1.15] mb-3">
            Let's get you <br className="hidden sm:inline" />
            <span className="inline-block relative">
              <span className="relative z-10 text-[#242424]">placement-ready.</span>
              <span className="absolute bottom-1.5 left-0 right-0 h-3 bg-[#F8E9C8] -z-0 rounded-full opacity-80" />
            </span>
          </h1>

          <p className="text-charcoal-muted text-sm sm:text-base leading-relaxed max-w-md mx-auto">
            Upload your resume once to unlock cognitive ATS insights, adaptive technical diagnostics, and interview readiness.
          </p>
        </div>

        {/* ── Main Setup Card ─────────────────────────────────────── */}
        <div className="bg-white rounded-[2rem] p-8 sm:p-10 border border-[#242424]/8 shadow-soft-lg relative">

          {/* Step 1: Resume Upload */}
          <div className="mb-7">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2">
                <span className="w-6 h-6 rounded-full bg-[#E9E1F2] text-charcoal font-bold text-xs flex items-center justify-center">
                  1
                </span>
                <span className="text-xs font-bold uppercase tracking-wider text-charcoal">Resume PDF</span>
              </div>
              <span className="text-[11px] font-medium text-charcoal-muted">Local & private</span>
            </div>

            {resumeFile ? (
              <div className="flex items-center justify-between bg-[#DEECEC]/60 border border-[#C3DFDF] rounded-2xl p-4 transition-all duration-200">
                <div className="flex items-center gap-3.5 min-w-0">
                  <div className="w-11 h-11 rounded-xl bg-white flex items-center justify-center border border-[#C3DFDF] shadow-soft-sm shrink-0">
                    <FileText className="w-5 h-5 text-teal-deep" />
                  </div>
                  <div className="min-w-0">
                    <p className="text-sm font-bold text-charcoal truncate">{resumeFile.name}</p>
                    <p className="text-xs text-charcoal-muted font-mono mt-0.5">
                      {(resumeFile.size / 1024).toFixed(1)} KB · PDF Ready
                    </p>
                  </div>
                </div>
                <button
                  onClick={() => {
                    setResumeFile(null);
                    if (fileInputRef.current) fileInputRef.current.value = '';
                  }}
                  className="w-8 h-8 rounded-full bg-white/80 hover:bg-white text-charcoal-muted hover:text-charcoal flex items-center justify-center transition-all border border-[#242424]/10"
                  title="Remove file"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            ) : (
              <div
                onDragOver={handleDragOver}
                onDragLeave={handleDragLeave}
                onDrop={handleDrop}
                onClick={() => fileInputRef.current?.click()}
                className={`flex flex-col items-center justify-center gap-3 rounded-2xl border-2 border-dashed p-8 cursor-pointer transition-all duration-200 text-center ${
                  isDragging
                    ? 'border-charcoal bg-[#F8E9C8]/40 scale-[1.01]'
                    : 'border-[#242424]/15 bg-[#FAF8FD] hover:border-[#242424]/30 hover:bg-[#F3EEF8]'
                }`}
              >
                <div className="w-12 h-12 rounded-2xl bg-white border border-[#242424]/10 shadow-soft-sm flex items-center justify-center text-charcoal transition-transform group-hover:scale-105">
                  <UploadCloud className="w-6 h-6 text-charcoal" />
                </div>
                <div>
                  <p className="text-sm font-bold text-charcoal">
                    Click to browse <span className="font-normal text-charcoal-muted">or drag & drop your resume</span>
                  </p>
                  <p className="text-xs text-charcoal-muted mt-1">PDF file format only (up to 10MB)</p>
                </div>
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf"
                  onChange={handleFileSelect}
                  className="hidden"
                />
              </div>
            )}
          </div>

          {/* Step 2: Target Role */}
          <div className="mb-8">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2">
                <span className="w-6 h-6 rounded-full bg-[#F8E9C8] text-charcoal font-bold text-xs flex items-center justify-center">
                  2
                </span>
                <span className="text-xs font-bold uppercase tracking-wider text-charcoal">Target Job Role</span>
              </div>
              <span className="text-[11px] font-medium text-charcoal-muted">Tailors assessments</span>
            </div>

            <div className="relative">
              <Target className="absolute left-4 top-1/2 -translate-y-1/2 w-4 h-4 text-charcoal-muted pointer-events-none" />
              <input
                type="text"
                value={targetRole}
                onChange={(e) => { setTargetRole(e.target.value); setError(''); }}
                onKeyDown={(e) => e.key === 'Enter' && canSubmit && handleSubmit()}
                placeholder="e.g. Frontend Engineer, Data Scientist, Backend..."
                className="w-full pl-11 pr-4 py-3.5 bg-[#FAF8FD] border border-[#242424]/15 rounded-2xl text-sm font-medium text-charcoal placeholder:text-charcoal-faint focus:outline-none focus:ring-2 focus:ring-[#242424]/20 focus:border-[#242424] focus:bg-white transition-all"
              />
            </div>

            {/* Quick role suggestion pills */}
            <div className="flex flex-wrap gap-2 mt-3">
              {['Frontend Engineer', 'Backend Developer', 'Full Stack', 'Data Scientist', 'AI/ML Engineer'].map(role => (
                <button
                  key={role}
                  type="button"
                  onClick={() => { setTargetRole(role); setError(''); }}
                  className={`text-[11px] font-semibold px-2.5 py-1 rounded-lg border transition-all ${
                    targetRole === role
                      ? 'bg-charcoal text-white border-charcoal'
                      : 'bg-white hover:bg-[#FAF8FD] border-[#242424]/10 text-charcoal-muted hover:text-charcoal'
                  }`}
                >
                  {role}
                </button>
              ))}
            </div>
          </div>

          {/* Step 3: Optional CGPA */}
          <div className="mb-8">
            <div className="flex items-center justify-between mb-3">
              <div className="flex items-center gap-2">
                <span className="w-6 h-6 rounded-full bg-[#DEECEC] text-teal-deep font-bold text-xs flex items-center justify-center">
                  3
                </span>
                <span className="text-xs font-bold uppercase tracking-wider text-charcoal">CGPA (out of 10)</span>
              </div>
              <span className="text-[11px] font-medium text-charcoal-muted">Optional · or auto-extracted</span>
            </div>

            <input
              type="number"
              min="0"
              max="10"
              step="0.01"
              value={cgpaInput}
              onChange={(e) => { setCgpaInput(e.target.value); setError(''); }}
              placeholder="e.g. 8.45 (leave blank to auto-detect from resume)"
              className="w-full px-4 py-3 bg-[#FAF8FD] border border-[#242424]/15 rounded-2xl text-sm font-medium text-charcoal placeholder:text-charcoal-faint focus:outline-none focus:ring-2 focus:ring-[#242424]/20 focus:border-[#242424] focus:bg-white transition-all"
            />
          </div>

          {/* Error Message */}
          {error && (
            <div className="mb-6 flex items-center gap-2.5 bg-[#FDE4D3]/60 border border-[#F9CCA9] rounded-2xl p-3.5">
              <span className="w-2 h-2 rounded-full bg-peach-dark shrink-0" />
              <p className="text-xs font-semibold text-peach-dark">{error}</p>
            </div>
          )}

          {/* Submit Button */}
          <button
            onClick={handleSubmit}
            disabled={!canSubmit}
            className="w-full relative overflow-hidden bg-charcoal hover:bg-charcoal-hover text-white font-bold py-4 px-6 rounded-2xl transition-all duration-200 shadow-button hover:shadow-button-hover active:scale-[0.99] disabled:opacity-40 disabled:cursor-not-allowed disabled:shadow-none group flex items-center justify-center gap-2"
          >
            {isLoading ? (
              <span className="flex items-center justify-center gap-3">
                <span className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                <span className="text-sm font-semibold">{loadingStage}</span>
              </span>
            ) : (
              <>
                <Zap className="w-4 h-4 fill-white" />
                <span className="text-sm tracking-tight">Initialize Placement Profile</span>
                <ChevronRight className="w-4 h-4 transition-transform duration-200 group-hover:translate-x-1" />
              </>
            )}
          </button>

          {/* Privacy footer */}
          <div className="flex items-center justify-center gap-1.5 mt-5 text-[11px] text-charcoal-muted">
            <Shield className="w-3.5 h-3.5 text-sage-dark" />
            <span>Local parsing first · No data shared without your prompt</span>
          </div>
        </div>

      </div>
    </div>
  );
}
