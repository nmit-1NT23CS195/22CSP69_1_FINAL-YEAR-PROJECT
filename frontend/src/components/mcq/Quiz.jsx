import React, { useState, useEffect, useRef, useCallback } from "react";
import { generateQuiz, saveQuizResult, QUESTION_BANK } from "../../api/mcqService";
import QuizResult from "./QuizResult";
import { useQuiz } from "../../context/QuizContext";
import { useApp } from "../../context/AppContext";
import { useAssessment } from "../../context/AssessmentContext";
import { apiFetch } from "../../config/api";
import {
  BrainCircuit, ChevronRight, Zap, Terminal, Clock,
  CheckCircle2, XCircle, ArrowLeft, RotateCcw, BookOpen,
  Target, ShieldCheck, Cpu, Calculator, Brain, Sparkles
} from "lucide-react";

const TOTAL_TIME = 12 * 60; // 12 minutes for 10 questions

function ProgressRing({ percent, size = 48, stroke = 4, color = "#242424" }) {
  const r = (size - stroke) / 2;
  const circ = 2 * Math.PI * r;
  const offset = circ - (percent / 100) * circ;
  return (
    <svg width={size} height={size} className="rotate-[-90deg]">
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="rgba(36,36,36,0.08)" strokeWidth={stroke} />
      <circle
        cx={size / 2} cy={size / 2} r={r} fill="none"
        stroke={color} strokeWidth={stroke}
        strokeDasharray={circ} strokeDashoffset={offset}
        strokeLinecap="round"
        style={{ transition: 'stroke-dashoffset 0.4s ease' }}
      />
    </svg>
  );
}

function TimerDisplay({ seconds, isWarning }) {
  const mins = Math.floor(seconds / 60);
  const secs = seconds % 60;
  return (
    <div className={`flex items-center gap-1.5 font-mono text-xs font-bold tabular-nums px-3 py-1.5 rounded-full border transition-all ${
      isWarning
        ? 'bg-[#FDE4D3] text-peach-dark border-[#F9CCA9] animate-pulse'
        : 'bg-white text-charcoal border-[#242424]/10 shadow-soft-sm'
    }`}>
      <Clock className="w-3.5 h-3.5 shrink-0" />
      <span>{String(mins).padStart(2, '0')}:{String(secs).padStart(2, '0')}</span>
    </div>
  );
}

// API_BASE_URL imported from ../../config/api

// ── PRS STANDBY SCREEN ───────────────────────────────────────────────────
function PrsStandby({ moduleType, onLaunch, loading, loadingStage, error, onBackToDashboard }) {
  const { initialTargetRole, resumeFile } = useApp();
  const isAptitude = moduleType === 'aptitude';

  const badge = isAptitude
    ? 'Module C · Cognitive Index'
    : 'Module B · Technical Diagnostic';

  const statusLabel = isAptitude
    ? 'Ready to Assess: Foundational Aptitude'
    : (initialTargetRole ? `Target Role: ${initialTargetRole}` : 'Resume Profile Loaded');

  const title = isAptitude
    ? (<>Cognitive Index <span className="underline underline-offset-4 decoration-[#DEECEC] decoration-4">Assessment</span></>)
    : (<>PRS Diagnostic <span className="underline underline-offset-4 decoration-[#F8E9C8] decoration-4">Assessment</span></>);

  const description = isAptitude
    ? '10 calibrated questions spanning quantitative aptitude, logical reasoning, and verbal comprehension. Completely independent of your resume.'
    : 'Personalized 10-question technical diagnostic derived from your resume skill profile and target role. Feeds directly into your Placement Readiness Score.';

  const ctaText = isAptitude ? 'Start Aptitude Assessment' : 'Start Technical Diagnostic Quiz';

  const rules = isAptitude
    ? [
        { icon: '🔢', label: '10 Questions', sub: 'Mixed Aptitude' },
        { icon: '⏱️', label: '12 Minutes',   sub: 'Timed Session' },
        { icon: '📊', label: 'Independent',  sub: 'Cognitive Index' },
      ]
    : [
        { icon: '🎯', label: '10 Questions', sub: 'AI Personalised' },
        { icon: '⏱️', label: '12 Minutes',   sub: 'Timed Session' },
        { icon: '📊', label: 'PRS Tracked',  sub: 'Placement Score' },
      ];

  const IconComp = isAptitude ? Calculator : BrainCircuit;

  return (
    <div className="min-h-screen flex flex-col items-center justify-center p-6 py-10">
      <div className="w-full max-w-xl animate-fade-up">
        {onBackToDashboard && (
          <div className="mb-4">
            <button
              type="button"
              onClick={onBackToDashboard}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-white border border-slate-200/80 text-slate-700 hover:bg-slate-50 hover:text-slate-900 text-sm font-medium shadow-xs transition"
            >
              <ArrowLeft className="w-4 h-4" />
              <span>Back to Dashboard</span>
            </button>
          </div>
        )}

        {/* ── Main Setup Card ─────────────────────────────────────── */}
        <div className="bg-white rounded-[2rem] p-8 sm:p-10 border border-[#242424]/8 shadow-soft-lg text-center">
          <div className="inline-flex items-center justify-center w-16 h-16 rounded-2xl bg-[#FAF8FD] border border-[#242424]/10 mb-5 shadow-soft-sm text-charcoal">
            <IconComp className="w-8 h-8 text-charcoal" />
          </div>

          {/* Module badge */}
          <div className="flex justify-center mb-3">
            <div className={`inline-flex items-center gap-1.5 border rounded-full px-3.5 py-1 text-xs font-bold ${
              isAptitude ? 'bg-[#DEECEC] border-[#C3DFDF] text-teal-deep' : 'bg-[#F8E9C8] border-[#EED9AC] text-charcoal'
            }`}>
              <Terminal className="w-3 h-3" />
              <span>{badge}</span>
            </div>
          </div>

          {statusLabel && (
            <div className="inline-flex items-center gap-1.5 bg-[#FAF8FD] border border-[#242424]/8 rounded-full px-3.5 py-1 text-xs font-semibold text-charcoal-muted mb-4">
              <Target className="w-3.5 h-3.5 text-charcoal" />
              <span>{statusLabel}</span>
            </div>
          )}

          <h1 className="text-3xl sm:text-4xl font-black text-charcoal tracking-tight mb-3">
            {title}
          </h1>
          <p className="text-charcoal-muted text-sm leading-relaxed max-w-md mx-auto mb-6">
            {description}
          </p>

          {/* Resume Vault confirmation card */}
          {!isAptitude && (
            <div className="bg-[#FAF8FD] border border-[#242424]/8 rounded-2xl p-4 mb-6 flex items-center gap-3 text-left">
              <div className="w-9 h-9 rounded-xl bg-white border border-[#242424]/8 flex items-center justify-center shrink-0 shadow-soft-sm">
                <ShieldCheck className="w-5 h-5 text-emerald-600" />
              </div>
              <div className="min-w-0">
                <p className="text-[10px] font-bold text-charcoal-muted uppercase tracking-widest">Resume Profile</p>
                <p className="text-xs font-bold text-charcoal truncate">
                  {resumeFile?.name || 'Resume secured in vault'}
                </p>
              </div>
              <span className="ml-auto text-[10px] font-bold text-teal-deep bg-[#DEECEC] border border-[#C3DFDF] px-2.5 py-0.5 rounded-full shrink-0">
                ✓ Ready
              </span>
            </div>
          )}

          {isAptitude && (
            <div className="bg-[#FAF8FD] border border-[#242424]/8 rounded-2xl p-4 mb-6 flex items-center gap-3 text-left">
              <div className="w-9 h-9 rounded-xl bg-white border border-[#242424]/8 flex items-center justify-center shrink-0 shadow-soft-sm">
                <Brain className="w-5 h-5 text-teal-deep" />
              </div>
              <div className="min-w-0">
                <p className="text-[10px] font-bold text-charcoal-muted uppercase tracking-widest">Cognitive Assessment</p>
                <p className="text-xs font-bold text-charcoal">
                  Quantitative · Logical · Verbal
                </p>
              </div>
              <span className="ml-auto text-[10px] font-bold text-teal-deep bg-[#DEECEC] border border-[#C3DFDF] px-2.5 py-0.5 rounded-full shrink-0">
                Standardized
              </span>
            </div>
          )}

          {/* Rules */}
          <div className="bg-[#FAF8FD] border border-[#242424]/8 rounded-2xl p-4 mb-7">
            <p className="text-[10px] font-bold text-charcoal-muted uppercase tracking-widest mb-3">Assessment Guidelines</p>
            <div className="grid grid-cols-3 gap-2">
              {rules.map(r => (
                <div key={r.label} className="bg-white rounded-xl p-2.5 border border-[#242424]/6 shadow-soft-sm text-center">
                  <div className="text-lg mb-0.5">{r.icon}</div>
                  <p className="text-xs font-extrabold text-charcoal">{r.label}</p>
                  <p className="text-[10px] text-charcoal-muted">{r.sub}</p>
                </div>
              ))}
            </div>
          </div>

          {/* Error Message */}
          {error && (
            <div className="mb-5 flex items-center gap-2 bg-[#FDE4D3] border border-[#F9CCA9] rounded-xl p-3 text-left">
              <span className="w-1.5 h-1.5 rounded-full bg-peach-dark shrink-0" />
              <p className="text-xs font-bold text-peach-dark">{error}</p>
            </div>
          )}

          {/* CTA Button */}
          <button
            onClick={onLaunch}
            disabled={loading}
            className="w-full relative overflow-hidden bg-charcoal hover:bg-black text-white font-bold py-4 px-6 rounded-2xl transition-all duration-200 shadow-button hover:shadow-button-hover active:scale-[0.99] disabled:opacity-40 disabled:cursor-not-allowed group flex items-center justify-center gap-2"
          >
            {loading ? (
              <span className="flex items-center justify-center gap-3">
                <span className="w-5 h-5 border-2 border-white/30 border-t-white rounded-full animate-spin" />
                <span className="text-sm font-semibold">{loadingStage || 'Calibrating Questions...'}</span>
              </span>
            ) : (
              <>
                <Zap className="w-4 h-4 fill-white" />
                <span className="text-sm tracking-tight">{ctaText}</span>
                <ChevronRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
              </>
            )}
          </button>
        </div>

      </div>
    </div>
  );
}

// ── MAIN QUIZ COMPONENT ──────────────────────────────────────────────────────
export default function Quiz({ moduleType = 'technical', onBackToDashboard }) {
  const isAptitude = moduleType === 'aptitude';

  const [phase, setPhase] = useState('landing'); // landing | quiz | result
  const [currentQuestion, setCurrentQuestion] = useState(0);
  const [answers, setAnswers] = useState([]);
  const [quizData, setQuizData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [loadingStage, setLoadingStage] = useState('');
  const [launchError, setLaunchError] = useState('');
  const [resultData, setResultData] = useState(null);
  const [timeLeft, setTimeLeft] = useState(TOTAL_TIME);
  const [selectedAnswer, setSelectedAnswer] = useState(null);
  const [answered, setAnswered] = useState(false);
  const timerRef = useRef(null);
  const sessionIdRef = useRef(null);
  const answersRef = useRef([]);
  const finishQuizRef = useRef(null);

  const handleBackToDashboard = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
    onBackToDashboard?.();
  }, [onBackToDashboard]);

  const { setQ10Score } = useQuiz();
  const { resumeFile, resumeText, initialTargetRole, userId } = useApp();
  const { technicalQuestions, aptitudeQuestions } = useAssessment();

  const _mapStreamQuestions = (rawList) =>
    rawList.map(q => ({
      question:      q.question || q.question_text || '',
      options:       Array.isArray(q.options) ? q.options : JSON.parse(q.options || '[]'),
      correctAnswer: q.correct_answer || q.correctAnswer,
      explanation:   q.explanation || '',
    }));

  const _extractApiError = async (res, fallback) => {
    const raw = await res.text().catch(() => '');
    try {
      const parsed = JSON.parse(raw);
      if (parsed?.detail) {
        return typeof parsed.detail === 'string' ? parsed.detail : JSON.stringify(parsed.detail);
      }
    } catch {}
    return raw || res.statusText || fallback;
  };

  // Timer tick — uses finishQuizRef so interval never resets while always reading latest answersRef
  useEffect(() => {
    if (phase !== 'quiz') return;
    timerRef.current = setInterval(() => {
      setTimeLeft(t => {
        if (t <= 1) {
          clearInterval(timerRef.current);
          timerRef.current = null;
          finishQuizRef.current?.();
          return 0;
        }
        return t - 1;
      });
    }, 1000);
    return () => clearInterval(timerRef.current);
  }, [phase]);

  const handleLaunchPRS = async () => {
    setLaunchError('');

    // Fast path: use pre-streamed technical questions resolved by AssessmentContext
    if (technicalQuestions && technicalQuestions.length > 0) {
      _startQuiz(_mapStreamQuestions(technicalQuestions));
      return;
    }

    if (!resumeFile && !resumeText) {
      setLaunchError('Resume not found in vault. Please re-onboard from the Dashboard.');
      return;
    }
    setLoading(true);

    try {
      setLoadingStage('Analyzing skill profile...');
      const coreForm = new FormData();
      if (resumeFile) {
        coreForm.append('resume_file', resumeFile);
      } else {
        coreForm.append('resume_text', resumeText);
      }
      if (initialTargetRole) coreForm.append('role', initialTargetRole);

      const coreRes = await apiFetch('/ats/score/core', {
        method: 'POST',
        body: coreForm,
      });
      if (!coreRes.ok) {
        const detail = await _extractApiError(coreRes, 'Skill analysis failed.');
        throw new Error(`Skill analysis failed (${coreRes.status}): ${detail}`);
      }
      const coreData = await coreRes.json();

      const cog = coreData.cognitive_analysis || {};
      const sm = cog.skill_matrix || {};
      const verifiedSkills   = (sm.verified_competencies || []).map(s => typeof s === 'string' ? s : s.skill || '');
      const unverifiedSkills = (sm.unverified_skills    || []).map(s => typeof s === 'string' ? s : s.skill || '');
      const missingSkills    = (coreData.missing_skills || []);

      setLoadingStage('Generating personalized questions...');
      const mcqRes = await apiFetch('/api/mcq/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          verified_skills:   verifiedSkills,
          unverified_skills: unverifiedSkills,
          missing_skills:    missingSkills,
        }),
      });
      if (!mcqRes.ok) {
        const detail = await _extractApiError(mcqRes, 'Quiz generation failed.');
        throw new Error(`Quiz generation failed (${mcqRes.status}): ${detail}`);
      }
      const mcqData = await mcqRes.json();

      const questions = _mapStreamQuestions(mcqData.questions || []);

      if (!questions.length) throw new Error('No questions returned. Please try again.');

      _startQuiz(questions);
    } catch (err) {
      setLaunchError(err.message || 'Something went wrong. Please try again.');
    } finally {
      setLoading(false);
      setLoadingStage('');
    }
  };

  const handleLaunchAptitude = () => {
    setLaunchError('');
    if (!aptitudeQuestions || aptitudeQuestions.length === 0) {
      setLaunchError('Aptitude questions are not loaded yet. Please go back to Dashboard and try again.');
      return;
    }
    _startQuiz(_mapStreamQuestions(aptitudeQuestions));
  };

  const _startQuiz = (questions) => {
    sessionIdRef.current = `${moduleType}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    const initialAnswers = new Array(questions.length).fill(null);
    answersRef.current = initialAnswers;
    setQuizData(questions);
    setAnswers(initialAnswers);
    setCurrentQuestion(0);
    setTimeLeft(TOTAL_TIME);
    setSelectedAnswer(null);
    setAnswered(false);
    setResultData(null);
    setPhase('quiz');
  };

  const handleSelectAnswer = (option) => {
    if (answered) return;
    setSelectedAnswer(option);
    const newAnswers = [...answersRef.current];
    newAnswers[currentQuestion] = option;
    answersRef.current = newAnswers;
    setAnswers(newAnswers);
  };

  const handleNext = useCallback(() => {
    if (!selectedAnswer && !answers[currentQuestion]) return;
    if (currentQuestion < quizData.length - 1) {
      setCurrentQuestion(q => q + 1);
      setSelectedAnswer(answers[currentQuestion + 1]);
      setAnswered(false);
    } else {
      finishQuiz();
    }
  }, [currentQuestion, quizData, answers, selectedAnswer]);

  const finishQuiz = useCallback(async () => {
    clearInterval(timerRef.current);
    if (!quizData) return;

    const latestAnswers = answersRef.current;
    let correct = 0;
    const questionResults = quizData.map((q, index) => {
      const userAns = latestAnswers[index];
      const isCorrect = q.correctAnswer === userAns;
      if (isCorrect) correct++;
      return {
        question: q.question,
        answer: q.correctAnswer,
        userAnswer: userAns || '(Skipped)',
        isCorrect,
        explanation: q.explanation,
      };
    });

    const score = (correct / quizData.length) * 100;
    setQ10Score(score);

    await saveQuizResult(quizData, latestAnswers, score);

    // Non-blocking PRS telemetry event for Module B ('technical') / Module C ('aptitude')
    apiFetch('/api/assessment/complete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        user_id: userId || 'default_user',
        module_type: isAptitude ? 'aptitude' : 'technical',
        correct_count: correct,
        total_questions: quizData.length,
        difficulty: 'medium',
        session_id: sessionIdRef.current,
      }),
    }).catch(() => {});

    const tip = score === 100
      ? "Outstanding technical mastery! Your placement readiness profile is in the top tier."
      : score >= 70
        ? "Solid performance. Review the detailed explanations below to patch the remaining concepts."
        : score >= 50
          ? "Good foundation. Deepen your understanding on the missed items below."
          : "Keep practicing! Conceptual mastery grows through deliberate review of explanations.";

    setResultData({
      quizScore: score,
      correct,
      total: quizData.length,
      questions: questionResults,
      improvementTip: tip,
    });
    setPhase('result');
  }, [quizData, setQ10Score, isAptitude, userId]);

  useEffect(() => {
    finishQuizRef.current = finishQuiz;
  }, [finishQuiz]);

  const handleRestart = () => {
    setQuizData(null);
    setResultData(null);
    setAnswers([]);
    setCurrentQuestion(0);
    setSelectedAnswer(null);
    setAnswered(false);
    setPhase('landing');
  };

  // ── LANDING PHASE ──
  if (phase === 'landing') {
    return (
      <PrsStandby
        moduleType={moduleType}
        onLaunch={isAptitude ? handleLaunchAptitude : handleLaunchPRS}
        loading={loading}
        loadingStage={loadingStage}
        error={launchError}
        onBackToDashboard={handleBackToDashboard}
      />
    );
  }

  // ── RESULT PHASE ──
  if (phase === 'result') {
    return (
      <div className="min-h-screen p-6 py-10">
        <div className="max-w-2xl mx-auto mb-4">
          <button
            type="button"
            onClick={handleBackToDashboard}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-white border border-slate-200/80 text-slate-700 hover:bg-slate-50 hover:text-slate-900 text-sm font-medium shadow-xs transition"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Back to Dashboard</span>
          </button>
        </div>
        <QuizResult result={resultData} onStartNew={handleRestart} onBackToDashboard={handleBackToDashboard} />
      </div>
    );
  }

  // ── ACTIVE QUIZ PHASE ──
  const question = quizData[currentQuestion];
  const progress = ((currentQuestion + 1) / quizData.length) * 100;
  const isWarning = timeLeft < 120;
  const currentAnswer = selectedAnswer ?? answers[currentQuestion];

  return (
    <div className="min-h-screen flex items-center justify-center p-6 py-10">
      <div className="relative w-full max-w-2xl animate-fade-up">

        {/* Top Header Bar */}
        <div className="flex items-center justify-between mb-5">
          <button
            type="button"
            onClick={handleBackToDashboard}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-white border border-slate-200/80 text-slate-700 hover:bg-slate-50 hover:text-slate-900 text-sm font-medium shadow-xs transition"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Back to Dashboard</span>
          </button>

          <div className="flex items-center gap-3">
            <span className="text-xs font-mono font-bold text-charcoal-muted">
              Q{currentQuestion + 1} of {quizData.length}
            </span>
            <TimerDisplay seconds={timeLeft} isWarning={isWarning} />
          </div>
        </div>

        {/* Question Card */}
        <div className="bg-white rounded-[2rem] p-8 border border-[#242424]/8 shadow-soft-lg mb-5">
          {/* Question Meta Row */}
          <div className="flex items-center gap-3 mb-6">
            <div className="w-8 h-8 rounded-xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center text-xs font-black text-charcoal shadow-soft-sm">
              {currentQuestion + 1}
            </div>
            <div className="flex-1 flex items-center gap-1">
              {Array.from({ length: quizData.length }, (_, i) => (
                <div
                  key={i}
                  className={`h-1.5 flex-1 rounded-full transition-all duration-300 ${
                    i < currentQuestion
                      ? 'bg-charcoal'
                      : i === currentQuestion
                        ? 'bg-charcoal/70'
                        : 'bg-[#242424]/10'
                  }`}
                />
              ))}
            </div>
            <div className="relative w-10 h-10 shrink-0">
              <ProgressRing percent={progress} size={40} stroke={3} color={isWarning ? '#942B2B' : '#242424'} />
              <div className="absolute inset-0 flex items-center justify-center">
                <span className="text-[10px] font-extrabold text-charcoal">
                  {Math.round(progress)}%
                </span>
              </div>
            </div>
          </div>

          {/* Question Text */}
          <p className="text-lg sm:text-xl font-extrabold text-charcoal leading-snug mb-7 tracking-tight">
            {question.question}
          </p>

          {/* Options */}
          <div className="space-y-3">
            {question.options.map((option, index) => {
              const isSelected = currentAnswer === option;
              const letter = ['A', 'B', 'C', 'D'][index];

              return (
                <button
                  key={index}
                  onClick={() => handleSelectAnswer(option)}
                  className={`w-full flex items-center gap-3.5 p-4 rounded-2xl border text-left transition-all duration-150 group focus:outline-none focus:ring-2 focus:ring-[#242424]/20 ${
                    isSelected
                      ? 'border-charcoal bg-[#F8E9C8] text-charcoal shadow-soft-sm font-bold'
                      : 'border-[#242424]/8 bg-[#FAF8FD] hover:bg-[#F3EEF8] hover:border-[#242424]/15 text-charcoal font-medium'
                  }`}
                >
                  <div className={`w-8 h-8 rounded-xl shrink-0 flex items-center justify-center text-xs font-black border transition-colors ${
                    isSelected
                      ? 'border-charcoal bg-white text-charcoal shadow-soft-sm'
                      : 'border-[#242424]/10 bg-white text-charcoal-muted group-hover:text-charcoal'
                  }`}>
                    {letter}
                  </div>
                  <span className="text-sm leading-snug flex-1">
                    {option}
                  </span>
                  {isSelected && (
                    <CheckCircle2 className="w-5 h-5 text-charcoal shrink-0" />
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Bottom Actions */}
        <div className="flex items-center justify-between gap-3">
          <button
            onClick={() => {
              if (currentQuestion > 0) {
                setCurrentQuestion(q => q - 1);
                setSelectedAnswer(answers[currentQuestion - 1]);
              }
            }}
            disabled={currentQuestion === 0}
            className="flex items-center gap-2 px-4 py-2.5 rounded-full border border-[#242424]/10 bg-white text-charcoal hover:bg-[#FAF8FD] text-xs font-bold transition-all shadow-soft-sm disabled:opacity-30 disabled:cursor-not-allowed"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Previous
          </button>

          <div>
            {currentQuestion < quizData.length - 1 ? (
              <button
                onClick={handleNext}
                disabled={!currentAnswer}
                className="flex items-center gap-2 bg-charcoal hover:bg-black text-white font-bold py-2.5 px-6 rounded-full transition-all text-xs shadow-button hover:shadow-button-hover active:scale-[0.99] disabled:opacity-30 disabled:cursor-not-allowed group"
              >
                <span>Next Question</span>
                <ChevronRight className="w-3.5 h-3.5 transition-transform group-hover:translate-x-0.5" />
              </button>
            ) : (
              <button
                onClick={finishQuiz}
                className="flex items-center gap-2 bg-charcoal hover:bg-black text-white font-bold py-2.5 px-6 rounded-full transition-all text-xs shadow-button hover:shadow-button-hover active:scale-[0.99]"
              >
                <Zap className="w-3.5 h-3.5 fill-white" />
                <span>Finish & Calculate Score</span>
              </button>
            )}
          </div>
        </div>

      </div>
    </div>
  );
}
