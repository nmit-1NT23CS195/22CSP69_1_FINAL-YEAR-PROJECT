/**
 * VideoInterview.jsx — Module D: Multimodal Behavioral Analytics
 * Redesigned for PlaceBuddy Editorial Motion Design System.
 * All existing functionality, WebRTC logic, FormData contracts, and API flows are 100% preserved.
 */

import React, {
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
} from 'react';
import {
  AlertCircle,
  Camera,
  CheckCircle2,
  ChevronRight,
  CircleDot,
  Clock,
  Loader2,
  Mic,
  MicOff,
  RefreshCcw,
  Square,
  TrendingUp,
  Video,
  VideoOff,
  X,
  Sparkles,
  Shield,
  ArrowLeft
} from 'lucide-react';

const API_BASE = 'http://127.0.0.1:8080';
const PREP_SECONDS = 30;
const RECORD_SECONDS = 120;
const DEFAULT_QUESTION_COUNT = 5;

const PHASE = {
  SETUP:      'SETUP',
  INIT:       'INIT',
  PREP:       'PREP',
  RECORDING:  'RECORDING',
  TRANSITION: 'TRANSITION',
  SUBMITTING: 'SUBMITTING',
  RESULTS:    'RESULTS',
  ERROR:      'ERROR',
};

const DIFFICULTY_OPTIONS = [
  {
    value: 'easy',
    label: 'Easy',
    description: 'Foundational questions · 0.85× score multiplier',
    accent: 'text-teal-deep',
    border: 'border-[#C3DFDF]',
    bg: 'bg-[#DEECEC]',
    ring: 'ring-[#242424]/20',
    badge: 'bg-[#DEECEC] text-teal-deep border-[#C3DFDF]',
  },
  {
    value: 'medium',
    label: 'Medium',
    description: 'Standard placement-level · 1.00× score multiplier',
    accent: 'text-charcoal',
    border: 'border-[#EED9AC]',
    bg: 'bg-[#F8E9C8]',
    ring: 'ring-[#242424]/20',
    badge: 'bg-[#F8E9C8] text-charcoal border-[#EED9AC]',
  },
  {
    value: 'hard',
    label: 'Hard',
    description: 'Senior-level depth · 1.15× score multiplier',
    accent: 'text-peach-dark',
    border: 'border-[#F9CCA9]',
    bg: 'bg-[#FDE4D3]',
    ring: 'ring-[#242424]/20',
    badge: 'bg-[#FDE4D3] text-peach-dark border-[#F9CCA9]',
  },
];

function formatTime(secs) {
  const m = Math.floor(secs / 60).toString().padStart(2, '0');
  const s = (secs % 60).toString().padStart(2, '0');
  return `${m}:${s}`;
}

function scoreColor(score) {
  if (score >= 75) return 'text-emerald-700';
  if (score >= 50) return 'text-[#A36F16]';
  return 'text-peach-dark';
}

function scoreBarColor(score) {
  if (score >= 75) return 'bg-emerald-600';
  if (score >= 50) return 'bg-[#A36F16]';
  return 'bg-peach-dark';
}

function Countdown({ seconds, total, label, accent = "text-charcoal" }) {
  const pct = total > 0 ? ((total - seconds) / total) * 100 : 0;
  return (
    <div className="flex flex-col items-center gap-2">
      <div className={`text-6xl font-black tabular-nums tracking-tighter ${accent}`}>
        {formatTime(seconds)}
      </div>
      <p className="text-xs font-bold uppercase tracking-wider text-charcoal-muted">{label}</p>
      <div className="w-48 h-2 bg-[#FAF8FD] border border-[#242424]/8 rounded-full overflow-hidden mt-1">
        <div
          className="h-full rounded-full bg-charcoal transition-all duration-1000"
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function PermissionDeniedCard({ onRetry }) {
  return (
    <div className="flex flex-col items-center gap-5 py-8 px-6 text-center">
      <div className="w-14 h-14 rounded-2xl bg-[#FDE4D3] border border-[#F9CCA9] flex items-center justify-center">
        <VideoOff className="w-7 h-7 text-peach-dark" />
      </div>
      <div>
        <h3 className="text-base font-black text-charcoal mb-1">Camera Access Required</h3>
        <p className="text-xs text-charcoal-muted max-w-sm">
          Please allow camera and microphone access in your browser settings to proceed with the video mock interview.
        </p>
      </div>
      <button
        onClick={onRetry}
        className="flex items-center gap-2 px-5 py-2.5 rounded-full bg-charcoal text-white font-bold text-xs hover:bg-black transition-all shadow-button"
      >
        <RefreshCcw className="w-3.5 h-3.5" /> Retry Permissions
      </button>
    </div>
  );
}

function QuestionCard({ question, index, total }) {
  return (
    <div className="relative p-6 rounded-3xl border border-[#242424]/8 bg-white shadow-soft">
      <div className="flex items-center gap-2 mb-3">
        <span className="text-[11px] font-bold text-charcoal bg-[#FDE4D3] px-2.5 py-0.5 rounded-full border border-[#F9CCA9] uppercase tracking-wider">
          Question {index + 1} of {total}
        </span>
        <span className="text-[11px] font-semibold text-charcoal-muted uppercase tracking-wider">
          {question.question_type} · {question.difficulty}
        </span>
      </div>
      <p className="text-charcoal font-bold text-base leading-relaxed">
        {question.question_text}
      </p>
    </div>
  );
}

function ResultCard({ evaluation, questionText, index, acoustics }) {
  const score = evaluation?.weighted_score ?? 0;
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="rounded-2xl border border-[#242424]/8 bg-white overflow-hidden shadow-soft-sm">
      <button
        className="w-full flex items-center gap-4 p-5 text-left hover:bg-[#FAF8FD] transition-colors"
        onClick={() => setExpanded(v => !v)}
      >
        <div className="shrink-0 w-9 h-9 rounded-xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center font-bold text-xs text-charcoal shadow-soft-sm">
          Q{index + 1}
        </div>
        <div className="flex-1 min-w-0">
          <p className="text-xs sm:text-sm text-charcoal font-bold truncate pr-3">{questionText}</p>
          <div className="mt-1.5 h-1.5 bg-[#FAF8FD] border border-[#242424]/6 rounded-full overflow-hidden w-full">
            <div
              className={`h-full rounded-full ${scoreBarColor(score)} transition-all duration-500`}
              style={{ width: `${(score / 10) * 100}%` }}
            />
          </div>
        </div>
        <div className={`shrink-0 text-xl font-black tabular-nums ${scoreColor(score)}`}>
          {score.toFixed(1)}
          <span className="text-xs text-charcoal-muted font-normal">/100</span>
        </div>
        <ChevronRight
          className={`shrink-0 w-4 h-4 text-charcoal-muted transition-transform duration-200 ${expanded ? 'rotate-90' : ''}`}
        />
      </button>

      {expanded && (
        <div className="px-5 pb-5 space-y-4 border-t border-[#242424]/6 pt-4 bg-[#FAF8FD]">
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
            {[
              { label: 'Technical', val: evaluation?.technical_correctness },
              { label: 'Relevance', val: evaluation?.relevance },
              { label: 'Completeness', val: evaluation?.completeness },
              { label: 'STAR Structure', val: evaluation?.star_structure_score },
            ].map(({ label, val }) => (
              <div key={label} className="bg-white rounded-xl p-3 border border-[#242424]/6 shadow-soft-sm">
                <p className="text-[10px] text-charcoal-muted uppercase tracking-wider font-bold mb-0.5">{label}</p>
                <p className={`text-base font-black tabular-nums ${scoreColor(val ?? 0)}`}>
                  {(val ?? 0).toFixed(1)}<span className="text-[10px] text-charcoal-muted font-normal">/100</span>
                </p>
              </div>
            ))}
          </div>

          {evaluation?.feedback && (
            <div className="bg-white border border-[#242424]/8 rounded-xl p-4 shadow-soft-sm">
              <p className="text-[10px] font-bold text-charcoal uppercase tracking-widest mb-1.5">AI Evaluation Feedback</p>
              <p className="text-xs text-charcoal leading-relaxed font-medium">{evaluation.feedback}</p>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {evaluation?.strengths?.length > 0 && (
              <div className="bg-[#EAF4EE] p-3.5 rounded-xl border border-[#B2D8C0]">
                <p className="text-[10px] font-bold text-sage-dark uppercase tracking-widest mb-1.5">Strengths</p>
                <ul className="space-y-1">
                  {evaluation.strengths.slice(0, 3).map((s, i) => (
                    <li key={i} className="text-xs text-sage-dark font-medium flex items-start gap-1.5">
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-700 shrink-0 mt-0.5" />
                      <span>{s}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {evaluation?.improvements?.length > 0 && (
              <div className="bg-[#FFF2EB] p-3.5 rounded-xl border border-[#F9CCA9]">
                <p className="text-[10px] font-bold text-peach-dark uppercase tracking-widest mb-1.5">Areas to Fortify</p>
                <ul className="space-y-1">
                  {evaluation.improvements.slice(0, 3).map((s, i) => (
                    <li key={i} className="text-xs text-peach-dark font-medium flex items-start gap-1.5">
                      <TrendingUp className="w-3.5 h-3.5 text-peach-dark shrink-0 mt-0.5" />
                      <span>{s}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {acoustics && Object.keys(acoustics).length > 0 && (
            <div className="border-t border-[#242424]/6 pt-3">
              <p className="text-[10px] font-bold text-charcoal-muted uppercase tracking-widest mb-1.5">Acoustic Speech Signals</p>
              <div className="flex flex-wrap gap-2">
                {acoustics.wpm != null && (
                  <span className="text-[11px] bg-white border border-[#242424]/8 rounded-lg px-2.5 py-1 text-charcoal font-mono font-semibold">
                    {acoustics.wpm} WPM
                  </span>
                )}
                {acoustics.pause_count != null && (
                  <span className="text-[11px] bg-white border border-[#242424]/8 rounded-lg px-2.5 py-1 text-charcoal font-mono font-semibold">
                    {acoustics.pause_count} pauses
                  </span>
                )}
                {acoustics.filler_word_density != null && (
                  <span className="text-[11px] bg-white border border-[#242424]/8 rounded-lg px-2.5 py-1 text-charcoal font-mono font-semibold">
                    {(acoustics.filler_word_density * 100).toFixed(1)}% fillers
                  </span>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

export default function VideoInterview({ targetRole = 'Software Engineer', onBack }) {
  const [phase, setPhase]                       = useState(PHASE.SETUP);
  const [selectedDifficulty, setSelectedDifficulty] = useState('medium');
  const [questions, setQuestions]               = useState([]);
  const [currentQ, setCurrentQ]                 = useState(0);
  const [timer, setTimer]                       = useState(0);
  const [blobs, setBlobs]                       = useState([]);
  const [isFetching, setIsFetching]             = useState(false);
  const [setupError, setSetupError]             = useState('');
  const [permError, setPermError]               = useState(false);
  const [fetchError, setFetchError]             = useState('');
  const [submitError, setSubmitError]           = useState('');
  const [results, setResults]                   = useState(null);
  const [isMuted, setIsMuted]                   = useState(false);
  const [isCamOff, setIsCamOff]                 = useState(false);

  const videoRef      = useRef(null);
  const streamRef     = useRef(null);
  const recorderRef   = useRef(null);
  const chunksRef     = useRef([]);
  const timerRef      = useRef(null);

  const stopTimer = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const stopStream = useCallback(() => {
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
  }, []);

  useEffect(() => {
    return () => {
      stopTimer();
      stopStream();
      if (recorderRef.current?.state === 'recording') {
        recorderRef.current.stop();
      }
    };
  }, [stopTimer, stopStream]);

  const initSession = useCallback(async () => {
    setPhase(PHASE.INIT);
    setPermError(false);
    setFetchError('');
    setSetupError('');
    setIsFetching(true);
    setBlobs([]);
    setCurrentQ(0);

    let stream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: true });
    } catch {
      setPermError(true);
      setPhase(PHASE.ERROR);
      setIsFetching(false);
      return;
    }
    streamRef.current = stream;
    if (videoRef.current) {
      videoRef.current.srcObject = stream;
    }

    try {
      const url = new URL(`${API_BASE}/api/interview/questions`);
      url.searchParams.set('role', targetRole);
      url.searchParams.set('difficulty', selectedDifficulty);

      const res = await fetch(url.toString());
      if (!res.ok) throw new Error(`HTTP ${res.status} — ${res.statusText}`);

      const data = await res.json();
      const qs = data?.questions ?? [];

      if (!qs || qs.length === 0) {
        setSetupError('Notice: Database returned 0 questions for this role. Please try a different role or difficulty.');
        setPhase(PHASE.SETUP);
        stopStream();
        setIsFetching(false);
        return;
      }

      setQuestions(qs);
      setIsFetching(false);
      startPrep(0);
    } catch (err) {
      const msg = err?.message ?? 'Failed to fetch interview questions.';
      setSetupError(`Error: ${msg}`);
      setFetchError(msg);
      setPhase(PHASE.SETUP);
      stopStream();
      setIsFetching(false);
    }
  }, [targetRole, selectedDifficulty, stopStream]);

  useEffect(() => {
    if (videoRef.current && streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  });

  const startPrep = useCallback((qIndex) => {
    stopTimer();
    setCurrentQ(qIndex);
    setPhase(PHASE.PREP);
    setTimer(PREP_SECONDS);

    timerRef.current = setInterval(() => {
      setTimer(prev => {
        if (prev <= 1) {
          clearInterval(timerRef.current);
          timerRef.current = null;
          startRecording(qIndex);
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
  }, [stopTimer]);

  const startRecording = useCallback((qIndex) => {
    stopTimer();
    if (!streamRef.current) return;

    chunksRef.current = [];
    const recorder = new MediaRecorder(streamRef.current, {
      mimeType: MediaRecorder.isTypeSupported('video/webm;codecs=vp9,opus')
        ? 'video/webm;codecs=vp9,opus'
        : 'video/webm',
    });

    recorder.ondataavailable = e => {
      if (e.data?.size > 0) chunksRef.current.push(e.data);
    };

    recorder.onstop = () => {
      const blob = new Blob(chunksRef.current, { type: 'video/webm' });
      setBlobs(prev => {
        const updated = [...prev];
        updated[qIndex] = blob;
        return updated;
      });
      setQuestions(currentQs => {
        const totalQs = currentQs.length;
        const nextQ = qIndex + 1;
        if (nextQ < totalQs) {
          setPhase(PHASE.TRANSITION);
          setTimeout(() => startPrep(nextQ), 1200);
        } else {
          setPhase(PHASE.SUBMITTING);
        }
        return currentQs;
      });
    };

    recorder.start(250);
    recorderRef.current = recorder;

    setPhase(PHASE.RECORDING);
    setTimer(RECORD_SECONDS);

    timerRef.current = setInterval(() => {
      setTimer(prev => {
        if (prev <= 1) {
          clearInterval(timerRef.current);
          timerRef.current = null;
          stopRecording();
          return 0;
        }
        return prev - 1;
      });
    }, 1000);
  }, [stopTimer, startPrep]);

  const stopRecording = useCallback(() => {
    stopTimer();
    if (recorderRef.current?.state === 'recording') {
      recorderRef.current.stop();
    }
  }, [stopTimer]);

  useEffect(() => {
    const totalQs = questions.length;
    if (
      phase === PHASE.SUBMITTING &&
      totalQs > 0 &&
      blobs.filter(Boolean).length === totalQs
    ) {
      submitInterview(blobs, questions);
    }
  }, [phase, blobs, questions]);

  const submitInterview = async (recordedBlobs, qs) => {
    setSubmitError('');
    const form = new FormData();

    form.append('question_ids', JSON.stringify(qs.map(q => q.id)));
    form.append('target_role', targetRole);
    form.append('difficulty', selectedDifficulty);

    recordedBlobs.forEach((blob, i) => {
      form.append(`video_${i + 1}`, blob, `answer_${i + 1}.webm`);
    });

    try {
      const res = await fetch(`${API_BASE}/api/interview/submit`, {
        method: 'POST',
        body: form,
      });
      if (!res.ok) {
        const txt = await res.text();
        throw new Error(`Server error ${res.status}: ${txt}`);
      }
      const data = await res.json();
      setResults(data);
      stopStream();
      setPhase(PHASE.RESULTS);
    } catch (err) {
      setSubmitError(err.message ?? 'Submission failed. Please try again.');
      setPhase(PHASE.ERROR);
    }
  };

  const toggleMute = () => {
    const audioTrack = streamRef.current?.getAudioTracks()[0];
    if (!audioTrack) return;
    audioTrack.enabled = !audioTrack.enabled;
    setIsMuted(!audioTrack.enabled);
  };

  const toggleCam = () => {
    const videoTrack = streamRef.current?.getVideoTracks()[0];
    if (!videoTrack) return;
    videoTrack.enabled = !videoTrack.enabled;
    setIsCamOff(!videoTrack.enabled);
  };

  const totalQuestions = questions.length || DEFAULT_QUESTION_COUNT;
  const currentQuestion = questions[currentQ];
  const progressPct = useMemo(
    () => (blobs.filter(Boolean).length / totalQuestions) * 100,
    [blobs, totalQuestions]
  );

  return (
    <div className="min-h-screen flex flex-col text-charcoal">
      {/* ── TOP NAV ──────────────────────────────────────────────────────── */}
      <nav className="flex items-center justify-between px-6 sm:px-10 py-4 bg-white/75 backdrop-blur-md border-b border-[#242424]/6 sticky top-0 z-50">
        <div className="flex items-center gap-3">
          <div className="w-8 h-8 rounded-xl bg-charcoal flex items-center justify-center text-white shadow-soft-sm">
            <Video className="w-4 h-4" />
          </div>
          <div>
            <span className="text-sm font-extrabold text-charcoal tracking-tight">Module D</span>
            <span className="text-xs text-charcoal-muted ml-2">· Behavioral Video Analytics</span>
          </div>
        </div>

        <div className="flex items-center gap-4">
          <div className="hidden sm:flex items-center gap-2">
            <span className="text-[11px] font-mono font-bold text-charcoal-muted">
              {blobs.filter(Boolean).length}/{totalQuestions} recorded
            </span>
            <div className="w-28 h-1.5 bg-[#FAF8FD] border border-[#242424]/8 rounded-full overflow-hidden">
              <div
                className="h-full bg-charcoal rounded-full transition-all duration-500"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>
          <button
            onClick={onBack}
            className="flex items-center gap-1.5 text-xs font-bold text-charcoal bg-white border border-[#242424]/10 hover:bg-[#FAF8FD] px-3.5 py-1.5 rounded-full shadow-soft-sm transition-all"
          >
            <X className="w-3.5 h-3.5" /> Exit
          </button>
        </div>
      </nav>

      {/* ── BODY ─────────────────────────────────────────────────────────── */}
      <div className="flex-1 flex flex-col items-center justify-start px-4 py-8 max-w-5xl mx-auto w-full gap-6">

        {/* ── PHASE: SETUP ──────────────────────────────────────────────── */}
        {phase === PHASE.SETUP && (
          <div className="w-full max-w-lg mx-auto mt-8 flex flex-col gap-6 animate-fade-up">
            <div className="text-center">
              <div className="inline-flex items-center justify-center w-14 h-14 rounded-2xl bg-[#FDE4D3] border border-[#F9CCA9] mb-3 text-peach-dark shadow-soft-sm">
                <Video className="w-7 h-7" />
              </div>
              <h2 className="text-3xl font-black text-charcoal tracking-tight mb-1">
                Video Mock Interview
              </h2>
              <p className="text-xs text-charcoal-muted">
                Target Role: <span className="text-charcoal font-bold">{targetRole}</span>
              </p>
            </div>

            {/* Difficulty Selector */}
            <div className="bg-white rounded-3xl p-6 border border-[#242424]/8 shadow-soft">
              <p className="text-xs font-bold text-charcoal uppercase tracking-wider mb-3">
                Select Assessment Difficulty
              </p>
              <div className="flex flex-col gap-2.5">
                {DIFFICULTY_OPTIONS.map(opt => (
                  <button
                    key={opt.value}
                    onClick={() => setSelectedDifficulty(opt.value)}
                    className={`relative w-full flex items-center gap-3.5 p-4 rounded-2xl border text-left transition-all duration-150 ${
                      selectedDifficulty === opt.value
                        ? 'border-charcoal bg-[#FAF8FD] shadow-soft-sm'
                        : 'border-[#242424]/8 bg-white hover:bg-[#FAF8FD]'
                    }`}
                  >
                    <div className={`shrink-0 w-4 h-4 rounded-full border-2 flex items-center justify-center ${
                      selectedDifficulty === opt.value ? 'border-charcoal' : 'border-[#242424]/30'
                    }`}>
                      {selectedDifficulty === opt.value && (
                        <div className="w-2 h-2 rounded-full bg-charcoal" />
                      )}
                    </div>

                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-extrabold text-charcoal">
                          {opt.label}
                        </span>
                      </div>
                      <p className="text-xs text-charcoal-muted mt-0.5">{opt.description}</p>
                    </div>

                    <span className={`shrink-0 text-[10px] font-bold px-2 py-0.5 rounded-full border ${opt.badge}`}>
                      {opt.value === 'easy' ? '0.85×' : opt.value === 'hard' ? '1.15×' : '1.00×'}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* Info Callout */}
            <div className="flex items-start gap-3 bg-[#DEECEC]/60 border border-[#C3DFDF] rounded-2xl p-4 text-left">
              <span className="text-teal-deep text-sm font-bold">ℹ</span>
              <p className="text-xs text-charcoal leading-relaxed font-medium">
                You will record responses to 5 interview questions with 30 seconds of thinking time and 2 minutes of recording per answer.
              </p>
            </div>

            {setupError && (
              <div className="flex items-start gap-2.5 bg-[#FDE4D3] border border-[#F9CCA9] rounded-2xl p-3.5">
                <AlertCircle className="w-4 h-4 text-peach-dark mt-0.5 shrink-0" />
                <p className="text-xs font-bold text-peach-dark">{setupError}</p>
              </div>
            )}

            {/* CTA */}
            <button
              onClick={initSession}
              disabled={isFetching}
              className="w-full flex items-center justify-center gap-2 py-4 rounded-2xl bg-charcoal hover:bg-black text-white font-bold text-sm shadow-button hover:shadow-button-hover active:scale-[0.99] transition-all disabled:opacity-50"
            >
              {isFetching ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  <span>Configuring Session…</span>
                </>
              ) : (
                <>
                  <CircleDot className="w-4 h-4 text-white" />
                  <span>Start Interview ({DIFFICULTY_OPTIONS.find(o => o.value === selectedDifficulty)?.label})</span>
                </>
              )}
            </button>
          </div>
        )}

        {/* ── PHASE: INIT ──────────────────────────────────────────────── */}
        {phase === PHASE.INIT && (
          <div className="flex flex-col items-center gap-4 mt-20 text-center animate-fade-up">
            <Loader2 className="w-10 h-10 text-charcoal animate-spin" />
            <p className="text-base font-bold text-charcoal">Setting up interview studio…</p>
            <p className="text-xs text-charcoal-muted font-mono">Calibrating video feed · Pulling question set</p>
          </div>
        )}

        {/* ── PHASE: ERROR ──────────────────────────────────────────────── */}
        {phase === PHASE.ERROR && (
          <div className="w-full max-w-lg mx-auto mt-12 p-8 rounded-3xl border border-[#242424]/8 bg-white shadow-soft animate-fade-up">
            {permError ? (
              <PermissionDeniedCard onRetry={initSession} />
            ) : (
              <div className="flex flex-col items-center gap-4 text-center">
                <AlertCircle className="w-10 h-10 text-peach-dark" />
                <div>
                  <h3 className="text-base font-black text-charcoal mb-1">Session Notice</h3>
                  <p className="text-xs text-charcoal-muted font-mono break-all">
                    {fetchError || submitError || 'Session interrupted. Please try again.'}
                  </p>
                </div>
                <button
                  onClick={() => { stopStream(); setPhase(PHASE.SETUP); setResults(null); setBlobs([]); }}
                  className="flex items-center gap-2 px-5 py-2.5 rounded-full bg-charcoal text-white font-bold text-xs hover:bg-black transition-all shadow-button"
                >
                  <RefreshCcw className="w-3.5 h-3.5" /> Try Again
                </button>
              </div>
            )}
          </div>
        )}

        {/* ── PHASE: PREP / RECORDING / TRANSITION ──────────────────────── */}
        {[PHASE.PREP, PHASE.RECORDING, PHASE.TRANSITION].includes(phase) && currentQuestion && (
          <div className="w-full flex flex-col lg:flex-row gap-6 animate-fade-up">
            {/* Left — Video Viewport */}
            <div className="flex flex-col gap-4 lg:w-1/2">
              <div className="relative rounded-3xl overflow-hidden border border-[#242424]/8 bg-black aspect-video shadow-soft">
                <video
                  ref={videoRef}
                  autoPlay
                  muted
                  playsInline
                  className={`w-full h-full object-cover transition-opacity duration-300 ${isCamOff ? 'opacity-0' : 'opacity-100'}`}
                />
                {isCamOff && (
                  <div className="absolute inset-0 flex items-center justify-center bg-charcoal text-white">
                    <VideoOff className="w-10 h-10 opacity-40" />
                  </div>
                )}

                {/* REC badge */}
                {phase === PHASE.RECORDING && (
                  <div className="absolute top-4 left-4 flex items-center gap-2 bg-red-600/90 text-white rounded-full px-3 py-1 shadow-soft-sm">
                    <span className="w-2 h-2 rounded-full bg-white animate-pulse" />
                    <span className="text-[10px] font-black uppercase tracking-widest">RECORDING</span>
                  </div>
                )}

                {/* Prep badge */}
                {phase === PHASE.PREP && (
                  <div className="absolute top-4 right-4 flex items-center gap-1.5 bg-[#F8E9C8] text-charcoal rounded-full px-3 py-1 shadow-soft-sm border border-[#EED9AC]">
                    <Clock className="w-3.5 h-3.5" />
                    <span className="text-[10px] font-bold uppercase tracking-wider">Prep Time</span>
                  </div>
                )}

                {/* Transition overlay */}
                {phase === PHASE.TRANSITION && (
                  <div className="absolute inset-0 flex items-center justify-center bg-black/60 backdrop-blur-sm text-white">
                    <div className="text-center">
                      <CheckCircle2 className="w-10 h-10 text-emerald-400 mx-auto mb-2" />
                      <p className="text-sm font-bold">Answer captured!</p>
                      <p className="text-xs text-white/70 mt-0.5">Loading next question…</p>
                    </div>
                  </div>
                )}
              </div>

              {/* Media Controls */}
              <div className="flex items-center justify-center gap-3">
                <button
                  onClick={toggleMute}
                  className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border text-xs font-bold transition-all shadow-soft-sm ${
                    isMuted
                      ? 'bg-[#FDE4D3] border-[#F9CCA9] text-peach-dark'
                      : 'bg-white border-[#242424]/10 text-charcoal hover:bg-[#FAF8FD]'
                  }`}
                >
                  {isMuted ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
                  {isMuted ? 'Unmute Mic' : 'Mute Mic'}
                </button>
                <button
                  onClick={toggleCam}
                  className={`flex items-center gap-1.5 px-3.5 py-1.5 rounded-full border text-xs font-bold transition-all shadow-soft-sm ${
                    isCamOff
                      ? 'bg-[#FDE4D3] border-[#F9CCA9] text-peach-dark'
                      : 'bg-white border-[#242424]/10 text-charcoal hover:bg-[#FAF8FD]'
                  }`}
                >
                  {isCamOff ? <VideoOff className="w-3.5 h-3.5" /> : <Video className="w-3.5 h-3.5" />}
                  {isCamOff ? 'Turn Cam On' : 'Turn Cam Off'}
                </button>
              </div>
            </div>

            {/* Right — Question & Timer Card */}
            <div className="flex flex-col gap-5 lg:w-1/2 justify-center">
              <QuestionCard
                question={currentQuestion}
                index={currentQ}
                total={totalQuestions}
              />

              <div className="flex flex-col items-center py-4 bg-white rounded-3xl border border-[#242424]/8 shadow-soft">
                {phase === PHASE.PREP && (
                  <Countdown
                    seconds={timer}
                    total={PREP_SECONDS}
                    label="Think before you answer"
                    accent="text-charcoal"
                  />
                )}
                {phase === PHASE.RECORDING && (
                  <Countdown
                    seconds={timer}
                    total={RECORD_SECONDS}
                    label="Recording live — speak with clarity"
                    accent="text-peach-dark"
                  />
                )}
                {phase === PHASE.TRANSITION && (
                  <div className="flex flex-col items-center gap-2 py-4">
                    <Loader2 className="w-7 h-7 text-charcoal animate-spin" />
                    <p className="text-xs font-bold text-charcoal">
                      {currentQ + 1 < totalQuestions ? `Transitioning to question ${currentQ + 2}…` : 'Processing submissions…'}
                    </p>
                  </div>
                )}
              </div>

              {/* Action buttons */}
              <div>
                {phase === PHASE.PREP && (
                  <button
                    onClick={() => {
                      stopTimer();
                      startRecording(currentQ);
                    }}
                    className="w-full flex items-center justify-center gap-2 py-3.5 rounded-2xl bg-charcoal hover:bg-black text-white font-bold text-xs shadow-button hover:shadow-button-hover active:scale-[0.99] transition-all"
                  >
                    <CircleDot className="w-4 h-4 text-white" />
                    <span>Skip Prep & Record Now</span>
                  </button>
                )}
                {phase === PHASE.RECORDING && (
                  <button
                    onClick={stopRecording}
                    className="w-full flex items-center justify-center gap-2 py-3.5 rounded-2xl bg-white border border-[#242424]/15 hover:border-charcoal text-charcoal font-bold text-xs shadow-soft transition-all"
                  >
                    <Square className="w-4 h-4 fill-peach-dark text-peach-dark" />
                    <span>Finish Answering This Question</span>
                  </button>
                )}
              </div>

              {/* Question Pips */}
              <div className="flex items-center justify-center gap-2">
                {Array.from({ length: totalQuestions }).map((_, i) => (
                  <div
                    key={i}
                    className={`h-2 rounded-full transition-all duration-300 ${
                      i < blobs.filter(Boolean).length
                        ? 'bg-emerald-600 w-6'
                        : i === currentQ
                        ? 'bg-charcoal w-8'
                        : 'bg-[#242424]/15 w-3'
                    }`}
                  />
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ── PHASE: SUBMITTING ──────────────────────────────────────────── */}
        {phase === PHASE.SUBMITTING && (
          <div className="flex flex-col items-center gap-5 mt-20 text-center animate-fade-up bg-white p-10 rounded-3xl border border-[#242424]/8 shadow-soft-lg max-w-md mx-auto">
            <div className="w-14 h-14 rounded-2xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center text-charcoal shadow-soft-sm">
              <Loader2 className="w-7 h-7 text-charcoal animate-spin" />
            </div>
            <div>
              <h3 className="text-lg font-black text-charcoal mb-1">Evaluating Video Responses…</h3>
              <p className="text-xs text-charcoal-muted">
                Whisper ASR transcription · STAR matrix analysis · Acoustic speech signals
              </p>
            </div>
            <div className="w-56 h-1.5 bg-[#FAF8FD] border border-[#242424]/8 rounded-full overflow-hidden">
              <div className="h-full bg-charcoal rounded-full animate-pulse" style={{ width: '65%' }} />
            </div>
          </div>
        )}

        {/* ── PHASE: RESULTS ────────────────────────────────────────────── */}
        {phase === PHASE.RESULTS && results && (
          <div className="w-full flex flex-col gap-6 pb-12 animate-fade-up">
            {/* Score Hero */}
            <div className="bg-white rounded-[2rem] p-8 border border-[#242424]/8 shadow-soft-lg text-center">
              <span className="text-[10px] font-bold text-charcoal-muted uppercase tracking-[0.2em] block mb-2">
                Composite Interview Performance
              </span>
              <div className={`text-7xl sm:text-8xl font-black tabular-nums leading-none mb-1 ${scoreColor(results.composite_score)}`}>
                {results.composite_score?.toFixed(1)}
              </div>
              <p className="text-charcoal-muted text-xs font-mono">out of 100.0 · difficulty calibrated</p>

              {results.difficulty_multiplier != null && results.difficulty_multiplier !== 1.0 && (
                <div className="mt-3 inline-flex items-center gap-2 text-xs font-mono text-charcoal-muted">
                  <span className="bg-[#FAF8FD] border border-[#242424]/8 rounded-lg px-2.5 py-1 text-charcoal font-bold">
                    Raw: {results.raw_composite_score?.toFixed(1)}
                  </span>
                  <span>×</span>
                  <span className="bg-[#FAF8FD] border border-[#242424]/8 rounded-lg px-2.5 py-1 text-charcoal font-bold">
                    {results.difficulty_multiplier?.toFixed(2)}× {results.difficulty}
                  </span>
                  <span>=</span>
                  <span className={`px-2.5 py-1 rounded-lg border font-bold ${scoreColor(results.composite_score)} bg-white border-[#242424]/10`}>
                    {results.composite_score?.toFixed(1)}
                  </span>
                </div>
              )}
            </div>

            {/* Questions Breakdown */}
            <div>
              <h3 className="text-xs font-bold text-charcoal uppercase tracking-widest mb-3 px-1">
                Question Performance Breakdown
              </h3>
              <div className="space-y-3">
                {results.evaluations?.map((ev, i) => (
                  <ResultCard
                    key={i}
                    index={i}
                    evaluation={ev}
                    questionText={results.questions?.[i]?.question_text ?? `Question ${i + 1}`}
                    acoustics={results.acoustic_metrics?.[i]}
                  />
                ))}
              </div>
            </div>

            {/* Action Buttons */}
            <div className="flex flex-col sm:flex-row gap-3 pt-2">
              <button
                onClick={() => { stopStream(); setPhase(PHASE.SETUP); setResults(null); setBlobs([]); }}
                className="flex-1 flex items-center justify-center gap-2 py-3.5 rounded-2xl bg-charcoal hover:bg-black text-white font-bold text-xs transition-all shadow-button hover:shadow-button-hover active:scale-[0.99]"
              >
                <RefreshCcw className="w-4 h-4" /> Retake Interview
              </button>
              <button
                onClick={onBack}
                className="flex-1 flex items-center justify-center gap-2 py-3.5 rounded-2xl bg-white hover:bg-[#FAF8FD] border border-[#242424]/10 text-charcoal font-bold text-xs transition-all shadow-soft-sm"
              >
                ← Return to Dashboard
              </button>
            </div>
          </div>
        )}

      </div>
    </div>
  );
}
