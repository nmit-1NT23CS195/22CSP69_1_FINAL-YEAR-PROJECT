/**
 * VideoInterview.jsx — Module D: Multimodal Behavioral Analytics
 * ================================================================
 * A self-contained state-machine component that:
 *   1. Requests camera + mic permissions via getUserMedia.
 *   2. Fetches 5 questions from the backend for the candidate's role.
 *   3. Steps through Prep (30s) → Record (120s max) for each question.
 *   4. Collects 5 video Blobs, assembles the FormData per the API contract,
 *      and POSTs to /api/interview/submit.
 *   5. Renders a full results view with per-question feedback.
 *
 * Designed to match PlaceBuddy's light editorial theme across Setup, Prep,
 * Recording, Evaluation, and Results — all styling uses Tailwind utilities.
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
  ArrowLeft,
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
} from 'lucide-react';
import { API_BASE_URL, apiFetch } from '../../config/api';

// ── Constants ──────────────────────────────────────────────────────────────────
const API_BASE        = API_BASE_URL;
const PREP_SECONDS    = 30;   // Phase 2: thinking time per question
const RECORD_SECONDS  = 120;  // Phase 3: max recording time per question
// TOTAL_QUESTIONS is now dynamic — set from the API response length.
// This constant is kept only for the UI info callout text.
const DEFAULT_QUESTION_COUNT = 5;

// ── State machine phases ───────────────────────────────────────────────────────
const PHASE = {
  SETUP:      'SETUP',      // user selects difficulty before anything starts
  INIT:       'INIT',       // requesting camera permissions / fetching questions
  PREP:       'PREP',       // countdown before recording starts
  RECORDING:  'RECORDING',  // MediaRecorder is active
  TRANSITION: 'TRANSITION', // brief pause between questions
  SUBMITTING: 'SUBMITTING', // uploading to backend
  RESULTS:    'RESULTS',    // showing evaluation report
  ERROR:      'ERROR',      // unrecoverable error
};

// ── Difficulty config ──────────────────────────────────────────────────────────
const DIFFICULTY_OPTIONS = [
  {
    value: 'easy',
    label: 'Easy',
    description: 'Foundational questions · 0.85× score multiplier',
    accent: 'text-emerald-700',
    dot: 'bg-emerald-600',
    border: 'border-emerald-500',
    bg: 'bg-emerald-50/70',
    ring: 'ring-emerald-500/20',
    badge: 'bg-emerald-100 text-emerald-800 border-emerald-200',
  },
  {
    value: 'medium',
    label: 'Medium',
    description: 'Standard placement-level · 1.00× score multiplier',
    accent: 'text-amber-700',
    dot: 'bg-amber-600',
    border: 'border-amber-500',
    bg: 'bg-amber-50/70',
    ring: 'ring-amber-500/20',
    badge: 'bg-amber-100 text-amber-800 border-amber-200',
  },
  {
    value: 'hard',
    label: 'Hard',
    description: 'Senior-level depth · 1.15× score multiplier',
    accent: 'text-rose-700',
    dot: 'bg-rose-600',
    border: 'border-rose-500',
    bg: 'bg-rose-50/70',
    ring: 'ring-rose-500/20',
    badge: 'bg-rose-100 text-rose-800 border-rose-200',
  },
];

// ── Helpers ────────────────────────────────────────────────────────────────────
function formatTime(secs) {
  const m = Math.floor(secs / 60).toString().padStart(2, '0');
  const s = (secs % 60).toString().padStart(2, '0');
  return `${m}:${s}`;
}

function scoreColor(score) {
  if (score >= 75) return 'text-emerald-700';
  if (score >= 50) return 'text-amber-700';
  return 'text-rose-700';
}

function scoreBarColor(score) {
  if (score >= 75) return 'from-emerald-500 to-teal-500';
  if (score >= 50) return 'from-amber-500 to-orange-400';
  return 'from-rose-500 to-red-500';
}

// ── Sub-components ─────────────────────────────────────────────────────────────

function Countdown({ seconds, total, label, accent }) {
  const pct = total > 0 ? ((total - seconds) / total) * 100 : 0;
  return (
    <div className="flex flex-col items-center gap-2">
      <div
        className={`text-6xl font-black tabular-nums tracking-tighter ${accent}`}
        style={{ fontVariantNumeric: 'tabular-nums' }}
      >
        {formatTime(seconds)}
      </div>
      <p className={`text-xs font-bold uppercase tracking-widest ${accent}`}>{label}</p>
      <div className="w-48 h-1.5 bg-slate-200 rounded-full overflow-hidden mt-1">
        <div
          className={`h-full rounded-full bg-gradient-to-r ${
            accent.includes('amber') ? 'from-amber-500 to-orange-400' :
            accent.includes('rose') || accent.includes('red') ? 'from-rose-500 to-red-500' :
                                       'from-zinc-700 to-zinc-900'
          } transition-all duration-1000`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

function PermissionDeniedCard({ onRetry }) {
  return (
    <div className="flex flex-col items-center gap-5 py-10 px-6 text-center">
      <div className="w-16 h-16 rounded-2xl bg-rose-50 border border-rose-200 flex items-center justify-center">
        <VideoOff className="w-8 h-8 text-rose-600" />
      </div>
      <div>
        <h3 className="text-lg font-black text-[#141418] mb-1">Camera Access Required</h3>
        <p className="text-sm text-slate-500 max-w-sm">
          Please allow camera and microphone access in your browser settings, then try again.
        </p>
      </div>
      <button
        onClick={onRetry}
        className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white font-bold text-sm transition-colors shadow-sm"
      >
        <RefreshCcw className="w-4 h-4" /> Retry Permissions
      </button>
    </div>
  );
}

function difficultyBadgeClasses(diff) {
  const d = String(diff || 'medium').toLowerCase();
  if (d === 'easy') return 'bg-emerald-50 text-emerald-700 border-emerald-200';
  if (d === 'hard') return 'bg-rose-50 text-rose-700 border-rose-200';
  return 'bg-amber-50 text-amber-700 border-amber-200';
}

function titleCaseWord(str) {
  const s = String(str || '').trim();
  if (!s) return '';
  return s.charAt(0).toUpperCase() + s.slice(1).toLowerCase();
}

function QuestionCard({ question, index, total }) {
  const qType = titleCaseWord(question?.question_type || 'technical');
  const qDiff = titleCaseWord(question?.difficulty || 'medium');
  return (
    <div className="relative p-6 rounded-2xl border border-slate-200/80 bg-white shadow-sm">
      <div className="flex flex-wrap items-center gap-2 mb-3">
        <span className="text-[10px] font-bold text-[#A65328] uppercase tracking-[0.15em] bg-[#FDE4D3] px-2.5 py-0.5 rounded-full border border-[#F9CCA9]">
          Q{index + 1} / {total}
        </span>
        <span className="text-[10px] font-bold px-2.5 py-0.5 rounded-full border bg-slate-100 text-slate-700 border-slate-200 uppercase tracking-wider">
          {qType}
        </span>
        <span className={`text-[10px] font-bold px-2.5 py-0.5 rounded-full border uppercase tracking-wider ${difficultyBadgeClasses(question?.difficulty)}`}>
          {qDiff}
        </span>
      </div>
      <p className="text-[#141418] font-bold text-base leading-relaxed">
        {question.question_text}
      </p>
    </div>
  );
}

function ResultCard({ evaluation, questionText, questionType, difficulty, index, acoustics }) {
  const score = evaluation?.weighted_score ?? 0;
  const [expanded, setExpanded] = useState(false);

  return (
    <div className="rounded-2xl border border-slate-200/80 bg-white shadow-sm overflow-hidden">
      {/* Header row */}
      <button
        className="w-full flex items-center gap-4 p-5 text-left hover:bg-slate-50/70 transition-colors"
        onClick={() => setExpanded(v => !v)}
      >
        <div className="shrink-0 w-10 h-10 rounded-xl bg-slate-100 border border-slate-200 flex items-center justify-center">
          <span className="text-xs font-black text-slate-700">Q{index + 1}</span>
        </div>
        <div className="flex-1 min-w-0">
          <div className="flex flex-wrap items-center gap-1.5 mb-1">
            <p className="text-sm text-[#141418] font-semibold truncate pr-2 max-w-full">{questionText}</p>
            {questionType && (
              <span className="shrink-0 text-[10px] font-bold px-2 py-0.5 rounded-full border bg-slate-100 text-slate-600 border-slate-200 uppercase tracking-wider">
                {titleCaseWord(questionType)}
              </span>
            )}
            {difficulty && (
              <span className={`shrink-0 text-[10px] font-bold px-2 py-0.5 rounded-full border uppercase tracking-wider ${difficultyBadgeClasses(difficulty)}`}>
                {titleCaseWord(difficulty)}
              </span>
            )}
          </div>
          <div className="mt-1.5 h-1.5 bg-slate-100 rounded-full overflow-hidden w-full">
            <div
              className={`h-full rounded-full bg-gradient-to-r ${scoreBarColor(score)} transition-all duration-700`}
              style={{ width: `${Math.min(100, Math.max(0, score))}%` }}
            />
          </div>
        </div>
        <div className={`shrink-0 text-2xl font-black tabular-nums ${scoreColor(score)}`}>
          {score.toFixed(1)}
          <span className="text-xs text-slate-400 font-medium">/100</span>
        </div>
        <ChevronRight
          className={`shrink-0 w-4 h-4 text-slate-400 transition-transform duration-300 ${expanded ? 'rotate-90' : ''}`}
        />
      </button>

      {/* Expanded detail */}
      {expanded && (
        <div className="px-5 pb-5 space-y-4 border-t border-slate-100 pt-4">
          {/* Dimension scores */}
          <div className="grid grid-cols-2 gap-3">
            {[
              { label: 'Technical',    val: evaluation?.technical_correctness },
              { label: 'Relevance',    val: evaluation?.relevance },
              { label: 'Completeness', val: evaluation?.completeness },
              { label: 'STAR Structure', val: evaluation?.star_structure_score },
            ].map(({ label, val }) => (
              <div key={label} className="bg-slate-50/80 rounded-xl p-3 border border-slate-200/70">
                <p className="text-[10px] text-slate-500 uppercase tracking-widest font-bold mb-1">{label}</p>
                <p className={`text-lg font-black tabular-nums ${scoreColor(val ?? 0)}`}>
                  {(val ?? 0).toFixed(1)}<span className="text-xs text-slate-400 font-medium">/100</span>
                </p>
              </div>
            ))}
          </div>

          {/* AI Feedback */}
          {evaluation?.feedback && (
            <div className="bg-[#FAF8FD] border border-slate-200/80 rounded-xl p-4">
              <p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest mb-2">AI Feedback</p>
              <p className="text-sm text-slate-700 leading-relaxed">{evaluation.feedback}</p>
            </div>
          )}

          {/* Strengths / Improvements */}
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
            {evaluation?.strengths?.length > 0 && (
              <div>
                <p className="text-[10px] font-bold text-emerald-700 uppercase tracking-widest mb-2">Strengths</p>
                <ul className="space-y-1">
                  {evaluation.strengths.slice(0, 3).map((s, i) => (
                    <li key={i} className="text-xs text-slate-600 flex items-start gap-1.5">
                      <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 mt-0.5 shrink-0" />{s}
                    </li>
                  ))}
                </ul>
              </div>
            )}
            {evaluation?.improvements?.length > 0 && (
              <div>
                <p className="text-[10px] font-bold text-amber-700 uppercase tracking-widest mb-2">To Improve</p>
                <ul className="space-y-1">
                  {evaluation.improvements.slice(0, 3).map((s, i) => (
                    <li key={i} className="text-xs text-slate-600 flex items-start gap-1.5">
                      <TrendingUp className="w-3.5 h-3.5 text-amber-600 mt-0.5 shrink-0" />{s}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </div>

          {/* Acoustic snapshot */}
          {acoustics && Object.keys(acoustics).length > 0 && (
            <div className="border-t border-slate-100 pt-3">
              <p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest mb-2">Acoustic Metrics</p>
              <div className="flex flex-wrap gap-2">
                {acoustics.wpm != null && (
                  <span className="text-[10px] bg-slate-100 border border-slate-200 rounded-lg px-2 py-1 text-slate-600 font-mono">
                    {acoustics.wpm} WPM
                  </span>
                )}
                {acoustics.pause_count != null && (
                  <span className="text-[10px] bg-slate-100 border border-slate-200 rounded-lg px-2 py-1 text-slate-600 font-mono">
                    {acoustics.pause_count} pauses
                  </span>
                )}
                {acoustics.filler_word_density != null && (
                  <span className="text-[10px] bg-slate-100 border border-slate-200 rounded-lg px-2 py-1 text-slate-600 font-mono">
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

// ── Main Component ─────────────────────────────────────────────────────────────
export default function VideoInterview({
  targetRole = 'Software Engineer',
  resumeSkills = [],
  userId = 'default_user',
  onBack,
}) {
  // ── State ──────────────────────────────────────────────────────────────────
  const [phase, setPhase]                       = useState(PHASE.SETUP);
  const [selectedDifficulty, setSelectedDifficulty] = useState('medium');
  const [questions, setQuestions]               = useState([]);
  const [currentQ, setCurrentQ]                 = useState(0);
  const [timer, setTimer]                       = useState(0);
  const [blobs, setBlobs]                       = useState([]);
  const [isFetching, setIsFetching]             = useState(false);
  const [setupError, setSetupError]             = useState('');   // shown inline on Setup screen
  const [permError, setPermError]               = useState(false);
  const [fetchError, setFetchError]             = useState('');
  const [submitError, setSubmitError]           = useState('');
  const [results, setResults]                   = useState(null);
  const [isMuted, setIsMuted]                   = useState(false);
  const [isCamOff, setIsCamOff]                 = useState(false);

  // ── Refs ───────────────────────────────────────────────────────────────────
  const videoRef           = useRef(null);    // live preview <video>
  const streamRef          = useRef(null);    // MediaStream
  const recorderRef        = useRef(null);    // MediaRecorder
  const chunksRef          = useRef([]);      // recorded data chunks
  const timerRef           = useRef(null);    // setInterval handle
  const transitionTimerRef = useRef(null);    // between-question timeout handle

  // ── Cleanup helpers ────────────────────────────────────────────────────────
  const stopTimer = useCallback(() => {
    if (timerRef.current) {
      clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const stopStream = useCallback(() => {
    streamRef.current?.getTracks().forEach(t => t.stop());
    streamRef.current = null;
    if (videoRef.current) {
      videoRef.current.srcObject = null;
    }
  }, []);

  const cleanupSession = useCallback(() => {
    stopTimer();
    if (transitionTimerRef.current) {
      clearTimeout(transitionTimerRef.current);
      transitionTimerRef.current = null;
    }
    if (recorderRef.current) {
      recorderRef.current.onstop = null;
      recorderRef.current.ondataavailable = null;
      if (recorderRef.current.state === 'recording') {
        recorderRef.current.stop();
      }
      recorderRef.current = null;
    }
    stopStream();
  }, [stopTimer, stopStream]);

  const handleBackToDashboard = useCallback(() => {
    cleanupSession();
    onBack?.();
  }, [cleanupSession, onBack]);

  // ── On unmount — release camera, recorder, and timers ──────────────────────
  useEffect(() => {
    return () => {
      cleanupSession();
    };
  }, [cleanupSession]);

  const normalizedSkills = useMemo(
    () =>
      Array.from(
        new Set(
          (Array.isArray(resumeSkills) ? resumeSkills : [])
            .map(s => String(s || '').trim().toLowerCase())
            .filter(Boolean)
        )
      ).slice(0, 12),
    [resumeSkills]
  );

  // ── Step 1: request permissions + fetch questions ──────────────────────────
  const initSession = useCallback(async () => {
    setPhase(PHASE.INIT);
    setPermError(false);
    setFetchError('');
    setSetupError('');
    setIsFetching(true);
    setBlobs([]);
    setCurrentQ(0);

    // 1a. Camera + mic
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

    // 1b. Fetch questions — include difficulty param
    try {
      const url = new URL(`${API_BASE}/api/interview/questions`);
      url.searchParams.set('role', targetRole);
      url.searchParams.set('difficulty', selectedDifficulty);
      if (normalizedSkills.length > 0) {
        url.searchParams.set('skills', normalizedSkills.join(','));
      }

      const res = await apiFetch(url.toString());
      if (import.meta.env.DEV) {
        console.log('[VideoInterview] GET questions response:', res.status, res.statusText);
      }

      if (!res.ok) throw new Error(`HTTP ${res.status} — ${res.statusText}`);

      const data = await res.json();
      if (import.meta.env.DEV) {
        console.log('[VideoInterview] Raw questions payload:', data);
      }

      const qs = data?.questions ?? [];

      if (!qs || qs.length === 0) {
        // Surface a friendly error on the Setup screen — don't go to ERROR phase.
        setSetupError('Error: Database returned 0 questions for this role. Please run the seeder or try a different role/difficulty.');
        setPhase(PHASE.SETUP);
        stopStream();
        setIsFetching(false);
        return;
      }

      if (qs.length !== 5) {
        setSetupError(`Expected 5 interview questions, but received ${qs.length}. Please retry.`);
        setPhase(PHASE.SETUP);
        stopStream();
        setIsFetching(false);
        return;
      }

      if (import.meta.env.DEV) {
        console.log(`[VideoInterview] Loaded ${qs.length} questions for role="${targetRole}" difficulty="${selectedDifficulty}"`);
      }
      setQuestions(qs);
      setIsFetching(false);
      startPrep(0);
    } catch (err) {
      console.error('[VideoInterview] Fetch error:', err);
      const msg = err?.message ?? 'Failed to fetch questions.';
      setSetupError(`Error: ${msg}`);
      setFetchError(msg);
      setPhase(PHASE.SETUP);
      stopStream();
      setIsFetching(false);
    }
  }, [targetRole, selectedDifficulty, normalizedSkills, stopStream]);

  // Only auto-init after the SETUP phase is committed — NOT on first mount.
  // initSession is called explicitly by the "Start Interview" button.

  // ── Attach stream to video element whenever phase changes ─────────────────
  useEffect(() => {
    if (videoRef.current && streamRef.current && videoRef.current.srcObject !== streamRef.current) {
      videoRef.current.srcObject = streamRef.current;
    }
  }, [phase]);

  // ── Phase transitions ──────────────────────────────────────────────────────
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
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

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
      // move to next question or submit — use questions.length, not hardcoded 5
      setQuestions(currentQs => {
        const totalQs = currentQs.length;
        const nextQ = qIndex + 1;
        if (nextQ < totalQs) {
          setPhase(PHASE.TRANSITION);
          transitionTimerRef.current = setTimeout(() => {
            transitionTimerRef.current = null;
            startPrep(nextQ);
          }, 1200);
        } else {
          setPhase(PHASE.SUBMITTING);
        }
        return currentQs; // no change to questions array
      });
    };

    recorder.start(250); // collect chunks every 250 ms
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
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const stopRecording = useCallback(() => {
    stopTimer();
    if (recorderRef.current?.state === 'recording') {
      recorderRef.current.stop();
    }
  }, [stopTimer]);

  // ── Watch blobs to trigger submission once all questions are recorded ─────
  useEffect(() => {
    const totalQs = questions.length;
    if (
      phase === PHASE.SUBMITTING &&
      totalQs > 0 &&
      blobs.filter(Boolean).length === totalQs
    ) {
      submitInterview(blobs, questions);
    }
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase, blobs, questions]);

  const submitInterview = async (recordedBlobs, qs) => {
    setSubmitError('');
    const form = new FormData();

    // question_ids as JSON string
    form.append('question_ids', JSON.stringify(qs.map(q => q.id)));
    form.append('target_role', targetRole);
    form.append('difficulty', selectedDifficulty);
    form.append('user_id', userId || 'default_user');

    // video_1 … video_5  (matches backend param names exactly)
    recordedBlobs.forEach((blob, i) => {
      form.append(`video_${i + 1}`, blob, `answer_${i + 1}.webm`);
    });

    try {
      const res = await apiFetch('/api/interview/submit', {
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

  // ── Camera / mic toggles (non-critical UX) ─────────────────────────────────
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

  // ── Derived values ─────────────────────────────────────────────────────────
  const totalQuestions = questions.length || DEFAULT_QUESTION_COUNT;
  const currentQuestion = questions[currentQ];
  const progressPct = useMemo(
    () => (blobs.filter(Boolean).length / totalQuestions) * 100,
    [blobs, totalQuestions]
  );

  // ══════════════════════════════════════════════════════════════════════════
  //  RENDER
  // ══════════════════════════════════════════════════════════════════════════
  return (
    <div className="relative min-h-screen bg-[#F5F4F8] text-[#141418] overflow-hidden flex flex-col">
      {/* Subtle warm pastel background accents matching PlaceBuddy light canvas */}
      <div
        className="absolute rounded-full pointer-events-none"
        style={{
          background: 'radial-gradient(circle, #FDE4D3, transparent)',
          width: '520px', height: '520px',
          top: '-160px', left: '-120px',
          filter: 'blur(90px)', opacity: 0.65,
        }}
      />
      <div
        className="absolute rounded-full pointer-events-none"
        style={{
          background: 'radial-gradient(circle, #DEECEC, transparent)',
          width: '440px', height: '440px',
          bottom: '-80px', right: '-80px',
          filter: 'blur(90px)', opacity: 0.7,
        }}
      />

      {/* ── NAV ──────────────────────────────────────────────────────────── */}
      <nav className="relative z-10 flex items-center justify-between px-6 sm:px-8 py-4 border-b border-slate-200/80 backdrop-blur-md bg-white/80">
        <div className="flex items-center gap-3">
          {onBack && (
            <button
              type="button"
              onClick={handleBackToDashboard}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-white border border-slate-200/80 text-slate-700 hover:bg-slate-50 hover:text-slate-900 text-sm font-medium shadow-xs transition"
            >
              <ArrowLeft className="w-4 h-4" />
              <span>Back to Dashboard</span>
            </button>
          )}
          <div className="w-9 h-9 rounded-xl bg-zinc-900 flex items-center justify-center shadow-sm">
            <Video className="w-4 h-4 text-white" />
          </div>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center px-3 py-1 rounded-full bg-[#FDE4D3] border border-[#F9CCA9] text-[11px] font-bold text-[#A65328] tracking-tight">
              Module D · Behavioral Analytics
            </span>
          </div>
        </div>

        <div className="flex items-center gap-3">
          {/* Overall progress bar */}
          <div className="hidden sm:flex items-center gap-2">
            <span className="text-[11px] font-mono font-semibold text-slate-500">
              {blobs.filter(Boolean).length}/{totalQuestions} recorded
            </span>
            <div className="w-28 h-1.5 bg-slate-200 rounded-full overflow-hidden">
              <div
                className="h-full bg-zinc-900 rounded-full transition-all duration-500"
                style={{ width: `${progressPct}%` }}
              />
            </div>
          </div>
        </div>
      </nav>

      {/* ── BODY ─────────────────────────────────────────────────────────── */}
      <div className="relative z-10 flex-1 flex flex-col items-center justify-start px-4 py-8 sm:py-10 max-w-5xl mx-auto w-full gap-6">

        {/* ── PHASE: SETUP — difficulty selector ────────────────────────── */}
        {phase === PHASE.SETUP && (
          <div className="w-full max-w-xl mx-auto mt-4 sm:mt-8 bg-white rounded-3xl border border-slate-200/80 shadow-sm p-7 sm:p-9 flex flex-col gap-6 animate-fade-up">
            {/* Header */}
            <div className="text-center">
              <div className="inline-flex items-center justify-center w-14 h-14 rounded-2xl bg-[#FAF9FC] border border-slate-200/80 mb-4 shadow-sm">
                <Video className="w-7 h-7 text-[#141418]" />
              </div>
              <h2 className="text-2xl sm:text-3xl font-black text-[#141418] tracking-tight mb-2">
                Video Mock Interview
              </h2>
              <div className="flex flex-wrap items-center justify-center gap-2 mt-1">
                <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-white border border-slate-200 text-xs font-semibold text-slate-500 shadow-sm">
                  Target Role: <strong className="text-[#141418]">{targetRole}</strong>
                </span>
                {normalizedSkills.length > 0 && (
                  <span className="inline-flex items-center gap-1.5 px-3 py-1 rounded-full bg-emerald-50 border border-emerald-200 text-[11px] font-bold text-emerald-700">
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                    <span>Resume-Personalized · {normalizedSkills.length} {normalizedSkills.length === 1 ? 'skill' : 'skills'}</span>
                  </span>
                )}
              </div>
            </div>

            {/* Difficulty selector */}
            <div>
              <p className="text-[11px] font-bold text-slate-500 uppercase tracking-widest mb-3 px-1">
                Select Difficulty
              </p>
              <div className="flex flex-col gap-2.5">
                {DIFFICULTY_OPTIONS.map(opt => (
                  <button
                    key={opt.value}
                    onClick={() => setSelectedDifficulty(opt.value)}
                    className={`
                      relative w-full flex items-center gap-4 p-4 rounded-2xl border text-left
                      transition-all duration-200 focus:outline-none focus:ring-2 ${opt.ring}
                      ${selectedDifficulty === opt.value
                        ? `${opt.border} ${opt.bg} shadow-sm`
                        : 'border-slate-200 bg-slate-50/70 hover:bg-white hover:border-slate-300'
                      }
                    `}
                  >
                    {/* Selection indicator */}
                    <div className={`
                      shrink-0 w-4 h-4 rounded-full border-2 flex items-center justify-center transition-all
                      ${selectedDifficulty === opt.value
                        ? `${opt.border} bg-white`
                        : 'border-slate-300 bg-white'
                      }
                    `}>
                      {selectedDifficulty === opt.value && (
                        <div className={`w-2 h-2 rounded-full ${opt.dot}`} />
                      )}
                    </div>

                    <div className="flex-1 min-w-0">
                      <div className="flex items-center gap-2 mb-0.5">
                        <span className={`text-sm font-black ${selectedDifficulty === opt.value ? opt.accent : 'text-[#141418]'}`}>
                          {opt.label}
                        </span>
                      </div>
                      <p className="text-xs text-slate-500">{opt.description}</p>
                    </div>

                    {/* Multiplier badge */}
                    <span className={`shrink-0 text-[11px] font-bold px-2.5 py-0.5 rounded-full border ${
                      selectedDifficulty === opt.value ? opt.badge : 'bg-white text-slate-500 border-slate-200'
                    }`}>
                      {opt.value === 'easy' ? '0.85×' : opt.value === 'hard' ? '1.15×' : '1.00×'}
                    </span>
                  </button>
                ))}
              </div>
            </div>

            {/* Info callout */}
            <div className="flex items-start gap-3 bg-[#FAF9FC] border border-slate-200/80 rounded-2xl px-4 py-3.5">
              <span className="text-slate-500 text-sm mt-0.5 font-bold">ℹ</span>
              <p className="text-xs text-slate-500 leading-relaxed">
                You will answer <strong className="text-[#141418]">5 questions</strong> with
                <strong className="text-[#141418]"> 30 seconds</strong> to prepare and
                <strong className="text-[#141418]"> 2 minutes</strong> to record each answer.
                Your final score is adjusted by the difficulty multiplier.
              </p>
            </div>

            {/* Inline error — shown if fetch failed without leaving Setup screen */}
            {setupError && (
              <div className="flex items-start gap-3 bg-[#FFF2EB] border border-[#F9CCA9] rounded-2xl px-4 py-3">
                <AlertCircle className="w-4 h-4 text-rose-600 mt-0.5 shrink-0" />
                <p className="text-xs font-semibold text-rose-700 leading-relaxed break-words">{setupError}</p>
              </div>
            )}

            {/* CTA */}
            <button
              onClick={initSession}
              disabled={isFetching}
              className="w-full flex items-center justify-center gap-2 py-3.5 px-6 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white font-bold text-sm shadow-sm transition-all duration-200 active:scale-[0.99] disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {isFetching ? (
                <>
                  <Loader2 className="w-4 h-4 animate-spin" />
                  Loading…
                </>
              ) : (
                <>
                  <CircleDot className="w-4 h-4" />
                  Start Interview — {DIFFICULTY_OPTIONS.find(o => o.value === selectedDifficulty)?.label}
                  <ChevronRight className="w-4 h-4" />
                </>
              )}
            </button>
          </div>
        )}

        {/* ── PHASE: INIT (loading) ──────────────────────────────────────── */}
        {phase === PHASE.INIT && (
          <div className="w-full max-w-md mx-auto mt-16 bg-white rounded-3xl border border-slate-200/80 shadow-sm p-10 flex flex-col items-center gap-4 text-center">
            <div className="w-14 h-14 rounded-2xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center">
              <Loader2 className="w-7 h-7 text-zinc-900 animate-spin" />
            </div>
            <p className="text-base font-black text-[#141418]">Setting up interview session…</p>
            <p className="text-xs font-mono text-slate-500">Requesting camera · Fetching questions</p>
          </div>
        )}

        {/* ── PHASE: ERROR ──────────────────────────────────────────────── */}
        {phase === PHASE.ERROR && (
          <div className="w-full max-w-lg mx-auto mt-12 p-7 rounded-3xl border border-rose-200 bg-white shadow-sm">
            {permError ? (
              <PermissionDeniedCard onRetry={initSession} />
            ) : (
              <div className="flex flex-col items-center gap-4 text-center">
                <div className="w-14 h-14 rounded-2xl bg-rose-50 border border-rose-200 flex items-center justify-center">
                  <AlertCircle className="w-7 h-7 text-rose-600" />
                </div>
                <div>
                  <h3 className="text-base font-black text-[#141418] mb-1">Session Error</h3>
                  <p className="text-sm text-slate-500 font-mono break-all">
                    {fetchError || submitError || 'Unknown error. Please try again.'}
                  </p>
                </div>
                <button
                  onClick={() => { stopStream(); setPhase(PHASE.SETUP); setResults(null); setBlobs([]); }}
                  className="flex items-center gap-2 px-5 py-2.5 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white font-bold text-sm transition-colors shadow-sm"
                >
                  <RefreshCcw className="w-4 h-4" /> Try Again
                </button>
              </div>
            )}
          </div>
        )}

        {/* ── PHASE: PREP / RECORDING / TRANSITION ──────────────────────── */}
        {[PHASE.PREP, PHASE.RECORDING, PHASE.TRANSITION].includes(phase) && currentQuestion && (
          <div className="w-full flex flex-col lg:flex-row gap-6">

            {/* Left — video preview */}
            <div className="flex flex-col gap-4 lg:w-1/2">
              {/* Camera preview card */}
              <div className="bg-white p-3 rounded-3xl border border-slate-200/80 shadow-sm">
                <div className="relative rounded-2xl overflow-hidden bg-zinc-950 aspect-video">
                  <video
                    ref={videoRef}
                    autoPlay
                    muted
                    playsInline
                    className={`w-full h-full object-cover transition-opacity duration-300 ${isCamOff ? 'opacity-0' : 'opacity-100'}`}
                  />
                  {isCamOff && (
                    <div className="absolute inset-0 flex items-center justify-center bg-zinc-900">
                      <VideoOff className="w-10 h-10 text-zinc-500" />
                    </div>
                  )}

                  {/* Recording dot */}
                  {phase === PHASE.RECORDING && (
                    <div className="absolute top-3 left-3 flex items-center gap-1.5 bg-zinc-900/85 border border-white/15 backdrop-blur-sm rounded-full px-3 py-1 shadow-sm">
                      <span className="w-2 h-2 rounded-full bg-rose-500 animate-pulse" />
                      <span className="text-[10px] font-bold text-white uppercase tracking-widest">REC</span>
                    </div>
                  )}

                  {/* Phase badge */}
                  {phase === PHASE.PREP && (
                    <div className="absolute top-3 right-3 flex items-center gap-1.5 bg-white/95 border border-amber-200 backdrop-blur-sm rounded-full px-3 py-1 shadow-sm">
                      <Clock className="w-3 h-3 text-amber-700" />
                      <span className="text-[10px] font-bold text-amber-800 uppercase tracking-widest">Prep</span>
                    </div>
                  )}

                  {/* Transition overlay */}
                  {phase === PHASE.TRANSITION && (
                    <div className="absolute inset-0 flex items-center justify-center bg-white/90 backdrop-blur-sm">
                      <div className="text-center">
                        <CheckCircle2 className="w-10 h-10 text-emerald-600 mx-auto mb-2" />
                        <p className="text-sm font-black text-[#141418]">Answer saved!</p>
                        <p className="text-xs text-slate-500 mt-1">Loading next question…</p>
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {/* Media controls */}
              <div className="flex items-center justify-center gap-3">
                <button
                  onClick={toggleMute}
                  className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl border text-xs font-bold transition-colors shadow-sm ${
                    isMuted
                      ? 'bg-rose-50 border-rose-200 text-rose-700'
                      : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  {isMuted ? <MicOff className="w-3.5 h-3.5" /> : <Mic className="w-3.5 h-3.5" />}
                  {isMuted ? 'Unmute' : 'Mute'}
                </button>
                <button
                  onClick={toggleCam}
                  className={`flex items-center gap-1.5 px-3.5 py-2 rounded-xl border text-xs font-bold transition-colors shadow-sm ${
                    isCamOff
                      ? 'bg-rose-50 border-rose-200 text-rose-700'
                      : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-50'
                  }`}
                >
                  {isCamOff ? <VideoOff className="w-3.5 h-3.5" /> : <Video className="w-3.5 h-3.5" />}
                  {isCamOff ? 'Show Cam' : 'Hide Cam'}
                </button>
              </div>
            </div>

            {/* Right — question + controls */}
            <div className="flex flex-col gap-5 lg:w-1/2 justify-center">

              {/* Question */}
              <QuestionCard
                question={currentQuestion}
                index={currentQ}
                total={totalQuestions}
              />

              {/* Timer */}
              <div className="flex flex-col items-center py-6 px-4 rounded-2xl bg-white border border-slate-200/80 shadow-sm">
                {phase === PHASE.PREP && (
                  <Countdown
                    seconds={timer}
                    total={PREP_SECONDS}
                    label="Think before you answer"
                    accent="text-amber-700"
                  />
                )}
                {phase === PHASE.RECORDING && (
                  <Countdown
                    seconds={timer}
                    total={RECORD_SECONDS}
                    label="Recording — speak clearly"
                    accent="text-rose-600"
                  />
                )}
                {phase === PHASE.TRANSITION && (
                  <div className="flex flex-col items-center gap-2">
                    <Loader2 className="w-8 h-8 text-zinc-900 animate-spin" />
                    <p className="text-sm font-bold text-[#141418]">
                      {currentQ + 1 < totalQuestions
                        ? `Preparing question ${currentQ + 2}…`
                        : 'All answers recorded!'}
                    </p>
                  </div>
                )}
              </div>

              {/* CTA: skip prep / stop recording */}
              <div className="flex flex-col gap-3">
                {phase === PHASE.PREP && (
                  <button
                    onClick={() => {
                      stopTimer();
                      startRecording(currentQ);
                    }}
                    className="w-full flex items-center justify-center gap-2 py-3.5 px-6 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white font-bold text-sm transition-colors shadow-sm"
                  >
                    <CircleDot className="w-4 h-4" />
                    Start Recording Now
                  </button>
                )}
                {phase === PHASE.RECORDING && (
                  <button
                    onClick={stopRecording}
                    className="w-full flex items-center justify-center gap-2 py-3.5 px-6 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white font-bold text-sm transition-colors shadow-sm"
                  >
                    <Square className="w-4 h-4 text-rose-400 fill-rose-400" />
                    Done Answering
                  </button>
                )}
              </div>

              {/* Question pip progress */}
              <div className="flex items-center justify-center gap-2">
                {Array.from({ length: totalQuestions }).map((_, i) => (
                  <div
                    key={i}
                    className={`h-1.5 rounded-full transition-all duration-500 ${
                      i < blobs.filter(Boolean).length
                        ? 'bg-emerald-600 w-6'
                        : i === currentQ
                        ? 'bg-zinc-900 w-8'
                        : 'bg-slate-200 w-4'
                    }`}
                  />
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ── PHASE: SUBMITTING ──────────────────────────────────────────── */}
        {phase === PHASE.SUBMITTING && (
          <div className="w-full max-w-md mx-auto mt-16 bg-white rounded-3xl border border-slate-200/80 shadow-sm p-10 flex flex-col items-center gap-5 text-center">
            <div className="w-16 h-16 rounded-2xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center">
              <Loader2 className="w-8 h-8 text-zinc-900 animate-spin" />
            </div>
            <div>
              <h3 className="text-lg font-black text-[#141418] mb-1">Analysing your interview…</h3>
              <p className="text-sm text-slate-500">
                Transcribing audio · Evaluating with AI · Computing your score
              </p>
              <p className="text-xs font-mono text-slate-400 mt-2">This may take 20–60 seconds</p>
            </div>
            <div className="w-64 h-1.5 bg-slate-100 rounded-full overflow-hidden">
              <div className="h-full bg-zinc-900 rounded-full animate-pulse" style={{ width: '60%' }} />
            </div>
          </div>
        )}

        {/* ── PHASE: RESULTS ────────────────────────────────────────────── */}
        {phase === PHASE.RESULTS && results && (
          <div className="w-full flex flex-col gap-6 pb-10 animate-fade-up">

            {/* Score hero */}
            <div className="relative p-8 rounded-3xl border border-slate-200/80 bg-white shadow-sm text-center overflow-hidden">
              <div
                className="absolute inset-0 opacity-10 pointer-events-none"
                style={{
                  background: `radial-gradient(ellipse at center, ${
                    results.composite_score >= 75 ? '#10b981' :
                    results.composite_score >= 50  ? '#f59e0b' : '#ef4444'
                  }, transparent 70%)`,
                }}
              />
              <div className="relative z-10">
                <span className="text-[11px] font-bold text-slate-500 uppercase tracking-[0.2em] block mb-3">
                  Composite Interview Score
                </span>
                <div className={`text-7xl sm:text-8xl font-black tabular-nums leading-none mb-2 ${scoreColor(results.composite_score)}`}>
                  {results.composite_score?.toFixed(1)}
                </div>
                <p className="text-slate-500 text-sm font-mono">out of 100.0 · adjusted score</p>

                {/* Difficulty & multiplier callout */}
                {results.difficulty_multiplier != null && results.difficulty_multiplier !== 1.0 && (
                  <div className="mt-3 inline-flex items-center gap-2 text-[11px] font-mono text-slate-600">
                    <span className="bg-slate-50 border border-slate-200 rounded-lg px-2.5 py-1">
                      Raw: {results.raw_composite_score?.toFixed(1)}
                    </span>
                    <span className="text-slate-400">×</span>
                    <span className={`px-2.5 py-1 rounded-lg border font-bold ${
                      results.difficulty === 'hard'
                        ? 'bg-rose-50 border-rose-200 text-rose-700'
                        : 'bg-emerald-50 border-emerald-200 text-emerald-700'
                    }`}>
                      {results.difficulty_multiplier?.toFixed(2)}× {results.difficulty}
                    </span>
                    <span className="text-slate-400">=</span>
                    <span className={`px-2.5 py-1 rounded-lg border font-bold ${scoreColor(results.composite_score)} bg-slate-50 border-slate-200`}>
                      {results.composite_score?.toFixed(1)}
                    </span>
                  </div>
                )}
                <div className={`mt-5 inline-flex items-center gap-2 px-4 py-1.5 rounded-full border text-xs font-bold ${
                  results.composite_score >= 75
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-700'
                    : results.composite_score >= 50
                    ? 'bg-amber-50 border-amber-200 text-amber-700'
                    : 'bg-rose-50 border-rose-200 text-rose-700'
                }`}>
                  {results.composite_score >= 75 ? '🎯 Strong Performance' :
                   results.composite_score >= 50  ? '📈 Good — Keep Practicing' :
                                                    '🔁 Needs Work'}
                </div>
              </div>
            </div>

            {/* Per-question breakdown */}
            <div>
              <h3 className="text-xs font-bold text-slate-500 uppercase tracking-widest mb-3 px-1">
                Question-by-Question Breakdown
              </h3>
              <div className="space-y-3">
                {results.evaluations?.map((ev, i) => (
                  <ResultCard
                    key={i}
                    index={i}
                    evaluation={ev}
                    questionText={results.questions?.[i]?.question_text ?? `Question ${i + 1}`}
                    questionType={results.questions?.[i]?.question_type}
                    difficulty={results.questions?.[i]?.difficulty}
                    acoustics={results.acoustic_metrics?.[i]}
                  />
                ))}
              </div>
            </div>

            {/* Actions */}
            <div className="flex flex-col sm:flex-row gap-3 pt-2">
              <button
                onClick={() => { stopStream(); setPhase(PHASE.SETUP); setResults(null); setBlobs([]); }}
                className="flex-1 flex items-center justify-center gap-2 py-3.5 px-6 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white font-bold text-sm transition-colors shadow-sm"
              >
                <RefreshCcw className="w-4 h-4" /> Retake Interview
              </button>
              <button
                onClick={handleBackToDashboard}
                className="flex-1 flex items-center justify-center gap-2 py-3.5 px-6 rounded-xl bg-white hover:bg-slate-50 border border-slate-200 text-[#141418] font-bold text-sm transition-colors shadow-sm"
              >
                <ArrowLeft className="w-4 h-4" />
                Back to Dashboard
              </button>
            </div>

            {/* result_id reference */}
            {results.result_id && (
              <p className="text-center text-[10px] font-mono text-slate-400">
                Session saved · result_id: {results.result_id}
              </p>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
