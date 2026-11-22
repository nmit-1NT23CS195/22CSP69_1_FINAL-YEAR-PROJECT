import React, { useEffect, useRef } from "react";
import {
  Trophy, CheckCircle2, XCircle, ArrowRight, RotateCcw,
  ArrowLeft, Target, TrendingUp, Zap, Star, BookOpen, Sparkles
} from "lucide-react";

function ScoreRing({ score, size = 130 }) {
  const canvasRef = useRef(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr;
    canvas.height = size * dpr;
    ctx.scale(dpr, dpr);

    const cx = size / 2, cy = size / 2, r = size * 0.38;
    const startAngle = -Math.PI / 2;
    const endAngle = startAngle + (score / 100) * Math.PI * 2;

    // Track
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.strokeStyle = "rgba(36, 36, 36, 0.08)";
    ctx.lineWidth = 8;
    ctx.stroke();

    // Arc color
    const color = score >= 70 ? "#2E5A44" : score >= 50 ? "#A36F16" : "#942B2B";

    // Fill arc
    ctx.beginPath();
    ctx.arc(cx, cy, r, startAngle, endAngle);
    ctx.strokeStyle = color;
    ctx.lineWidth = 8;
    ctx.lineCap = "round";
    ctx.stroke();
  }, [score, size]);

  return (
    <div className="relative inline-flex items-center justify-center" style={{ width: size, height: size }}>
      <canvas ref={canvasRef} style={{ width: size, height: size }} />
      <div className="absolute inset-0 flex flex-col items-center justify-center">
        <span className="text-3xl font-black text-charcoal tabular-nums leading-none">
          {Math.round(score)}
        </span>
        <span className="text-[10px] font-bold text-charcoal-muted mt-0.5 tracking-wider">/ 100</span>
      </div>
    </div>
  );
}

function StatPill({ icon: Icon, label, value, bg = "bg-[#FAF8FD]" }) {
  return (
    <div className={`flex flex-col items-center p-3.5 rounded-2xl border border-[#242424]/8 ${bg}`}>
      <Icon className="w-4 h-4 mb-1.5 text-charcoal-muted" />
      <span className="text-xl font-black text-charcoal tabular-nums">{value}</span>
      <span className="text-[10px] font-bold text-charcoal-muted uppercase tracking-wider mt-0.5">{label}</span>
    </div>
  );
}

export default function QuizResult({ result, onStartNew, onBackToDashboard }) {
  if (!result) return null;

  const { quizScore, correct, total, questions, improvementTip } = result;
  const prsScore = Math.round(quizScore);

  const grade = prsScore >= 90
    ? { label: "Elite", emoji: "🏆", bg: "bg-[#F8E9C8] border-[#EED9AC] text-charcoal" }
    : prsScore >= 70
      ? { label: "Proficient", emoji: "⚡", bg: "bg-[#DEECEC] border-[#C3DFDF] text-teal-deep" }
      : prsScore >= 50
        ? { label: "Developing", emoji: "📈", bg: "bg-[#FAF8FD] border-[#242424]/10 text-charcoal" }
        : { label: "Needs Focus", emoji: "🔧", bg: "bg-[#FDE4D3] border-[#F9CCA9] text-peach-dark" };

  return (
    <div className="max-w-2xl mx-auto animate-fade-up">

      {/* Main Results Card */}
      <div className="bg-white rounded-[2rem] p-8 border border-[#242424]/8 shadow-soft-lg mb-5">
        <div className="flex flex-col md:flex-row items-center gap-7">
          {/* Score Ring */}
          <div className="shrink-0 flex flex-col items-center">
            <ScoreRing score={prsScore} size={130} />
            <div className={`mt-2.5 px-3.5 py-1 rounded-full border text-xs font-black ${grade.bg}`}>
              {grade.emoji} {grade.label}
            </div>
          </div>

          {/* Info Details */}
          <div className="flex-1 text-center md:text-left">
            <div className="flex items-center gap-2 mb-1 justify-center md:justify-start">
              <Trophy className="w-4 h-4 text-cream-deep" />
              <span className="text-[10px] font-bold text-charcoal-muted uppercase tracking-widest">Assessment Completed</span>
            </div>
            <h1 className="text-3xl font-black text-charcoal tracking-tight mb-1">
              Diagnostic Analysis
            </h1>
            <p className="text-charcoal-muted text-xs mb-4">Module Calibrated · Placement Readiness Profile</p>

            {/* Stat Pills */}
            <div className="grid grid-cols-3 gap-2.5">
              <StatPill icon={CheckCircle2} label="Correct" value={correct} bg="bg-[#EAF4EE]" />
              <StatPill icon={XCircle} label="Missed" value={total - correct} bg="bg-[#FFF2EB]" />
              <StatPill icon={Target} label="Score" value={`${prsScore}%`} bg="bg-[#FAF8FD]" />
            </div>
          </div>
        </div>
      </div>

      {/* PRS Updated Banner */}
      <div className="rounded-2xl p-4 mb-4 border border-[#C3DFDF] bg-[#DEECEC]/60 flex items-center gap-3.5 shadow-soft-sm">
        <div className="w-9 h-9 rounded-xl bg-white border border-[#C3DFDF] flex items-center justify-center shrink-0 shadow-soft-sm">
          <Zap className="w-5 h-5 text-teal-deep fill-teal-deep" />
        </div>
        <div className="flex-1 min-w-0">
          <p className="text-[11px] font-bold text-teal-deep uppercase tracking-widest mb-0.5">PRS Metric Synced</p>
          <p className="text-xs text-charcoal font-medium">
            Your Q10 assessment score (<span className="font-bold">{prsScore}/100</span>) is now active in your dashboard.
          </p>
        </div>
      </div>

      {/* Improvement Tip */}
      {improvementTip && (
        <div className="rounded-2xl p-4 mb-5 border border-[#EED9AC] bg-[#F8E9C8]/70 flex items-start gap-3 shadow-soft-sm">
          <BookOpen className="w-4 h-4 text-charcoal shrink-0 mt-0.5" />
          <div>
            <p className="text-[10px] font-bold text-charcoal uppercase tracking-widest mb-1">Engine Feedback</p>
            <p className="text-xs text-charcoal leading-relaxed font-medium">{improvementTip}</p>
          </div>
        </div>
      )}

      {/* Question Review Card */}
      <div className="bg-white rounded-3xl border border-[#242424]/8 shadow-soft overflow-hidden mb-6">
        <div className="px-6 py-4 border-b border-[#242424]/6 flex items-center gap-2 bg-[#FAF8FD]">
          <TrendingUp className="w-4 h-4 text-charcoal" />
          <span className="text-xs font-extrabold text-charcoal uppercase tracking-wider">Detailed Question Review</span>
        </div>

        <div className="max-h-[420px] overflow-y-auto divide-y divide-[#242424]/6">
          {questions.map((q, index) => (
            <div key={index} className="p-5 hover:bg-[#FAF8FD] transition-colors">
              <div className="flex items-start justify-between gap-3 mb-2.5">
                <div className="flex items-start gap-2.5">
                  <div className={`w-6 h-6 rounded-lg shrink-0 flex items-center justify-center text-[10px] font-black mt-0.5 ${
                    q.isCorrect ? 'bg-[#EAF4EE] text-emerald-800 border border-[#B2D8C0]' : 'bg-[#FFF2EB] text-peach-dark border border-[#F9CCA9]'
                  }`}>
                    {index + 1}
                  </div>
                  <p className="font-bold text-charcoal text-sm leading-snug">{q.question}</p>
                </div>
                <span className="shrink-0">
                  {q.isCorrect ? (
                    <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                  ) : (
                    <XCircle className="w-4 h-4 text-red-500" />
                  )}
                </span>
              </div>

              <div className="ml-8 space-y-1">
                <div className="flex items-center gap-2 text-xs font-mono">
                  <span className="text-charcoal-muted">Your answer:</span>
                  <span className={q.isCorrect ? 'text-emerald-700 font-bold' : 'text-peach-dark font-bold'}>{q.userAnswer}</span>
                </div>
                {!q.isCorrect && (
                  <div className="flex items-center gap-2 text-xs font-mono">
                    <span className="text-charcoal-muted">Correct answer:</span>
                    <span className="text-emerald-700 font-bold">{q.answer}</span>
                  </div>
                )}
                <div className="mt-2 p-3 rounded-xl bg-[#FAF8FD] border border-[#242424]/6 text-xs text-charcoal-muted leading-relaxed font-sans">
                  <span className="font-bold text-charcoal mr-1">Explanation:</span>
                  {q.explanation}
                </div>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Action Buttons */}
      <div className="flex flex-col sm:flex-row gap-3">
        <button
          onClick={onStartNew}
          className="flex-1 flex items-center justify-center gap-2 bg-charcoal hover:bg-black text-white font-bold py-3.5 px-6 rounded-2xl transition-all shadow-button hover:shadow-button-hover active:scale-[0.99] text-xs"
        >
          <RotateCcw className="w-4 h-4" />
          Retake Assessment
        </button>
        {onBackToDashboard && (
          <button
            onClick={onBackToDashboard}
            className="flex-1 flex items-center justify-center gap-2 border border-[#242424]/10 bg-white hover:bg-[#FAF8FD] text-charcoal font-bold py-3.5 px-6 rounded-2xl transition-all shadow-soft-sm text-xs"
          >
            <ArrowLeft className="w-4 h-4" />
            Return to Dashboard
          </button>
        )}
      </div>

    </div>
  );
}
