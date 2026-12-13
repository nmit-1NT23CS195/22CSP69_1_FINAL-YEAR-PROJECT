import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  Brain,
  BrainCircuit,
  CheckCircle2,
  Circle,
  FileText,
  GraduationCap,
  Info,
  Loader2,
  Lock,
  RefreshCw,
  Save,
  Sparkles,
  Target,
  TrendingUp,
  Video,
} from 'lucide-react';
import { apiFetch } from '../../config/api';
import { useApp } from '../../context/AppContext';

const SIGNAL_META = {
  cgpa:      { label: 'Academic CGPA',        icon: GraduationCap, accent: 'bg-zinc-900' },
  ats:       { label: 'ATS Resume Score',     icon: FileText,      accent: 'bg-[#236767]' },
  technical: { label: 'Technical Diagnostic', icon: BrainCircuit,  accent: 'bg-[#A36F16]' },
  aptitude:  { label: 'Aptitude & Reasoning', icon: Brain,         accent: 'bg-emerald-600' },
  interview: { label: 'Video Mock Interview', icon: Video,         accent: 'bg-[#A65328]' },
};

const PREREQUISITE_MODULES = [
  { key: 'ats',       label: 'Module A: ATS Resume',           cta: 'Upload & Score Resume' },
  { key: 'technical', label: 'Module B: Technical Diagnostic', cta: 'Take Technical MCQ' },
  { key: 'aptitude',  label: 'Module C: Aptitude & Reasoning', cta: 'Take Aptitude Test' },
];

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

const TIMEFRAMES = [
  { key: '1D', label: '1D', ms: 24 * 60 * 60 * 1000, emptyMsg: 'No snapshots recorded in the last 24 hours — switch to 1W, 1M, or ALL' },
  { key: '1W', label: '1W', ms: 7 * 24 * 60 * 60 * 1000, emptyMsg: 'No snapshots recorded in the last 7 days — switch to 1M, 1Y, or ALL' },
  { key: '1M', label: '1M', ms: 30 * 24 * 60 * 60 * 1000, emptyMsg: 'No snapshots recorded in the last 30 days — switch to 1Y or ALL' },
  { key: '1Y', label: '1Y', ms: 365 * 24 * 60 * 60 * 1000, emptyMsg: 'No snapshots recorded in the last 12 months — switch to ALL' },
  { key: 'ALL', label: 'ALL', ms: null, emptyMsg: '' },
];

function formatChartDate(iso, includeYear = false) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  const day = String(d.getDate()).padStart(2, '0');
  const mon = MONTHS[d.getMonth()];
  const yr = d.getFullYear();
  let hrs = d.getHours();
  const ampm = hrs >= 12 ? 'PM' : 'AM';
  hrs = hrs % 12 || 12;
  const mins = String(d.getMinutes()).padStart(2, '0');
  return includeYear
    ? `${day} ${mon} ${yr}, ${hrs}:${mins} ${ampm}`
    : `${day} ${mon}, ${hrs}:${mins} ${ampm}`;
}

function formatAxisDate(iso, range) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  if (range === '1D') {
    return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
  }
  const day = String(d.getDate()).padStart(2, '0');
  const mon = MONTHS[d.getMonth()];
  if (range === '1W' || range === '1M') {
    return `${day} ${mon}`;
  }
  return `${mon} ${d.getFullYear()}`;
}

function ScoreArcGauge({ score, locked }) {
  const isLocked = locked || score == null;
  const safeScore = isLocked ? 0 : Math.min(100, Math.max(0, Number(score) || 0));
  const size = 148;
  const stroke = 11;
  const radius = (size - stroke) / 2;
  const circumference = 2 * Math.PI * radius;
  const offset = isLocked ? circumference : circumference - (safeScore / 100) * circumference;

  const strokeColor = isLocked
    ? '#cbd5e1'
    : safeScore >= 70 ? '#15803d'
    : safeScore >= 45 ? '#0f766e'
    : safeScore > 0 ? '#be123c'
    : '#94a3b8';

  return (
    <div className="relative inline-flex items-center justify-center shrink-0" style={{ width: size, height: size }}>
      <svg width={size} height={size} className="-rotate-90">
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke="#e2e8f0"
          strokeWidth={stroke}
        />
        <circle
          cx={size / 2}
          cy={size / 2}
          r={radius}
          fill="none"
          stroke={strokeColor}
          strokeWidth={stroke}
          strokeDasharray={circumference}
          strokeDashoffset={offset}
          strokeLinecap="round"
          style={{ transition: 'stroke-dashoffset 0.7s ease-out' }}
        />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
        <span className={`font-black tabular-nums leading-none ${isLocked ? 'text-3xl text-slate-400' : 'text-4xl text-[#141418]'}`}>
          {isLocked ? '--' : safeScore.toFixed(1)}
        </span>
        <span className="text-[10px] font-bold text-slate-400 uppercase tracking-widest mt-1">
          / 100 PRS
        </span>
      </div>
    </div>
  );
}

function GrowwTrajectoryChart({ history, prsStage }) {
  const svgRef = useRef(null);
  const [hoverIdx, setHoverIdx] = useState(null);
  const [range, setRange] = useState('ALL');

  if (!history || history.length === 0) {
    return (
      <div className="h-32 rounded-2xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center px-4 text-center text-xs text-slate-500 font-medium">
        {prsStage === 'locked'
          ? 'Trajectory unlocks alongside your initial PRS once Modules A, B, and C are completed.'
          : 'Complete diagnostics or save CGPA updates to track your live readiness trajectory.'}
      </div>
    );
  }

  const activeTf = TIMEFRAMES.find((t) => t.key === range) || TIMEFRAMES[TIMEFRAMES.length - 1];
  const cutoffMs = activeTf.ms != null ? Date.now() - activeTf.ms : null;
  const filteredHistory = cutoffMs != null
    ? history.filter((item) => {
        const ts = item?.created_at ? new Date(item.created_at).getTime() : NaN;
        return Number.isFinite(ts) && ts >= cutoffMs;
      })
    : history;

  if (filteredHistory.length === 0) {
    return (
      <div className="rounded-2xl bg-[#FAF9FC] border border-slate-200/80 p-3.5">
        <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
          <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest flex items-center gap-1.5">
            <TrendingUp className="w-3.5 h-3.5 text-slate-600" />
            Trajectory (0 snapshots)
          </span>
          <div className="inline-flex items-center gap-1 bg-white border border-slate-200/80 rounded-xl p-0.5">
            {TIMEFRAMES.map((tf) => (
              <button
                key={tf.key}
                type="button"
                onClick={() => { setRange(tf.key); setHoverIdx(null); }}
                className={`px-2 py-0.5 rounded-lg text-[10px] font-bold transition-colors ${
                  range === tf.key
                    ? 'bg-zinc-900 text-white'
                    : 'text-slate-500 hover:text-slate-900 hover:bg-slate-50'
                }`}
              >
                {tf.label}
              </button>
            ))}
          </div>
        </div>
        <div className="h-32 flex items-center justify-center px-4 text-center text-xs text-slate-500 font-medium">
          {activeTf.emptyMsg || 'No snapshots recorded in this timeframe — switch to ALL'}
        </div>
      </div>
    );
  }

  const w = 440;
  const h = 152;
  const padLeft = 36;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 26;
  const innerW = w - padLeft - padRight;
  const innerH = h - padTop - padBottom;

  const rawVals = filteredHistory.map((item) => Math.min(100, Math.max(0, Number(item.prs_score) || 0)));
  const dataMin = Math.min(...rawVals);
  const dataMax = Math.max(...rawVals);
  const minY = Math.max(0, Math.floor((dataMin - 8) / 5) * 5);
  const maxY = Math.min(100, Math.ceil((dataMax + 8) / 5) * 5);
  const effMaxY = maxY <= minY ? Math.min(100, minY + 10) : maxY;
  const effMinY = effMaxY <= minY ? Math.max(0, effMaxY - 10) : minY;
  const midY = (effMinY + effMaxY) / 2;
  const rangeY = Math.max(effMaxY - effMinY, 1);

  const coords = filteredHistory.map((item, i) => {
    const x = filteredHistory.length === 1
      ? padLeft + innerW / 2
      : padLeft + (i / (filteredHistory.length - 1)) * innerW;
    const val = Math.min(100, Math.max(0, Number(item.prs_score) || 0));
    const y = padTop + innerH - ((val - effMinY) / rangeY) * innerH;
    return {
      x,
      y,
      val,
      stage: item.stage || 'final',
      createdAt: item.created_at,
      prevVal: i > 0 ? Math.min(100, Math.max(0, Number(filteredHistory[i - 1].prs_score) || 0)) : null,
    };
  });

  const linePath = coords.map((p, i) => `${i === 0 ? 'M' : 'L'} ${p.x.toFixed(1)} ${p.y.toFixed(1)}`).join(' ');
  const areaPath = coords.length > 1
    ? `${linePath} L ${coords[coords.length - 1].x.toFixed(1)} ${(padTop + innerH).toFixed(1)} L ${coords[0].x.toFixed(1)} ${(padTop + innerH).toFixed(1)} Z`
    : '';

  const firstVal = coords[0].val;
  const lastVal = coords[coords.length - 1].val;
  const overallDelta = lastVal - firstVal;
  const trendPositive = overallDelta >= 0;
  const strokeHex = trendPositive ? '#059669' : '#e11d48';

  const yTicks = [
    { val: effMaxY, y: padTop },
    { val: midY, y: padTop + innerH / 2 },
    { val: effMinY, y: padTop + innerH },
  ];

  const xTicks = [];
  if (coords.length === 1) {
    xTicks.push({ label: formatAxisDate(coords[0].createdAt, range), x: coords[0].x, anchor: 'middle' });
  } else {
    xTicks.push({ label: formatAxisDate(coords[0].createdAt, range), x: coords[0].x, anchor: 'start' });
    if (coords.length >= 3) {
      const midIdx = Math.floor((coords.length - 1) / 2);
      xTicks.push({ label: formatAxisDate(coords[midIdx].createdAt, range), x: coords[midIdx].x, anchor: 'middle' });
    }
    xTicks.push({ label: formatAxisDate(coords[coords.length - 1].createdAt, range), x: coords[coords.length - 1].x, anchor: 'end' });
  }

  const updateHoverFromClientX = (clientX) => {
    const svg = svgRef.current;
    if (!svg || coords.length === 0) return;
    const rect = svg.getBoundingClientRect();
    if (rect.width <= 0) return;
    const svgX = ((clientX - rect.left) / rect.width) * w;
    let bestIdx = 0;
    let bestDist = Infinity;
    coords.forEach((p, idx) => {
      const dist = Math.abs(p.x - svgX);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = idx;
      }
    });
    setHoverIdx(bestIdx);
  };

  const activePoint = hoverIdx != null && coords[hoverIdx] ? coords[hoverIdx] : null;
  const activeDelta = activePoint && activePoint.prevVal != null ? activePoint.val - activePoint.prevVal : null;
  const tooltipLeftPct = activePoint ? Math.min(76, Math.max(24, (activePoint.x / w) * 100)) : 50;

  return (
    <div className="rounded-2xl bg-[#FAF9FC] border border-slate-200/80 p-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 mb-2">
        <div className="flex items-center gap-2">
          <span className="text-[10px] font-bold text-slate-500 uppercase tracking-widest flex items-center gap-1.5">
            <TrendingUp className="w-3.5 h-3.5 text-slate-600" />
            Trajectory ({filteredHistory.length} {filteredHistory.length === 1 ? 'snapshot' : 'snapshots'})
          </span>
          <span className="text-[11px] font-bold text-[#141418] tabular-nums">
            {lastVal.toFixed(1)} / 100
          </span>
          {filteredHistory.length >= 2 && (
            <span className={`text-[11px] font-mono font-bold ${trendPositive ? 'text-emerald-700' : 'text-rose-700'}`}>
              {overallDelta >= 0 ? '+' : ''}{overallDelta.toFixed(1)} pts
            </span>
          )}
        </div>
        <div className="inline-flex items-center gap-1 bg-white border border-slate-200/80 rounded-xl p-0.5">
          {TIMEFRAMES.map((tf) => (
            <button
              key={tf.key}
              type="button"
              onClick={() => { setRange(tf.key); setHoverIdx(null); }}
              className={`px-2 py-0.5 rounded-lg text-[10px] font-bold transition-colors ${
                range === tf.key
                  ? 'bg-zinc-900 text-white'
                  : 'text-slate-500 hover:text-slate-900 hover:bg-slate-50'
              }`}
            >
              {tf.label}
            </button>
          ))}
        </div>
      </div>

      <div className="relative">
        {activePoint && (
          <div
            className="pointer-events-none absolute -top-2 z-20 -translate-x-1/2 bg-white border border-slate-200 shadow-md rounded-xl px-2.5 py-1.5 min-w-[165px]"
            style={{ left: `${tooltipLeftPct}%` }}
          >
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs font-black text-[#141418] tabular-nums">
                {activePoint.val.toFixed(1)} / 100
              </span>
              <span
                className={`text-[9px] font-bold px-1.5 py-0.5 rounded-full uppercase tracking-wider border ${
                  activePoint.stage === 'provisional'
                    ? 'bg-amber-50 text-amber-700 border-amber-200'
                    : 'bg-emerald-50 text-emerald-700 border-emerald-200'
                }`}
              >
                {activePoint.stage === 'provisional' ? 'Provisional' : 'Final'}
              </span>
            </div>
            <div className="flex items-center justify-between gap-2 mt-0.5 text-[10px]">
              <span className="text-slate-500 font-medium">
                {formatChartDate(activePoint.createdAt, true)}
              </span>
              {activeDelta != null ? (
                <span className={`font-mono font-bold ${activeDelta >= 0 ? 'text-emerald-700' : 'text-rose-700'}`}>
                  {activeDelta >= 0 ? '+' : ''}{activeDelta.toFixed(1)} pts
                </span>
              ) : (
                <span className="font-mono font-semibold text-slate-400">Baseline</span>
              )}
            </div>
          </div>
        )}

        <svg
          ref={svgRef}
          viewBox={`0 0 ${w} ${h}`}
          className="w-full h-36 select-none touch-none cursor-crosshair overflow-visible"
          onMouseMove={(e) => updateHoverFromClientX(e.clientX)}
          onMouseLeave={() => setHoverIdx(null)}
          onTouchMove={(e) => {
            if (e.touches?.[0]) updateHoverFromClientX(e.touches[0].clientX);
          }}
          onTouchEnd={() => setHoverIdx(null)}
        >
          <defs>
            <linearGradient id="prsGrowwArea" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor={strokeHex} stopOpacity="0.22" />
              <stop offset="100%" stopColor={strokeHex} stopOpacity="0.0" />
            </linearGradient>
          </defs>

          {/* Horizontal Y-axis gridlines & labels */}
          {yTicks.map((t, idx) => (
            <g key={idx}>
              <line
                x1={padLeft}
                y1={t.y}
                x2={w - padRight}
                y2={t.y}
                stroke="#e2e8f0"
                strokeWidth="1"
                strokeDasharray="3 3"
              />
              <text
                x={padLeft - 6}
                y={t.y + 3}
                textAnchor="end"
                className="fill-slate-400 text-[9px] font-mono font-semibold"
              >
                {Math.round(t.val)}
              </text>
            </g>
          ))}

          {/* X-axis timestamps */}
          {xTicks.map((t, idx) => (
            <text
              key={idx}
              x={t.x}
              y={h - 6}
              textAnchor={t.anchor}
              className="fill-slate-400 text-[9px] font-medium"
            >
              {t.label}
            </text>
          ))}

          {/* Area + Trend line */}
          {areaPath && <path d={areaPath} fill="url(#prsGrowwArea)" />}
          {coords.length > 1 && (
            <path
              d={linePath}
              fill="none"
              stroke={strokeHex}
              strokeWidth="2.2"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {/* Crosshair on hover */}
          {activePoint && (
            <line
              x1={activePoint.x}
              y1={padTop}
              x2={activePoint.x}
              y2={padTop + innerH}
              stroke="#64748b"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
          )}

          {/* Data nodes */}
          {coords.map((p, idx) => {
            const isHovered = idx === hoverIdx;
            const isLatest = idx === coords.length - 1;
            return (
              <g key={idx}>
                {(isHovered || isLatest) && (
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={isHovered ? 7 : 5}
                    fill={strokeHex}
                    fillOpacity={isHovered ? 0.22 : 0.14}
                  />
                )}
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={isHovered ? 3.8 : isLatest ? 3.2 : 2.3}
                  fill={isHovered || isLatest ? strokeHex : '#64748b'}
                  stroke="#ffffff"
                  strokeWidth={isHovered || isLatest ? 1.5 : 0}
                />
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

export default function PRSPanel({ onNavigateModule, onPrsLoaded }) {
  const { userId, cgpa: ctxCgpa, setCgpa, initialTargetRole } = useApp();
  const effectiveUser = userId || 'default_user';

  const [prsData, setPrsData] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [cgpaInput, setCgpaInput] = useState(() => (ctxCgpa != null ? String(ctxCgpa) : ''));
  const [savingCgpa, setSavingCgpa] = useState(false);
  const [cgpaMsg, setCgpaMsg] = useState('');
  const cgpaInputRef = useRef(null);

  const fetchPRS = useCallback(async (signal) => {
    setError('');
    try {
      const [compRes, histRes] = await Promise.all([
        apiFetch('/api/prs/compute', { signal }),
        apiFetch('/api/prs/history?limit=365', { signal }),
      ]);
      if (!compRes.ok) {
        const txt = await compRes.text().catch(() => '');
        throw new Error(txt || `PRS compute failed (${compRes.status})`);
      }
      const compJson = await compRes.json();
      setPrsData(compJson);
      onPrsLoaded?.(compJson);
      if (compJson.cgpa != null) {
        setCgpaInput(String(compJson.cgpa));
        setCgpa(compJson.cgpa);
      }
      if (histRes.ok) {
        const histJson = await histRes.json();
        setHistory(Array.isArray(histJson) ? histJson : []);
      }
    } catch (err) {
      if (err.name !== 'AbortError') {
        setError(err.message || 'Could not compute PRS score.');
      }
    } finally {
      setLoading(false);
    }
  }, [effectiveUser, setCgpa, onPrsLoaded]);

  useEffect(() => {
    const controller = new AbortController();
    fetchPRS(controller.signal);
    return () => controller.abort();
  }, [fetchPRS]);

  const handleSaveCgpa = async (e) => {
    e.preventDefault();
    setCgpaMsg('');
    const num = parseFloat(cgpaInput);
    if (!Number.isFinite(num) || num < 0 || num > 10) {
      setCgpaMsg('Enter CGPA between 0.00 and 10.00');
      return;
    }
    setSavingCgpa(true);
    try {
      const res = await apiFetch('/api/prs/profile', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cgpa: Math.round(num * 100) / 100,
          target_role: initialTargetRole || null,
        }),
      });
      if (!res.ok) {
        const txt = await res.text().catch(() => '');
        throw new Error(txt || `Failed (${res.status})`);
      }
      setCgpa(Math.round(num * 100) / 100);
      setCgpaMsg('Saved');
      await fetchPRS();
    } catch (err) {
      setCgpaMsg(err.message || 'Save failed');
    } finally {
      setSavingCgpa(false);
    }
  };

  const prsStage = prsData?.prs_stage || (prsData?.prs_score == null ? 'locked' : 'final');
  const isLocked = prsStage === 'locked' || prsData?.prs_score == null;
  const isProvisional = prsStage === 'provisional';
  const score = prsData?.prs_score ?? null;
  const isHybrid = prsData?.mode === 'hybrid_ensemble';
  const breakdown = prsData?.module_breakdown || [];
  const weakestArea = prsData?.weakest_area;
  const recommendation = prsData?.recommendation;
  const explanation = prsData?.explanation;
  const missingPrereqs = prsData?.missing_prerequisites || [];

  const weakestSignal = breakdown.find((item) => item.key === weakestArea);
  const isWeakestCompleted = Boolean(weakestSignal?.available);

  const ctaLabel =
    prsData?.weakest_cta ||
    (weakestArea === 'cgpa'
      ? (isWeakestCompleted ? 'Update CGPA Above' : 'Add Academic CGPA')
      : weakestArea === 'ats'
        ? `${isWeakestCompleted ? 'Retake' : 'Start'} Module A (ATS Resume)`
        : weakestArea === 'technical'
          ? `${isWeakestCompleted ? 'Retake' : 'Start'} Module B (Technical MCQ)`
          : weakestArea === 'aptitude'
            ? `${isWeakestCompleted ? 'Retake' : 'Start'} Module C (Aptitude)`
            : weakestArea === 'interview'
              ? `${isWeakestCompleted ? 'Retake' : 'Start'} Module D (Video Interview)`
              : 'Run First Diagnostic');

  const handleWeakestAction = () => {
    if (weakestArea === 'cgpa') {
      cgpaInputRef.current?.focus();
      return;
    }
    onNavigateModule?.(weakestArea || 'ats');
  };

  const readinessTier = isLocked
    ? 'Calibrating Baseline'
    : score >= 70 ? 'Placement Ready'
    : score >= 45 ? 'Building Momentum'
    : 'Needs Focus';

  const stageBadge = isLocked
    ? {
        text: 'Calibrating Baseline • Complete Modules A–C',
        cls: 'bg-[#FAF9FC] text-slate-600 border-slate-200',
        icon: Lock,
      }
    : isProvisional
      ? {
          text: 'Provisional PRS • Complete Module D for Final Score',
          cls: 'bg-[#F8E9C8] text-[#A36F16] border-[#EED9AC]',
          icon: Sparkles,
        }
      : {
          text: 'Final PRS • Live Tracking',
          cls: 'bg-emerald-50 text-emerald-700 border-emerald-200',
          icon: Sparkles,
        };
  const StageIcon = stageBadge.icon;

  return (
    <div className="relative p-7 sm:p-8 rounded-3xl bg-white border border-slate-200/80 shadow-sm flex flex-col gap-6">
      {/* Header row */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-[#FAF9FC] border border-slate-200/80 flex items-center justify-center">
            <Target className="w-4 h-4 text-[#141418]" />
          </div>
          <div>
            <h2 className="text-sm font-extrabold text-[#141418] uppercase tracking-wider">
              Placement Readiness Score (PRS)
            </h2>
            <p className="text-xs text-slate-500">
              Composite multimodal score · {prsData?.completed_count ?? 0}/4 diagnostic modules completed
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span
            className={`inline-flex items-center gap-1.5 text-[11px] font-bold px-3 py-1 rounded-full border ${stageBadge.cls}`}
          >
            <StageIcon className="w-3 h-3" />
            {stageBadge.text}
          </span>
          <button
            type="button"
            onClick={() => { setLoading(true); fetchPRS(); }}
            title="Refresh PRS"
            className="w-8 h-8 rounded-xl bg-white border border-slate-200/80 text-slate-500 hover:text-slate-900 hover:bg-slate-50 flex items-center justify-center transition-colors"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </div>

      {error && (
        <div className="flex items-center gap-2 rounded-2xl bg-[#FFF2EB] border border-[#F9CCA9] px-4 py-2.5 text-xs font-semibold text-rose-700">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Top Hero Split: Gauge + Stage Checklist/Telemetry on Left | Inline CGPA + Groww Trajectory on Right */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        <div className="lg:col-span-5 flex flex-col gap-4 bg-[#FAF9FC] border border-slate-200/80 rounded-2xl p-5">
          <div className="flex items-center gap-5">
            <ScoreArcGauge score={score} locked={isLocked} />
            <div className="min-w-0">
              <span className="inline-block text-[11px] font-bold px-2.5 py-0.5 rounded-full bg-white border border-slate-200 text-[#141418] mb-2 shadow-xs">
                {readinessTier}
              </span>
              {!isLocked && isHybrid && prsData?.xgb_prob != null ? (
                <div className="flex flex-wrap gap-1.5 mt-1">
                  <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-md bg-white border border-slate-200 text-slate-600">
                    XGB {(prsData.xgb_prob * 100).toFixed(1)}%
                  </span>
                  {prsData.lstm_prob != null && (
                    <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-md bg-white border border-slate-200 text-slate-600">
                      LSTM {(prsData.lstm_prob * 100).toFixed(1)}%
                    </span>
                  )}
                  {prsData.alpha_used != null && (
                    <span className="text-[10px] font-mono font-bold px-2 py-0.5 rounded-md bg-white border border-slate-200 text-slate-600">
                      α={prsData.alpha_used.toFixed(2)}
                    </span>
                  )}
                </div>
              ) : isLocked ? (
                <p className="text-xs text-slate-500 leading-snug">
                  Initial PRS unlocks automatically once Module C (and all 3 core screening modules) finishes.
                </p>
              ) : (
                <p className="text-xs text-slate-500 leading-snug">
                  Weighted heuristic dynamically normalized across available signals.
                </p>
              )}
            </div>
          </div>

          {/* 3-Item Prerequisite Checklist while Locked */}
          {isLocked && (
            <div className="pt-3 border-t border-slate-200/80 space-y-2">
              <p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">
                Core Unlock Checklist ({3 - missingPrereqs.length}/3)
              </p>
              {PREREQUISITE_MODULES.map((req) => {
                const isDone = !missingPrereqs.includes(req.key);
                return (
                  <div
                    key={req.key}
                    className={`flex items-center justify-between gap-2 px-3 py-2 rounded-xl border text-xs ${
                      isDone
                        ? 'bg-emerald-50/70 border-emerald-200 text-emerald-800'
                        : 'bg-white border-slate-200/80 text-[#141418]'
                    }`}
                  >
                    <div className="flex items-center gap-2 min-w-0">
                      {isDone ? (
                        <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600 shrink-0" />
                      ) : (
                        <Circle className="w-3.5 h-3.5 text-slate-400 shrink-0" />
                      )}
                      <span className="font-bold truncate">{req.label}</span>
                    </div>
                    {isDone ? (
                      <span className="text-[10px] font-bold text-emerald-700 shrink-0">Done</span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => onNavigateModule?.(req.key)}
                        className="shrink-0 inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-zinc-900 hover:bg-zinc-800 text-white text-[10px] font-bold transition-colors"
                      >
                        Start
                        <ArrowRight className="w-2.5 h-2.5" />
                      </button>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        <div className="lg:col-span-7 flex flex-col gap-3">
          <form onSubmit={handleSaveCgpa} className="flex flex-wrap items-center gap-2 rounded-2xl bg-[#FAF9FC] border border-slate-200/80 p-3">
            <div className="flex items-center gap-2 mr-auto">
              <GraduationCap className="w-4 h-4 text-slate-700 shrink-0" />
              <span className="text-xs font-bold text-[#141418]">CGPA</span>
              {prsData?.cgpa_source === 'user' && (
                <span className="inline-flex items-center gap-1 text-[10px] font-bold px-2 py-0.5 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200">
                  <CheckCircle2 className="w-3 h-3" /> Confirmed
                </span>
              )}
              {prsData?.cgpa_source === 'resume_extracted' && (
                <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-[#DEECEC] text-[#236767] border border-[#C3DFDF]">
                  Auto-detected from resume
                </span>
              )}
            </div>
            <div className="flex items-center gap-2">
              <input
                ref={cgpaInputRef}
                type="number"
                min="0"
                max="10"
                step="0.01"
                value={cgpaInput}
                onChange={(e) => { setCgpaInput(e.target.value); setCgpaMsg(''); }}
                placeholder="0.00–10.00"
                className="w-24 px-2.5 py-1.5 rounded-xl bg-white border border-slate-200 text-xs font-bold text-[#141418] focus:outline-none focus:ring-2 focus:ring-zinc-900/15"
              />
              <button
                type="submit"
                disabled={savingCgpa}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white text-xs font-bold transition-colors disabled:opacity-50"
              >
                {savingCgpa ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
                Save
              </button>
            </div>
            {cgpaMsg && (
              <span className={`w-full text-[11px] font-semibold ${cgpaMsg === 'Saved' ? 'text-emerald-700' : 'text-rose-700'}`}>
                {cgpaMsg}
              </span>
            )}
          </form>

          <GrowwTrajectoryChart history={history} prsStage={prsStage} />
        </div>
      </div>

      {/* Symmetrical 5-Signal Bento Grid (2 columns, 5th card spans full width) */}
      <div className="space-y-2.5">
        <p className="text-[11px] font-bold text-slate-500 uppercase tracking-widest">
          5-Signal Readiness Breakdown
        </p>
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {breakdown.map((item, idx) => {
            const meta = SIGNAL_META[item.key] || { label: item.label, icon: Target, accent: 'bg-zinc-900' };
            const Icon = meta.icon;
            const shapVal = item.shap_attribution;
            const isLastOdd = idx === breakdown.length - 1 && breakdown.length % 2 === 1;
            return (
              <div
                key={item.key}
                className={`${isLastOdd ? 'md:col-span-2' : ''} rounded-2xl bg-[#FAF9FC] border border-slate-200/80 p-3.5 flex flex-col gap-2`}
              >
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2 min-w-0">
                    <Icon className="w-3.5 h-3.5 text-slate-600 shrink-0" />
                    <span className="text-xs font-bold text-[#141418] truncate">{meta.label}</span>
                  </div>
                  <div className="flex items-center gap-1.5 shrink-0">
                    {!isLocked && isHybrid && shapVal != null && (
                      <span
                        className={`text-[10px] font-mono font-bold px-1.5 py-0.5 rounded-md border ${
                          shapVal >= 0
                            ? 'bg-emerald-50 text-emerald-700 border-emerald-200'
                            : 'bg-rose-50 text-rose-700 border-rose-200'
                        }`}
                      >
                        {shapVal >= 0 ? `+${shapVal.toFixed(1)}` : shapVal.toFixed(1)}
                      </span>
                    )}
                    {item.available ? (
                      <span className="text-xs font-black text-[#141418] tabular-nums">
                        {item.score_pct?.toFixed(1)}%
                      </span>
                    ) : (
                      <span className="text-[10px] font-bold px-2 py-0.5 rounded-full bg-slate-100 text-slate-500 border border-slate-200">
                        Not Yet Taken
                      </span>
                    )}
                  </div>
                </div>
                <div className="h-1.5 rounded-full bg-slate-200 overflow-hidden">
                  <div
                    className={`h-full rounded-full ${item.available ? meta.accent : 'bg-transparent'} transition-all duration-700`}
                    style={{ width: item.available ? `${Math.min(100, Math.max(0, item.score_pct || 0))}%` : '0%' }}
                  />
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Deterministic Plain-Language Score Explanation */}
      {explanation && (
        <div className="rounded-2xl bg-[#FAF9FC] border border-slate-200/80 p-4 space-y-3">
          <div className="flex items-start gap-2.5">
            <div className="w-7 h-7 rounded-lg bg-white border border-slate-200 flex items-center justify-center shrink-0 mt-0.5">
              <Info className="w-3.5 h-3.5 text-[#141418]" />
            </div>
            <div className="min-w-0">
              <p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest">
                Readiness Explanation · {explanation.headline}
              </p>
              <p className="text-xs font-medium text-slate-700 leading-relaxed mt-1">
                {explanation.summary}
              </p>
            </div>
          </div>

          {(explanation.drivers?.length > 0 || explanation.drags?.length > 0) && (
            <div className="flex flex-wrap gap-2 pt-1">
              {explanation.drivers?.map((d) => (
                <span
                  key={`drv-${d.key}`}
                  className="inline-flex items-center gap-1.5 text-[11px] font-bold px-2.5 py-1 rounded-full bg-emerald-50 text-emerald-700 border border-emerald-200"
                >
                  <span>Driver: {d.label} ({d.score_pct.toFixed(1)}%)</span>
                  {d.shap_attribution != null && (
                    <span className="font-mono text-[10px]">
                      {d.shap_attribution >= 0 ? `+${d.shap_attribution.toFixed(1)}` : d.shap_attribution.toFixed(1)}
                    </span>
                  )}
                </span>
              ))}
              {explanation.drags?.map((d) => (
                <span
                  key={`drg-${d.key}`}
                  className="inline-flex items-center gap-1.5 text-[11px] font-bold px-2.5 py-1 rounded-full bg-rose-50 text-rose-700 border border-rose-200"
                >
                  <span>Drag: {d.label} ({d.score_pct.toFixed(1)}%)</span>
                  {d.shap_attribution != null && (
                    <span className="font-mono text-[10px]">
                      {d.shap_attribution >= 0 ? `+${d.shap_attribution.toFixed(1)}` : d.shap_attribution.toFixed(1)}
                    </span>
                  )}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* Weakest-Area Recommendation */}
      {recommendation && (
        <div className="rounded-2xl bg-[#FAF8FD] border border-slate-200/80 p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="min-w-0">
            <p className="text-[10px] font-bold text-slate-500 uppercase tracking-widest mb-1">
              Recommended Next Action · {SIGNAL_META[weakestArea]?.label || 'Onboarding'}
            </p>
            <p className="text-xs font-medium text-slate-700 leading-relaxed">{recommendation}</p>
          </div>
          <button
            type="button"
            onClick={handleWeakestAction}
            className="shrink-0 inline-flex items-center gap-1.5 px-4 py-2 rounded-xl bg-zinc-900 hover:bg-zinc-800 text-white text-xs font-bold transition-colors"
          >
            <span>{ctaLabel}</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}
