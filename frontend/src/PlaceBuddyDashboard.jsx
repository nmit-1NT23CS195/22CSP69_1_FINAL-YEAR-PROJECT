import React, { useState, useEffect, useRef } from 'react';
import { UserCircle, UploadCloud, FileText, ChevronDown, ChevronRight, CheckCircle2, AlertCircle, XCircle, Target, Compass, BrainCircuit, Rocket, Activity, Briefcase, Lightbulb, ArrowLeft, ArrowRight, Eye, EyeOff, Download, History, Trash2, Clock, ShieldCheck, Sparkles } from 'lucide-react';
import { Radar, RadarChart, PolarGrid, PolarAngleAxis, PolarRadiusAxis, ResponsiveContainer } from 'recharts';
import { useApp } from './context/AppContext';
import { apiFetch } from './config/api';

const formatSkillName = (skill) => {
  if (!skill) return "";
  const acronyms = ["AWS", "API", "SQL", "GCP", "CSS", "HTML", "PHP", "UI", "UX", "CI/CD", "SEO", "NLP", "LLM", "REST", "JSON", "XML"];
  const upper = skill.toUpperCase();
  if (acronyms.includes(upper)) return upper;

  return skill.split(/[- ]/).map(word => {
    if (acronyms.includes(word.toUpperCase())) return word.toUpperCase();
    return word.charAt(0).toUpperCase() + word.slice(1).toLowerCase();
  }).join(' ');
};

export default function PlaceBuddyDashboard({ onBack }) {
  // ── Global State Vault ────────────────────────────────────────────────────
  const {
    user,
    resumeFile,
    setResumeFile,
    resumeFileName,
    setResumeFileName,
    resumeText,
    setResumeText,
    initialTargetRole,
    userId,
  } = useApp();
  const activeUserId = user?.user_id || '';
  const recentStorageKey = activeUserId ? `placebuddy_recent_analyses_${activeUserId}` : '';

  const [appState, setAppState] = useState('idle'); // idle, analyzing, results_heatmap, results_detailed
  const [atsError, setAtsError] = useState('');
  const [loadingText, setLoadingText] = useState('Processing Analysis...');
  const [coreResult, setCoreResult] = useState(null);
  const [deepResult, setDeepResult] = useState(null);
  const [isDeepLoading, setIsDeepLoading] = useState(false);
  const [revealedAnswers, setRevealedAnswers] = useState({});
  const [analysisMode, setAnalysisMode] = useState('jd'); // 'jd' | 'role'

  const toggleAnswer = (index) => {
    setRevealedAnswers(prev => ({ ...prev, [index]: !prev[index] }));
  };

  const [recentAnalyses, setRecentAnalyses] = useState([]);
  const [currentAnalysisId, setCurrentAnalysisId] = useState(null);
  const [isAdvancedOpen, setIsAdvancedOpen] = useState(false);

  // Sweep legacy unscoped history keys and sync per-user ATS history from PostgreSQL
  useEffect(() => {
    try {
      localStorage.removeItem('placebuddy_recent');
      localStorage.removeItem('placebuddy_recent_analyses');
    } catch {}

    if (!activeUserId) {
      setRecentAnalyses([]);
      return;
    }

    const scopedKey = `placebuddy_recent_analyses_${activeUserId}`;
    let cachedList = [];
    try {
      const stored = localStorage.getItem(scopedKey);
      cachedList = stored ? JSON.parse(stored) : [];
      setRecentAnalyses(Array.isArray(cachedList) ? cachedList : []);
    } catch (e) {
      console.error("Failed to load scoped recent analyses", e);
      setRecentAnalyses([]);
    }

    let cancelled = false;
    apiFetch('/ats/history')
      .then((res) => (res.ok ? res.json() : null))
      .then((serverRows) => {
        if (cancelled || !Array.isArray(serverRows)) return;
        const pdfMap = new Map(
          (Array.isArray(cachedList) ? cachedList : [])
            .filter((item) => item?.id && item?.pdfDataUri)
            .map((item) => [String(item.id), item.pdfDataUri])
        );
        const mapped = serverRows.map((row) => ({
          id: row.id,
          resumeFilename: row.file_name || 'Resume',
          targetRole: row.target_role || '',
          atsScore: Math.round(row.ats_score || 0),
          bestFitRole: row.best_fit_role || 'N/A',
          timestamp: row.created_at || new Date().toISOString(),
          pdfDataUri: pdfMap.get(String(row.id)) || null,
        }));
        setRecentAnalyses(mapped);
        try {
          localStorage.setItem(scopedKey, JSON.stringify(mapped));
        } catch {}
      })
      .catch((err) => {
        console.error("Failed to fetch ATS history", err);
      });

    return () => {
      cancelled = true;
    };
  }, [activeUserId]);

  // Staged loading screen states
  const stages = [
    "Parsing Resume",
    "Extracting Skills",
    "Matching Against Job Requirements",
    "Calculating ATS Score",
    "Generating Cognitive Insights",
    "Finalizing Report"
  ];
  const [currentStageIndex, setCurrentStageIndex] = useState(0);
  const [analysisResultData, setAnalysisResultData] = useState(null);
  const [targetType, setTargetType] = useState(null);

  // Drive progression through stages
  useEffect(() => {
    if (appState !== 'analyzing') return;

    const hasData = analysisResultData !== null;
    const intervalTime = hasData ? 400 : 1500;

    const timer = setTimeout(() => {
      if (currentStageIndex < stages.length - 1) {
        setCurrentStageIndex(prev => prev + 1);
      } else if (hasData && targetType) {
        setCoreResult(analysisResultData);
        setAppState(targetType);
      }
    }, intervalTime);

    return () => clearTimeout(timer);
  }, [appState, currentStageIndex, analysisResultData, targetType]);

  const handleNavClick = (sectionId) => {
    if (appState !== 'idle') {
      setAppState('idle');
      setTimeout(() => {
        const element = document.getElementById(sectionId);
        if (element) {
          element.scrollIntoView({ behavior: 'smooth', block: 'start' });
        }
      }, 100);
    } else {
      const element = document.getElementById(sectionId);
      if (element) {
        element.scrollIntoView({ behavior: 'smooth', block: 'start' });
      }
    }
  };

  const resetResults = () => {
    setCoreResult(null);
    setDeepResult(null);
    setIsDeepLoading(false);
    setIsAdvancedOpen(false);
    setAnalysisMode('jd');
  };

  const deleteRecentEntry = async (id) => {
    setRecentAnalyses(prev => {
      const updated = prev.filter(item => item.id !== id);
      if (recentStorageKey) {
        try {
          localStorage.setItem(recentStorageKey, JSON.stringify(updated));
        } catch {}
      }
      return updated;
    });
    if (activeUserId && id !== null && id !== undefined) {
      try {
        await apiFetch(`/ats/history/${encodeURIComponent(id)}`, { method: 'DELETE' });
      } catch (err) {
        console.error("Failed to delete ATS history item", err);
      }
    }
  };

  const clearRecentEntries = async () => {
    if (window.confirm("Clear all recent analyses?")) {
      setRecentAnalyses([]);
      if (recentStorageKey) {
        try {
          localStorage.removeItem(recentStorageKey);
        } catch {}
      }
      if (activeUserId) {
        try {
          await apiFetch('/ats/history', { method: 'DELETE' });
        } catch (err) {
          console.error("Failed to clear ATS history", err);
        }
      }
    }
  };

  const downloadPdfDataUri = (dataUri, filename) => {
    try {
      const link = document.createElement('a');
      link.href = dataUri;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    } catch (err) {
      console.error("Failed to download stored PDF", err);
    }
  };

  // Input State
  const [jdText, setJdText] = useState('');
  const [jdFile, setJdFile] = useState(null);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploadingResume, setIsUploadingResume] = useState(false);
  const [resumeUploadError, setResumeUploadError] = useState('');
  const fileInputRef = useRef(null);
  const jdFileInputRef = useRef(null);

  // Dropdown State
  const [roles, setRoles] = useState([]);
  const [searchRole, setSearchRole] = useState('');
  const [selectedRole, setSelectedRole] = useState(initialTargetRole || '');
  const [isDropdownOpen, setIsDropdownOpen] = useState(false);
  const dropdownRef = useRef(null);

  useEffect(() => {
    apiFetch('/roles/')
      .then(res => res.json())
      .then(data => {
        if (Array.isArray(data)) {
          setRoles(data);
        } else if (data && Array.isArray(data.roles)) {
          setRoles(data.roles);
        } else {
          setRoles(["Backend Developer", "Data Scientist", "Frontend Engineer", "Product Manager", "UI/UX Designer"]);
        }
      })
      .catch(err => {
        console.error("Failed to fetch roles", err);
        setRoles(["Backend Developer", "Data Scientist", "Frontend Engineer", "Product Manager", "UI/UX Designer"]);
      });

    const handleClickOutside = (event) => {
      if (dropdownRef.current && !dropdownRef.current.contains(event.target)) {
        setIsDropdownOpen(false);
      }
    };
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  const filteredRoles = roles.filter(r => r.toLowerCase().includes(searchRole.toLowerCase()));

  const MAX_RESUME_SIZE_BYTES = 15 * 1024 * 1024;

  const uploadAndStoreResume = async (file) => {
    if (!file) return;
    const isPdf = file.type === 'application/pdf' || file.name.toLowerCase().endsWith('.pdf');
    if (!isPdf) {
      setResumeUploadError('Please upload a valid PDF file (.pdf).');
      return;
    }
    if (file.size > MAX_RESUME_SIZE_BYTES) {
      setResumeUploadError('PDF exceeds the 15 MB limit.');
      return;
    }

    setResumeUploadError('');
    setAtsError('');
    setIsUploadingResume(true);
    resetResults();

    try {
      const formData = new FormData();
      formData.append('file', file);
      const res = await apiFetch('/resume/upload', {
        method: 'POST',
        body: formData,
      });
      if (!res.ok) {
        const rawErr = await res.text().catch(() => '');
        let detail = rawErr || res.statusText || 'Resume extraction failed.';
        try {
          const parsed = JSON.parse(rawErr);
          if (parsed?.detail) detail = typeof parsed.detail === 'string' ? parsed.detail : JSON.stringify(parsed.detail);
        } catch {}
        throw new Error(detail);
      }
      const data = await res.json();
      setResumeFile(file);
      setResumeFileName(file.name);
      setResumeText(data.resume_text || '');
    } catch (err) {
      setResumeUploadError(err?.message || 'Could not extract text from PDF. Please try another file.');
    } finally {
      setIsUploadingResume(false);
      if (fileInputRef.current) fileInputRef.current.value = '';
    }
  };

  // Drag & Drop Handlers
  const handleDragOver = (e) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      uploadAndStoreResume(e.dataTransfer.files[0]);
    }
  };

  const handleFileSelect = (e) => {
    if (e.target.files && e.target.files.length > 0) {
      uploadAndStoreResume(e.target.files[0]);
    }
  };

  const handleAnalyze = async (type) => {
    setAtsError('');
    if (!resumeFile && !resumeText) {
      setAtsError("Resume not found in session. Please upload a PDF in the Verified Resume card above.");
      return;
    }

    if (coreResult) {
      setAppState(type);
      return;
    }

    setAppState('analyzing');
    setCurrentStageIndex(0);
    setAnalysisResultData(null);
    setTargetType(null);
    resetResults();

    try {
      const formData = new FormData();
      if (resumeFile) {
        formData.append("resume_file", resumeFile);
      } else if (resumeText) {
        formData.append("resume_text", resumeText);
      }
      if (resumeFile?.name || resumeFileName) {
        formData.append("resume_file_name", resumeFile?.name || resumeFileName);
      }
      formData.append("user_id", activeUserId || userId || "default_user");
      if (jdText) formData.append("jd_text", jdText);
      if (jdFile) formData.append("jd_file", jdFile);
      if (selectedRole) formData.append("role", selectedRole);

      const coreRes = await apiFetch('/ats/score/core', {
        method: "POST",
        body: formData,
      });

      if (!coreRes.ok) {
        const rawText = await coreRes.text().catch(() => '');
        let detail = rawText || coreRes.statusText;
        try {
          const parsed = JSON.parse(rawText);
          if (parsed?.detail) detail = typeof parsed.detail === 'string' ? parsed.detail : JSON.stringify(parsed.detail);
        } catch {}
        console.error("Backend returned error:", rawText);
        setAtsError(`ATS analysis failed (${coreRes.status}): ${detail}`);
        setAppState('idle');
      } else {
        const data = await coreRes.json();
        setAnalysisMode(data.analysis_mode || (selectedRole ? 'role' : 'jd'));

        if (data.extracted_resume_text) {
          setResumeText(data.extracted_resume_text);
        }

        const hist = data.history_entry;
        const newId = hist?.id ?? Date.now().toString();
        setCurrentAnalysisId(newId);
        const resolvedResumeName = hist?.file_name || resumeFile?.name || resumeFileName || 'Cached Resume';

        const newRecent = {
          id: newId,
          resumeFilename: resolvedResumeName,
          targetRole: hist?.target_role || selectedRole || '',
          atsScore: Math.round(hist?.ats_score ?? data.ats_score ?? 0),
          bestFitRole: hist?.best_fit_role || (data.cognitive_analysis?.best_fit_roles || [])[0]?.role || data.best_fit_role || 'N/A',
          timestamp: hist?.created_at || new Date().toISOString(),
          pdfDataUri: null
        };
        setRecentAnalyses(prev => {
          const updated = [newRecent, ...prev].slice(0, 20);
          if (recentStorageKey) {
            try {
              localStorage.setItem(recentStorageKey, JSON.stringify(updated));
            } catch {}
          }
          return updated;
        });

        const extractedResumeText = data.extracted_resume_text || "";
        const extractedJdText = data.extracted_jd_text || jdText || "";
        const hasContext = extractedResumeText && (extractedJdText || selectedRole);

        if (hasContext) {
          setIsDeepLoading(true);
          const deepPayload = {
            resume_text: extractedResumeText,
            jd_text: extractedJdText,
            ...(selectedRole && !extractedJdText && { job_role: selectedRole }),
            skill_matrix: data.cognitive_analysis?.skill_matrix || null,
            resume_sections: data.resume_sections || null,
          };

          apiFetch('/ats/score/deep', {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(deepPayload),
          })
            .then(res => res.ok ? res.json() : Promise.reject(res))
            .then(deepData => { setDeepResult(deepData); })
            .catch(err => console.error("Deep analysis error:", err))
            .finally(() => setIsDeepLoading(false));
        }

        setAnalysisResultData(data);
        setTargetType(type);
      }
    } catch (error) {
      console.error("Network or fetch error:", error);
      setAtsError(error?.message || "Failed to reach ATS service. Please verify the backend is running.");
      setAppState('idle');
    }
  };

  // ── PDF Report Generator (Dynamic Bundle Split) ─────────────────────────────
  const generatePdfReport = async () => {
    if (!coreResult) return;
    const { default: jsPDF } = await import('jspdf');
    const doc = new jsPDF({ unit: 'pt', format: 'a4' });
    const pageW = doc.internal.pageSize.getWidth();
    const pageH = doc.internal.pageSize.getHeight();
    const margin = 48;
    const contentW = pageW - margin * 2;
    let y = margin;

    const checkPage = (needed = 24) => {
      if (y + needed > pageH - margin) { doc.addPage(); y = margin; }
    };

    const drawSectionHeader = (title, r, g, b) => {
      checkPage(40);
      doc.setFillColor(r, g, b);
      doc.roundedRect(margin, y, contentW, 28, 4, 4, 'F');
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(11);
      doc.setTextColor(255, 255, 255);
      doc.text(title.toUpperCase(), margin + 12, y + 19);
      y += 38;
      doc.setTextColor(30, 30, 30);
    };

    const drawKeyValue = (label, value) => {
      checkPage(20);
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9);
      doc.setTextColor(100, 100, 120);
      doc.text(label.toUpperCase(), margin + 10, y);
      doc.setFont('helvetica', 'normal');
      doc.setTextColor(30, 30, 30);
      doc.text(String(value), margin + 155, y);
      y += 17;
    };

    const drawWrappedText = (text, indent, fontSize) => {
      const ind = indent || 0;
      const fs = fontSize || 9;
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(fs);
      doc.setTextColor(50, 50, 60);
      const lines = doc.splitTextToSize(String(text), contentW - ind);
      lines.forEach(line => { checkPage(14); doc.text(line, margin + ind, y); y += 13; });
      y += 3;
    };

    const drawTags = (items, r, g, b) => {
      let x = margin;
      const tagH = 18;
      const padX = 9;
      doc.setFontSize(8);
      doc.setFont('helvetica', 'bold');
      items.forEach(item => {
        const label = String(item);
        const tw = doc.getTextWidth(label) + padX * 2;
        if (x + tw > pageW - margin) { x = margin; y += tagH + 5; checkPage(tagH + 5); }
        doc.setFillColor(r, g, b, 0.12);
        doc.setDrawColor(r, g, b);
        doc.roundedRect(x, y - 13, tw, tagH, 3, 3, 'FD');
        doc.setTextColor(r, g, b);
        doc.text(label, x + padX, y - 1);
        x += tw + 7;
      });
      y += tagH + 8;
      doc.setTextColor(30, 30, 30);
    };

    const drawSkillGrid = (items, r, g, b) => {
      const cols = 3;
      const cellW = Math.floor(contentW / cols);
      const cellH = 22;
      doc.setFontSize(8);
      doc.setFont('helvetica', 'bold');
      let startY = y;
      items.forEach((item, idx) => {
        const col = idx % cols;
        if (col === 0 && idx > 0) { startY += cellH + 5; checkPage(cellH + 5); }
        const x = margin + col * cellW;
        const rowY = idx === 0 ? startY : startY;
        const label = String(item);
        const badgeW = cellW - 10;
        doc.setFillColor(r, g, b, 0.1);
        doc.setDrawColor(r, g, b);
        doc.roundedRect(x + 2, rowY, badgeW, cellH, 3, 3, 'FD');
        doc.setTextColor(r, g, b);
        const trunc = label.length > 22 ? label.slice(0, 21) + '..' : label;
        doc.text(trunc, x + 11, rowY + 14);
      });
      const rows = Math.ceil(items.length / cols);
      y = startY + rows * (cellH + 5) + 8;
      doc.setTextColor(30, 30, 30);
    };

    // -- COVER --
    doc.setFillColor(36, 36, 36);
    doc.rect(0, 0, pageW, 145, 'F');
    doc.setFillColor(113, 81, 156);
    doc.rect(0, 145, pageW, 4, 'F');

    doc.setFont('helvetica', 'bold');
    doc.setFontSize(28);
    doc.setTextColor(255, 255, 255);
    doc.text('PlaceBuddy', margin, 68);
    doc.setFontSize(11);
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(233, 225, 242);
    doc.text('ATS Analysis Report', margin, 90);
    doc.setFontSize(9);
    doc.setTextColor(180, 180, 200);
    doc.text(
      'Generated: ' + new Date().toLocaleDateString('en-IN', { day: '2-digit', month: 'short', year: 'numeric' }),
      margin, 110
    );
    const reportResumeName = resumeFile?.name || resumeFileName;
    if (reportResumeName) doc.text('Resume: ' + reportResumeName, margin, 126);

    const score = Math.round(coreResult.ats_score || 0);
    const cx = pageW - 86, cy = 76, r2 = 44;
    doc.setDrawColor(60, 60, 60); doc.setLineWidth(8);
    doc.circle(cx, cy, r2, 'S');
    const scoreRGB = score >= 70 ? [52, 211, 153] : score >= 45 ? [251, 191, 36] : [239, 68, 68];
    doc.setDrawColor(scoreRGB[0], scoreRGB[1], scoreRGB[2]); doc.setLineWidth(8);
    doc.circle(cx, cy, r2, 'S');
    doc.setFont('helvetica', 'bold'); doc.setFontSize(24); doc.setTextColor(255, 255, 255);
    doc.text(String(score), cx - doc.getTextWidth(String(score)) / 2, cy + 8);
    doc.setFontSize(8); doc.setTextColor(180, 180, 200);
    doc.text('/ 100', cx - doc.getTextWidth('/ 100') / 2, cy + 22);
    doc.text('ATS SCORE', cx - doc.getTextWidth('ATS SCORE') / 2, cy + 36);

    y = 168;

    const cog = coreResult.cognitive_analysis || {};
    const sm = cog.skill_matrix;
    const exp = coreResult.estimated_experience || {};
    const km = coreResult.keyword_metrics || {};

    const allSkills = sm
      ? (Array.isArray(sm)
        ? sm.map(s => ({ skill: s.skill_name, proficiency: s.proficiency_score || 0, yoe: s.estimated_yoe || 0 }))
        : Object.entries(sm).map(([k, v]) => ({ skill: k, proficiency: v.proficiency_score || 0, yoe: v.estimated_yoe || 0 })))
        .sort((a, b) => b.proficiency - a.proficiency)
      : [];

    const verifiedSkills = allSkills.filter(s => s.proficiency >= 50).map(s => formatSkillName(s.skill));
    const missingSkills = (coreResult.missing_skills || []).map(formatSkillName);
    const bestRole = (cog.best_fit_roles || [])[0];

    // -- 1. EXECUTIVE SUMMARY --
    drawSectionHeader('Executive Summary', 36, 36, 36);
    checkPage(108);
    doc.setFillColor(248, 246, 252);
    const summaryH = 81;
    doc.roundedRect(margin, y, contentW, summaryH, 6, 6, 'F');
    doc.setDrawColor(220, 210, 235);
    doc.roundedRect(margin, y, contentW, summaryH, 6, 6, 'S');
    y += 14;
    const scoreLabel = score >= 70 ? 'Strong Match' : score >= 45 ? 'Moderate Match' : 'Needs Improvement';
    drawKeyValue('ATS Score', score + ' / 100 — ' + scoreLabel);
    drawKeyValue('Best Fit Role', bestRole ? bestRole.role + '  (' + bestRole.match_percentage + '% match)' : 'N/A');
    drawKeyValue('Top 3 Verified Skills', verifiedSkills.slice(0, 3).join(', ') || 'N/A');
    drawKeyValue('Top 3 Skill Gaps', missingSkills.slice(0, 3).join(', ') || 'None identified');
    y += 10;

    // -- 2. SKILL PROFICIENCY MATRIX --
    if (allSkills.length) {
      const top15 = allSkills.slice(0, 15);
      drawSectionHeader('Skill Proficiency Matrix', 113, 81, 156);
      top15.forEach(s => {
        checkPage(20);
        const pct = Math.max(0, Math.min(100, Math.round(s.proficiency)));
        const barW = 150;
        const filled = Math.round((pct / 100) * barW);
        const barRGB = pct >= 70 ? [52, 211, 153] : pct >= 40 ? [139, 92, 246] : [251, 191, 36];

        doc.setFont('helvetica', 'normal'); doc.setFontSize(9); doc.setTextColor(30, 30, 50);
        const name = formatSkillName(s.skill);
        doc.text(name.length > 24 ? name.slice(0, 22) + '..' : name, margin, y - 2);

        doc.setFillColor(230, 225, 240);
        doc.roundedRect(margin + 155, y - 11, barW, 10, 2, 2, 'F');
        doc.setFillColor(barRGB[0], barRGB[1], barRGB[2]);
        if (filled > 0) doc.roundedRect(margin + 155, y - 11, filled, 10, 2, 2, 'F');

        doc.setFont('helvetica', 'bold'); doc.setFontSize(8); doc.setTextColor(70, 70, 100);
        doc.text(pct + '%', margin + 155 + barW + 8, y - 2);

        y += 18;
      });
      y += 6;
    }

    const deepSM = deepResult?.skill_matrix || {};
    const pdfVerified = (deepSM.verified_competencies || []).map(formatSkillName);
    const pdfUnverified = (deepSM.unverified_skills || []).map(formatSkillName);
    const pdfMissing = (deepSM.missing_skills || []).map(formatSkillName);

    if (pdfVerified.length) {
      drawSectionHeader('Verified Competencies', 16, 160, 100);
      drawSkillGrid(pdfVerified, 16, 150, 90);
    }

    if (pdfMissing.length) {
      drawSectionHeader('Critical Deficits (Missing Skills)', 210, 50, 50);
      checkPage(32);
      doc.setFontSize(9); doc.setFont('helvetica', 'normal'); doc.setTextColor(140, 60, 60);
      doc.text('Required by the JD but completely absent from the resume:', margin, y);
      y += 16;
      drawTags(pdfMissing, 200, 55, 55);
    }

    if (pdfUnverified.length) {
      drawSectionHeader('Unverified Assumptions (Stated Only)', 180, 100, 10);
      doc.setFontSize(9); doc.setFont('helvetica', 'normal'); doc.setTextColor(140, 90, 20);
      doc.text('Listed in resume but without concrete project-level evidence:', margin, y);
      y += 16;
      drawTags(pdfUnverified, 200, 120, 20);
    }

    const rolesList = cog.best_fit_roles || [];
    if (rolesList.length) {
      drawSectionHeader('Role Match Analysis', 20, 184, 166);
      rolesList.forEach((r, i) => {
        checkPage(44);
        const pct = r.match_percentage || 0;
        const rc = pct >= 70 ? [16, 155, 95] : pct >= 45 ? [180, 130, 10] : [190, 50, 50];
        doc.setFont('helvetica', 'bold'); doc.setFontSize(10); doc.setTextColor(rc[0], rc[1], rc[2]);
        doc.text((i + 1) + '.  ' + r.role, margin, y);
        const badge = pct + '% Match';
        const bw = doc.getTextWidth(badge) + 14;
        doc.setFillColor(rc[0], rc[1], rc[2]);
        doc.roundedRect(pageW - margin - bw, y - 12, bw, 16, 3, 3, 'F');
        doc.setFont('helvetica', 'bold'); doc.setFontSize(9); doc.setTextColor(255, 255, 255);
        doc.text(badge, pageW - margin - bw + 7, y - 1);
        y += 16;
        if (r.rationale) drawWrappedText(r.rationale, 14, 8);
        y += 4;
      });
    }

    drawSectionHeader('ML Signal Breakdown', 36, 36, 36);
    drawKeyValue('Semantic Similarity', ((km.semantic_similarity || 0) * 100).toFixed(0) + '%');
    drawKeyValue('TF-IDF Match', ((km.tfidf_score || 0) * 100).toFixed(0) + '%');
    drawKeyValue('Keyword Match', Number(km.keyword_match || 0).toFixed(0) + '%');
    drawKeyValue('Action Verbs Found', (coreResult.action_verbs_found || []).length + ' verbs');
    drawKeyValue('Soft Skills Found', (coreResult.soft_skills_found || []).length + ' attributes');
    y += 8;

    const brutalQs = (deepResult?.brutal_questions || []).slice(0, 3);
    if (brutalQs.length) {
      drawSectionHeader('Forensic Interview Preparation', 200, 50, 80);
      brutalQs.forEach((q, i) => {
        checkPage(60);
        const questionLines = doc.splitTextToSize(String(q.question || ''), contentW - 32);
        const blockH = questionLines.length * 13 + 42;
        doc.setFillColor(255, 245, 248);
        doc.roundedRect(margin, y, contentW, blockH, 4, 4, 'F');
        doc.setDrawColor(220, 130, 150);
        doc.roundedRect(margin, y, contentW, blockH, 4, 4, 'S');
        doc.setFont('helvetica', 'bold'); doc.setFontSize(9); doc.setTextColor(180, 50, 80);
        doc.text('Q' + (i + 1), margin + 10, y + 15);
        doc.setFont('helvetica', 'normal'); doc.setFontSize(9); doc.setTextColor(50, 30, 40);
        questionLines.forEach((line, li) => { doc.text(line, margin + 30, y + 15 + li * 13); });
        if (q.target_vulnerability) {
          const vuln = 'Vulnerability: ' + String(q.target_vulnerability);
          const vulnLines = doc.splitTextToSize(vuln, contentW - 40);
          doc.setFont('helvetica', 'bold'); doc.setFontSize(8); doc.setTextColor(180, 50, 80);
          const vulnY = y + 15 + questionLines.length * 13 + 6;
          vulnLines.forEach((line, li) => { doc.text(line, margin + 30, vulnY + li * 11); });
        }
        y += blockH + 8;
      });
    }

    const dsaBridgesPdf = (deepResult?.dsa_bridges || []).slice(0, 3);
    if (dsaBridgesPdf.length) {
      drawSectionHeader('Algorithmic Engineering Bridges', 100, 60, 210);
      dsaBridgesPdf.forEach((bridge, i) => {
        checkPage(72);
        doc.setFont('helvetica', 'bold'); doc.setFontSize(10); doc.setTextColor(80, 40, 180);
        doc.text('Bridge ' + (i + 1) + ':', margin, y); y += 16;
        if (bridge.problem_statement) {
          drawWrappedText(bridge.problem_statement, 10, 9);
        }
        if (bridge.engineering_context) {
          doc.setFont('helvetica', 'bold'); doc.setFontSize(8); doc.setTextColor(100, 60, 200);
          checkPage(14); doc.text('Engineering Context:', margin + 10, y); y += 12;
          drawWrappedText(bridge.engineering_context, 20, 8);
        }
        if (bridge.optimal_complexity) {
          checkPage(20);
          doc.setFont('helvetica', 'bold'); doc.setFontSize(8); doc.setTextColor(80, 40, 180);
          doc.text('Optimal Complexity:', margin + 10, y);
          const cxLabel = String(bridge.optimal_complexity);
          const cxW = doc.getTextWidth(cxLabel) + 14;
          doc.setFillColor(120, 80, 230);
          doc.roundedRect(margin + 130, y - 11, cxW, 14, 3, 3, 'F');
          doc.setTextColor(255, 255, 255); doc.setFont('helvetica', 'bold'); doc.setFontSize(8);
          doc.text(cxLabel, margin + 137, y - 1);
          y += 20;
        }
        y += 6;
      });
    }

    const totalPages = doc.internal.getNumberOfPages();
    for (let i = 1; i <= totalPages; i++) {
      doc.setPage(i);
      doc.setFillColor(245, 243, 250);
      doc.rect(0, pageH - 28, pageW, 28, 'F');
      doc.setDrawColor(220, 215, 235);
      doc.line(0, pageH - 28, pageW, pageH - 28);
      doc.setFont('helvetica', 'normal'); doc.setFontSize(8); doc.setTextColor(120, 120, 145);
      doc.text('PlaceBuddy  |  Confidential ATS Report', margin, pageH - 10);
      doc.text('Page ' + i + ' of ' + totalPages, pageW - margin - 52, pageH - 10);
    }

    doc.save('PlaceBuddy_Report_' + new Date().toISOString().slice(0, 10) + '.pdf');

    try {
      const pdfDataUri = doc.output('datauristring');
      if (currentAnalysisId) {
        setRecentAnalyses(prev => {
          const updated = prev.map(item => {
            if (item.id === currentAnalysisId) {
              return { ...item, pdfDataUri };
            }
            return item;
          });
          if (recentStorageKey) {
            try {
              localStorage.setItem(recentStorageKey, JSON.stringify(updated));
            } catch {}
          }
          return updated;
        });
      }
    } catch (err) {
      console.error("Failed to store generated PDF to recent analyses", err);
    }
  };

  // ── Navbar ───────────────────────────────────────────────────────────────
  const renderNavbar = () => (
    <nav className="flex items-center justify-between px-6 sm:px-10 py-4 bg-white/75 backdrop-blur-md border-b border-[#242424]/6 sticky top-0 z-50">
      <div className="flex items-center gap-3">
        {onBack && (
          <button
            type="button"
            onClick={onBack}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-xl bg-white border border-slate-200/80 text-slate-700 hover:bg-slate-50 hover:text-slate-900 text-sm font-medium shadow-xs transition"
          >
            <ArrowLeft className="w-4 h-4" />
            <span>Back to Dashboard</span>
          </button>
        )}
        <div className="w-9 h-9 rounded-xl bg-charcoal flex items-center justify-center shadow-soft-sm text-white font-black text-base">
          P
        </div>
        <div className="flex items-center gap-2">
          <span className="text-xl font-extrabold text-charcoal tracking-tight">
            PlaceBuddy
          </span>
          <span className="hidden sm:inline-block text-[10px] font-bold bg-[#E9E1F2] text-charcoal px-2.5 py-0.5 rounded-full border border-[#242424]/8 uppercase tracking-wider">
            Cognitive ATS
          </span>
        </div>
      </div>
      <div className="flex items-center gap-6 sm:gap-8 text-xs font-bold text-charcoal-muted">
        <button
          onClick={() => handleNavClick('dashboard-section')}
          className="text-charcoal border-b-2 border-charcoal pb-1 transition-all"
        >
          Dashboard
        </button>
        <button
          onClick={() => handleNavClick('recent-analyses-section')}
          className="hover:text-charcoal transition-colors pb-1 border-b-2 border-transparent"
        >
          Recent Analyses
        </button>
        <div className="w-8 h-8 rounded-full bg-white border border-[#242424]/10 shadow-soft-sm flex items-center justify-center text-charcoal">
          <UserCircle className="w-5 h-5 text-charcoal" />
        </div>
      </div>
    </nav>
  );

  // ── Input Zone ───────────────────────────────────────────────────────────
  const renderInputZone = () => {
    const hasResume = Boolean(resumeFile || resumeText);
    const displayResumeName = resumeFile?.name || resumeFileName || 'Resume in vault';

    return (
    <div id="dashboard-section" className="scroll-mt-24 max-w-6xl mx-auto mt-10 grid grid-cols-1 lg:grid-cols-2 gap-8 px-6 sm:px-8 relative z-20 animate-fade-up">
      {/* Resume Vault Card */}
      <div className="flex flex-col gap-3">
        <h2 className="text-lg font-extrabold text-charcoal flex items-center gap-2">
          <FileText className="w-5 h-5 text-charcoal" /> Verified Resume
        </h2>

        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          onChange={handleFileSelect}
          className="hidden"
        />

        {hasResume ? (
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`relative flex flex-col items-center justify-center gap-3 min-h-[210px] rounded-3xl bg-white border p-6 shadow-soft transition-all ${
              isDragging ? 'border-charcoal bg-[#FAF8FD]' : 'border-[#242424]/8'
            }`}
          >
            <div className="w-13 h-13 rounded-2xl bg-[#DEECEC] border border-[#C3DFDF] flex items-center justify-center text-teal-deep shadow-soft-sm">
              <ShieldCheck className="w-7 h-7" />
            </div>
            <div className="text-center px-4">
              <p className="text-charcoal font-bold text-base truncate max-w-xs">{displayResumeName}</p>
              <p className="text-xs text-charcoal-muted font-mono mt-1">
                {isUploadingResume
                  ? 'Extracting PDF text...'
                  : resumeFile
                  ? `${(resumeFile.size / 1024).toFixed(1)} KB · Secured in vault`
                  : 'Cached in session · Ready for analysis'}
              </p>
            </div>
            <button
              type="button"
              disabled={isUploadingResume}
              onClick={() => fileInputRef.current?.click()}
              className="mt-1 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-xl bg-[#FAF8FD] hover:bg-[#F3EEF8] border border-[#242424]/12 text-xs font-bold text-charcoal transition-colors disabled:opacity-60"
            >
              <UploadCloud className="w-3.5 h-3.5" />
              <span>{isUploadingResume ? 'Uploading...' : 'Replace PDF'}</span>
            </button>
            {resumeUploadError && (
              <p className="text-[11px] font-bold text-red-600 text-center">{resumeUploadError}</p>
            )}
            <span className="absolute top-4 right-4 text-[10px] font-bold text-teal-deep uppercase tracking-widest bg-[#DEECEC] border border-[#C3DFDF] px-2.5 py-0.5 rounded-full">
              ✓ Active
            </span>
          </div>
        ) : (
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            onClick={() => !isUploadingResume && fileInputRef.current?.click()}
            className={`relative flex flex-col items-center justify-center gap-3 min-h-[210px] rounded-3xl border-2 border-dashed p-6 cursor-pointer transition-all text-center ${
              isDragging
                ? 'border-charcoal bg-[#F8E9C8]/40'
                : 'border-[#242424]/18 bg-white hover:border-[#242424]/35 hover:bg-[#FAF8FD]'
            }`}
          >
            <div className="w-12 h-12 rounded-2xl bg-[#FAF8FD] border border-[#242424]/10 shadow-soft-sm flex items-center justify-center text-charcoal">
              <UploadCloud className="w-6 h-6" />
            </div>
            <div className="px-4">
              <p className="text-sm font-bold text-charcoal">
                {isUploadingResume ? 'Extracting resume PDF...' : 'Upload your Resume PDF'}
              </p>
              <p className="text-xs text-charcoal-muted mt-1">
                Drag & drop here or click to browse (PDF only, max 15 MB)
              </p>
            </div>
            {resumeUploadError && (
              <p className="text-xs font-bold text-red-600 mt-1">{resumeUploadError}</p>
            )}
          </div>
        )}
      </div>

      {/* Target Requirements Card */}
      <div className="flex flex-col gap-3">
        <h2 className="text-lg font-extrabold text-charcoal flex items-center gap-2">
          <CheckCircle2 className="w-5 h-5 text-emerald-600" /> Target Requirements
        </h2>

        <div className="bg-white rounded-3xl p-6 border border-[#242424]/8 shadow-soft flex flex-col gap-4">
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-bold text-charcoal uppercase tracking-wider">Job Description (Optional)</label>
            <textarea
              value={jdText}
              onChange={(e) => {
                setJdText(e.target.value);
                resetResults();
              }}
              placeholder="Paste target job description to match keywords and skill requirements..."
              className="min-h-[110px] resize-none rounded-2xl bg-[#FAF8FD] border border-[#242424]/12 text-charcoal p-4 focus:outline-none focus:ring-2 focus:ring-[#242424]/20 focus:border-[#242424] focus:bg-white transition-all text-sm font-medium placeholder:text-charcoal-faint"
            />
          </div>

          {/* JD PDF Upload */}
          <div className="flex flex-col gap-1">
            <input
              type="file"
              accept=".pdf"
              ref={jdFileInputRef}
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  setJdFile(e.target.files[0]);
                  resetResults();
                }
              }}
              className="hidden"
            />
            <button
              type="button"
              onClick={() => jdFileInputRef.current?.click()}
              className={`flex items-center gap-3 px-4 py-2.5 rounded-xl border transition-all text-xs font-bold ${
                jdFile
                  ? 'border-[#C3DFDF] bg-[#DEECEC] text-teal-deep'
                  : 'border-[#242424]/12 bg-[#FAF8FD] text-charcoal-muted hover:text-charcoal hover:bg-[#F3EEF8]'
              }`}
            >
              <UploadCloud className={`w-4 h-4 shrink-0 ${jdFile ? 'text-teal-deep' : 'text-charcoal-muted'}`} />
              <span className="truncate">
                {jdFile ? `Attached: ${jdFile.name}` : 'Or upload JD as PDF'}
              </span>
              {jdFile && (
                <span
                  role="button"
                  aria-label="Remove JD file"
                  onClick={(e) => { e.stopPropagation(); setJdFile(null); resetResults(); }}
                  className="ml-auto text-charcoal-muted hover:text-red-600 transition-colors cursor-pointer px-1"
                >
                  ✕
                </span>
              )}
            </button>
          </div>

          {/* Target Role Dropdown */}
          <div className="flex flex-col gap-1.5 relative" ref={dropdownRef}>
            <label className="text-xs font-bold text-charcoal uppercase tracking-wider">Target Role Profile</label>
            <div
              className="relative cursor-pointer"
              onClick={() => setIsDropdownOpen(true)}
            >
              <input
                type="text"
                value={isDropdownOpen ? searchRole : (selectedRole || searchRole)}
                onChange={(e) => {
                  setSearchRole(e.target.value);
                  setIsDropdownOpen(true);
                  resetResults();
                }}
                placeholder="Search or select target role..."
                className="w-full rounded-2xl bg-[#FAF8FD] border border-[#242424]/12 text-charcoal px-4 py-3 focus:outline-none focus:ring-2 focus:ring-[#242424]/20 focus:border-[#242424] focus:bg-white transition-all pr-10 text-sm font-semibold placeholder:text-charcoal-faint"
              />
              <ChevronDown className={`absolute right-4 top-3.5 w-4 h-4 text-charcoal-muted transition-transform duration-200 ${isDropdownOpen ? 'rotate-180 text-charcoal' : ''}`} />
            </div>

            {isDropdownOpen && (
              <div className="absolute top-full left-0 right-0 mt-2 max-h-56 overflow-y-auto rounded-2xl bg-white border border-[#242424]/10 shadow-soft-xl z-[9999] p-2">
                {filteredRoles.length > 0 ? filteredRoles.map((role, idx) => (
                  <div
                    key={idx}
                    onClick={() => {
                      setSelectedRole(role);
                      setSearchRole('');
                      setIsDropdownOpen(false);
                      resetResults();
                    }}
                    className="px-3.5 py-2.5 hover:bg-[#E9E1F2] hover:text-charcoal text-charcoal text-xs font-bold cursor-pointer rounded-xl transition-colors"
                  >
                    {role}
                  </div>
                )) : (
                  <div className="px-3 py-2 text-charcoal-muted text-xs text-center italic">No roles found</div>
                )}
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
    );
  };

  // ── Action Buttons ───────────────────────────────────────────────────────
  const renderActionButtons = () => (
    <div className="max-w-4xl mx-auto mt-10 px-6 sm:px-8 animate-fade-up">
      {atsError && (
        <div className="mb-4 flex items-start gap-2.5 rounded-2xl border border-[#F9CCA9] bg-[#FDE4D3] px-4 py-3 text-xs font-bold text-peach-dark shadow-soft-sm">
          <AlertCircle className="w-4 h-4 shrink-0 mt-0.5" />
          <span>{atsError}</span>
        </div>
      )}
      <div className="flex flex-col sm:flex-row gap-5 justify-center">
      <button
        onClick={() => handleAnalyze('results_heatmap')}
        className="flex-1 bg-white hover:bg-[#FAF8FD] text-charcoal border-2 border-charcoal font-bold py-4 px-6 rounded-2xl transition-all duration-200 shadow-soft hover:shadow-soft-lg flex items-center justify-center gap-2 group pb-card-hover"
      >
        <Activity className="w-5 h-5 text-charcoal" />
        <span className="text-base tracking-tight">Forensic Skill Matrix</span>
        <ChevronRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
      </button>

      <button
        onClick={() => handleAnalyze('results_detailed')}
        className="flex-1 bg-charcoal hover:bg-charcoal-hover text-white font-bold py-4 px-6 rounded-2xl transition-all duration-200 shadow-button hover:shadow-button-hover flex items-center justify-center gap-2 group pb-btn-primary"
      >
        <BrainCircuit className="w-5 h-5 text-white" />
        <span className="text-base tracking-tight">Cognitive ATS Insights</span>
        <ChevronRight className="w-4 h-4 transition-transform group-hover:translate-x-1" />
      </button>
      </div>
    </div>
  );

  // ── Recent Analyses ──────────────────────────────────────────────────────
  const renderRecentAnalyses = () => (
    <div id="recent-analyses-section" className="scroll-mt-24 max-w-4xl mx-auto mt-14 px-6 sm:px-8 animate-fade-up">
      <div className="flex items-center justify-between mb-4 border-b border-[#242424]/8 pb-3">
        <h3 className="text-base font-extrabold text-charcoal flex items-center gap-2">
          <History className="w-4 h-4 text-charcoal-muted" />
          Recent Analyses
        </h3>
        {recentAnalyses.length > 0 && (
          <button
            onClick={clearRecentEntries}
            className="flex items-center gap-1.5 text-xs text-charcoal-muted hover:text-red-600 transition-colors py-1 px-2.5 rounded-lg hover:bg-white"
          >
            <Trash2 className="w-3.5 h-3.5" />
            Clear All
          </button>
        )}
      </div>

      {recentAnalyses.length === 0 ? (
        <div className="flex flex-col items-center justify-center p-8 rounded-3xl bg-white/70 border border-dashed border-[#242424]/12 text-center text-charcoal-muted shadow-soft-sm">
          <History className="w-7 h-7 mb-2 opacity-30 text-charcoal" />
          <p className="text-xs font-semibold">No recent analyses yet. Analyzed resumes will appear here.</p>
        </div>
      ) : (
        <div className="flex flex-col gap-3">
          {recentAnalyses.map((entry) => {
            const date = new Date(entry.timestamp);
            const isToday = date.toDateString() === new Date().toDateString();
            const timeStr = date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
            const dateStr = date.toLocaleDateString([], { month: 'short', day: 'numeric' });
            const displayTime = isToday ? `Today, ${timeStr}` : `${dateStr}, ${timeStr}`;

            const badgeBg = entry.atsScore >= 70 ? 'bg-[#DEECEC] text-teal-deep border-[#C3DFDF]'
              : entry.atsScore >= 45 ? 'bg-[#F8E9C8] text-cream-deep border-[#EED9AC]'
              : 'bg-[#FDE4D3] text-peach-dark border-[#F9CCA9]';

            return (
              <div
                key={entry.id}
                className="flex items-center justify-between p-4 rounded-2xl bg-white border border-[#242424]/8 shadow-soft-sm hover:shadow-soft transition-all"
              >
                <div className="flex items-center gap-3.5 min-w-0">
                  <div className="w-9 h-9 rounded-xl bg-[#FAF8FD] border border-[#242424]/8 flex items-center justify-center shrink-0 text-charcoal">
                    <FileText className="w-4 h-4" />
                  </div>
                  <div className="min-w-0">
                    <h4 className="text-sm font-bold text-charcoal truncate">{entry.resumeFilename}</h4>
                    <div className="flex flex-wrap items-center gap-x-2 text-xs text-charcoal-muted mt-0.5">
                      <span>{entry.bestFitRole}</span>
                      <span>•</span>
                      <span className="flex items-center gap-1 font-mono text-[11px]"><Clock className="w-3 h-3" /> {displayTime}</span>
                    </div>
                  </div>
                </div>

                <div className="flex items-center gap-3 shrink-0">
                  <div className={`px-3 py-1 rounded-xl border flex items-center gap-1 font-black text-xs ${badgeBg}`}>
                    <span>{entry.atsScore}</span>
                    <span className="text-[10px] uppercase font-bold opacity-75">ATS</span>
                  </div>

                  {entry.pdfDataUri ? (
                    <button
                      onClick={() => downloadPdfDataUri(entry.pdfDataUri, `PlaceBuddy_Report_${entry.resumeFilename.replace(/\.[^/.]+$/, "")}.pdf`)}
                      className="p-2 rounded-xl bg-charcoal hover:bg-black text-white transition-all shadow-soft-sm"
                      title="Download PDF report"
                    >
                      <Download className="w-4 h-4" />
                    </button>
                  ) : null}

                  <button
                    onClick={() => deleteRecentEntry(entry.id)}
                    className="p-2 rounded-xl bg-[#FAF8FD] hover:bg-[#FDE4D3] text-charcoal-muted hover:text-peach-dark transition-all border border-[#242424]/8"
                    title="Delete entry"
                  >
                    <Trash2 className="w-4 h-4" />
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );

  // ── Analyzing View ───────────────────────────────────────────────────────
  const renderAnalyzingView = () => (
    <div className="flex flex-col items-center justify-center mt-14 px-6 animate-fade-up pb-20">
      <div className="relative flex items-center justify-center w-28 h-28 mb-8">
        <div className="absolute inset-0 rounded-full border-2 border-charcoal/20 border-t-charcoal animate-spin" style={{ animationDuration: '2.5s' }} />
        <div className="absolute inset-2 rounded-full border-2 border-[#A36F16]/20 border-r-[#A36F16] animate-spin" style={{ animationDirection: 'reverse', animationDuration: '1.8s' }} />
        <div className="w-14 h-14 bg-white rounded-full shadow-soft flex items-center justify-center border border-[#242424]/8">
          <BrainCircuit className="w-7 h-7 text-charcoal animate-pulse" />
        </div>
      </div>

      <h2 className="text-3xl font-black text-charcoal tracking-tight mb-2">Analyzing Profile</h2>
      <p className="text-charcoal-muted text-sm mb-8 font-medium">Cross-referencing resume against target requirements…</p>

      <div className="w-full max-w-md bg-white border border-[#242424]/8 rounded-3xl p-6 shadow-soft-lg flex flex-col gap-3">
        {stages.map((stage, idx) => {
          const isCompleted = idx < currentStageIndex;
          const isActive = idx === currentStageIndex;

          return (
            <div
              key={idx}
              className={`flex items-center gap-3.5 p-3 rounded-xl transition-all duration-300 ${
                isActive ? 'bg-[#F8E9C8] border border-[#EED9AC]' : 'border border-transparent'
              }`}
            >
              <div className="shrink-0 w-6 h-6 flex items-center justify-center">
                {isCompleted ? (
                  <CheckCircle2 className="w-5 h-5 text-emerald-600" />
                ) : isActive ? (
                  <div className="w-4 h-4 border-2 border-charcoal border-t-transparent rounded-full animate-spin" />
                ) : (
                  <div className="w-2.5 h-2.5 rounded-full bg-[#242424]/20" />
                )}
              </div>
              <span className={`text-xs font-bold ${
                isActive ? 'text-charcoal' : isCompleted ? 'text-charcoal/70' : 'text-charcoal-faint'
              }`}>
                {stage}
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );

  // ── Executive Summary ────────────────────────────────────────────────────
  const renderExecutiveSummary = () => {
    if (!coreResult) return (
      <div className="flex items-center justify-center p-16 text-charcoal-muted italic text-sm">
        No analysis data available.
      </div>
    );
    const score = Math.round(coreResult?.ats_score || 0);
    const cog = coreResult?.cognitive_analysis || {};
    const bestRole = (cog.best_fit_roles || [])[0] || (
      coreResult?.best_fit_role && coreResult.best_fit_role !== 'N/A'
        ? { role: coreResult.best_fit_role, match_percentage: coreResult.best_fit_match_pct ?? 0 }
        : null
    );

    const matched = coreResult?.technical_skills?.matched || coreResult?.matched_skills || [];
    const missing = coreResult?.technical_skills?.missing || coreResult?.missing_skills || [];
    const km = coreResult?.keyword_metrics || {};
    const verbs = coreResult?.action_verbs_found || [];
    const isJdMode = coreResult?.analysis_mode === 'jd';

    const strengths = [];
    matched.slice(0, 2).forEach(skill => {
      strengths.push(`Strong ${formatSkillName(skill)} alignment`);
    });
    if (km.keyword_match >= 50) strengths.push("Good keyword coverage");
    if (km.semantic_similarity >= 0.5) strengths.push("Strong project relevance");
    else if (matched.length > 5) strengths.push("Strong core skillset");
    if (verbs.length >= 8 && strengths.length < 3) strengths.push("Strong action verb usage");
    const displayStrengths = strengths.slice(0, 3);

    let displayImprovements = [];
    if (Array.isArray(coreResult?.areas_to_fortify) && coreResult.areas_to_fortify.length > 0) {
      displayImprovements = coreResult.areas_to_fortify.slice(0, 3);
    } else {
      const improvements = [];
      missing.slice(0, 2).forEach(skill => {
        improvements.push(`Missing ${formatSkillName(skill)}`);
      });
      if (km.keyword_match < 50) improvements.push("Low keyword alignment");
      if (isJdMode && km.semantic_similarity < 0.5) improvements.push("Missing target JD keywords");
      if (verbs.length < 5 && improvements.length < 3) improvements.push("Weak action verb usage");
      displayImprovements = improvements.slice(0, 3);
    }

    return (
      <div className="bg-white border border-[#242424]/8 rounded-[2.5rem] p-8 mb-10 shadow-soft-lg relative">
        <div className="grid grid-cols-1 lg:grid-cols-4 gap-8 items-center">
          {/* ATS Ring */}
          <div className="flex flex-col items-center justify-center lg:border-r lg:border-[#242424]/8 lg:pr-8">
            <span className="text-xs font-bold text-charcoal-muted uppercase tracking-[0.2em] mb-4">ATS Score</span>
            <div className="relative flex items-center justify-center">
              <svg className="w-36 h-36 transform -rotate-90">
                <circle cx="72" cy="72" r="62" stroke="#FAF8FD" strokeWidth="8" fill="transparent" />
                <circle
                  cx="72"
                  cy="72"
                  r="62"
                  stroke={score >= 70 ? '#2E5A44' : score >= 45 ? '#A36F16' : '#942B2B'}
                  strokeWidth="8"
                  fill="transparent"
                  strokeDasharray="389.5"
                  strokeDashoffset={389.5 - (389.5 * score) / 100}
                  strokeLinecap="round"
                  className="transition-all duration-1000 ease-out"
                />
              </svg>
              <div className="absolute flex flex-col items-center">
                <span className="text-4xl font-black text-charcoal tracking-tight">{score}</span>
                <span className="text-xs font-bold text-charcoal-muted">/100</span>
              </div>
            </div>
          </div>

          <div className="lg:col-span-3 grid grid-cols-1 md:grid-cols-3 gap-6">
            {/* Best Fit Role */}
            <div className="flex flex-col gap-1.5 bg-[#FAF8FD] p-5 rounded-2xl border border-[#242424]/6">
              <span className="text-[10px] font-bold text-charcoal-muted uppercase tracking-widest">Best Fit Role</span>
              <span className="text-base font-extrabold text-charcoal leading-snug">
                {bestRole ? bestRole.role : 'N/A'}
              </span>
              {bestRole && (
                <span className="text-xs text-teal-deep font-bold mt-1 bg-[#DEECEC] border border-[#C3DFDF] px-2 py-0.5 rounded-lg w-fit">
                  {bestRole.match_percentage}% Match
                </span>
              )}
            </div>

            {/* Top Strengths */}
            <div className="flex flex-col gap-2 bg-[#EAF4EE] p-5 rounded-2xl border border-[#B2D8C0]">
              <span className="text-[10px] font-bold text-sage-dark uppercase tracking-widest">Top Strengths</span>
              <ul className="flex flex-col gap-1.5 mt-1">
                {displayStrengths.length > 0 ? displayStrengths.map((str, i) => (
                  <li key={i} className="flex items-start gap-1.5 text-sage-dark text-xs font-bold">
                    <span className="text-emerald-700 shrink-0">✓</span>
                    <span className="truncate" title={str}>{str}</span>
                  </li>
                )) : (
                  <li className="text-charcoal-muted text-xs italic">No matched strengths</li>
                )}
              </ul>
            </div>

            {/* Areas to Improve */}
            <div className="flex flex-col gap-2 bg-[#FFF2EB] p-5 rounded-2xl border border-[#F9CCA9]">
              <span className="text-[10px] font-bold text-peach-dark uppercase tracking-widest">Areas to Fortify</span>
              <ul className="flex flex-col gap-1.5 mt-1">
                {displayImprovements.length > 0 ? displayImprovements.map((imp, i) => (
                  <li key={i} className="flex items-start gap-1.5 text-peach-dark text-xs font-bold">
                    <span className="text-peach-dark shrink-0">⚠</span>
                    <span className="truncate" title={imp}>{imp}</span>
                  </li>
                )) : (
                  <li className="text-emerald-700 text-xs font-bold flex items-center gap-1">
                    ✓ Profile aligned!
                  </li>
                )}
              </ul>
            </div>
          </div>
        </div>
      </div>
    );
  };

  // ── Skills Assessment ────────────────────────────────────────────────────
  const renderSkillsAssessment = () => {
    const deepSkillMatrix = deepResult?.skill_matrix || null;
    const hasDeepSkills = Boolean(
      deepSkillMatrix && (
        (deepSkillMatrix.verified_competencies?.length || 0) > 0 ||
        (deepSkillMatrix.unverified_skills?.length || 0) > 0 ||
        (deepSkillMatrix.missing_skills?.length || 0) > 0
      )
    );
    const fallbackMatrix = coreResult?.core_skill_matrix || (
      (coreResult?.verified_competencies || coreResult?.unverified_claims || coreResult?.critical_skill_gaps)
        ? {
            verified_competencies: coreResult.verified_competencies || [],
            unverified_skills: coreResult.unverified_claims || [],
            missing_skills: coreResult.critical_skill_gaps || [],
          }
        : null
    );
    const effectiveMatrix = hasDeepSkills ? deepSkillMatrix : fallbackMatrix;
    const verified = effectiveMatrix?.verified_competencies || [];
    const unverified = effectiveMatrix?.unverified_skills || [];
    const missing = effectiveMatrix?.missing_skills || [];

    let radarData = [];
    if (effectiveMatrix && (verified.length > 0 || unverified.length > 0 || missing.length > 0)) {
      const seen = new Set();
      const addSkills = (arr, score) => arr.forEach(s => {
        const key = s.toLowerCase();
        if (!seen.has(key)) { seen.add(key); radarData.push({ skill: formatSkillName(s), proficiency: score }); }
      });
      addSkills(verified, 100);
      addSkills(unverified, 40);
      addSkills(missing, 0);
      radarData = radarData.slice(0, 15);
    } else if (coreResult?.cognitive_analysis) {
      const { skill_matrix } = coreResult.cognitive_analysis;
      if (Array.isArray(skill_matrix)) {
        radarData = skill_matrix.map(d => ({ skill: formatSkillName(d.skill_name), proficiency: d.proficiency_score || 0 }))
          .sort((a, b) => b.proficiency - a.proficiency).slice(0, 15);
      }
    }

    return (
      <div className="flex flex-col gap-8 mb-12">
        {/* 3-Tier Heatmap */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-6">
          {/* VERIFIED */}
          <div className="bg-white border border-[#242424]/8 rounded-3xl p-6 shadow-soft">
            <h4 className="text-xs font-bold text-charcoal mb-3 flex items-center gap-2 uppercase tracking-wider">
              <CheckCircle2 className="w-4 h-4 text-emerald-600" />
              Verified Competencies <span className="bg-[#DEECEC] text-teal-deep text-[11px] font-extrabold px-2 py-0.5 rounded-full ml-auto">{verified.length}</span>
            </h4>
            <div className="flex flex-wrap gap-2 max-h-56 overflow-y-auto">
              {verified.length > 0 ? verified.map((s, idx) => (
                <div key={idx} className="inline-flex items-center px-3 py-1.5 rounded-xl bg-[#DEECEC]/70 border border-[#C3DFDF] text-teal-deep font-bold text-xs">{formatSkillName(s)}</div>
              )) : <span className="text-xs text-charcoal-muted italic">{isDeepLoading ? 'Analyzing...' : 'None detected'}</span>}
            </div>
          </div>

          {/* UNVERIFIED */}
          <div className="bg-white border border-[#242424]/8 rounded-3xl p-6 shadow-soft">
            <h4 className="text-xs font-bold text-charcoal mb-1 flex items-center gap-2 uppercase tracking-wider">
              <AlertCircle className="w-4 h-4 text-amber-600" />
              Unverified Claims <span className="bg-[#F8E9C8] text-cream-deep text-[11px] font-extrabold px-2 py-0.5 rounded-full ml-auto">{unverified.length}</span>
            </h4>
            <p className="text-[11px] text-charcoal-muted mb-3">Listed without project-level proof.</p>
            <div className="flex flex-wrap gap-2 max-h-56 overflow-y-auto">
              {unverified.length > 0 ? unverified.map((s, idx) => (
                <div key={idx} className="inline-flex items-center px-3 py-1.5 rounded-xl bg-[#F8E9C8]/70 border border-[#EED9AC] text-charcoal font-bold text-xs">{formatSkillName(s)}</div>
              )) : verified.length > 0 ? (
                <div className="text-emerald-700 flex items-center gap-1.5 bg-[#EAF4EE] px-3 py-1.5 rounded-xl font-bold text-xs"><CheckCircle2 className="w-4 h-4" /> All skills verified!</div>
              ) : (
                <div className="text-charcoal-muted flex items-center gap-1.5 bg-[#FAF8FD] border border-[#242424]/8 px-3 py-1.5 rounded-xl font-medium text-xs">No matching role skills extracted</div>
              )}
            </div>
          </div>

          {/* MISSING */}
          <div className="bg-white border border-[#242424]/8 rounded-3xl p-6 shadow-soft">
            <h4 className="text-xs font-bold text-charcoal mb-3 flex items-center gap-2 uppercase tracking-wider">
              <AlertCircle className="w-4 h-4 text-red-500" />
              Critical Skill Gaps <span className="bg-[#FDE4D3] text-peach-dark text-[11px] font-extrabold px-2 py-0.5 rounded-full ml-auto">{missing.length}</span>
            </h4>
            <div className="flex flex-wrap gap-2 max-h-56 overflow-y-auto">
              {missing.length > 0 ? missing.map((s, idx) => (
                <div key={idx} className="inline-flex items-center px-3 py-1.5 rounded-xl bg-[#FDE4D3]/70 border border-[#F9CCA9] text-peach-dark font-bold text-xs">{formatSkillName(s)}</div>
              )) : (
                <div className="text-emerald-700 flex items-center gap-1.5 bg-[#EAF4EE] px-3 py-1.5 rounded-xl font-bold text-xs"><CheckCircle2 className="w-4 h-4" /> No critical gaps!</div>
              )}
            </div>
          </div>
        </div>

        {/* Radar Chart */}
        <div className="bg-white border border-[#242424]/8 rounded-[2rem] p-8 shadow-soft">
          <h3 className="text-lg font-black text-charcoal mb-6 flex items-center gap-2.5">
            <Activity className="w-5 h-5 text-charcoal" />
            Skill Matrix Radar (15-Axis Proficiency Map)
          </h3>

          {radarData.length > 0 ? (
            <div className="w-full h-[400px] min-h-[320px]">
              <ResponsiveContainer width="100%" height="100%">
                <RadarChart cx="50%" cy="50%" outerRadius="68%" data={radarData}>
                  <PolarGrid stroke="rgba(36, 36, 36, 0.1)" />
                  <PolarAngleAxis dataKey="skill" tick={{ fill: '#242424', fontSize: radarData.length > 10 ? 9 : 11, fontWeight: 'bold' }} />
                  <PolarRadiusAxis angle={30} domain={[0, 100]} tick={{ fill: '#66666E', fontSize: 9 }} />
                  <Radar name="Proficiency" dataKey="proficiency" stroke="#242424" strokeWidth={2} fill="#DEECEC" fillOpacity={0.6} />
                </RadarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="flex items-center justify-center h-[350px] text-charcoal-muted italic">{isDeepLoading ? 'Building skill matrix...' : 'Skill Matrix Radar unavailable — click Forensic Skill Matrix to retry'}</div>
          )}
        </div>
      </div>
    );
  };

  // ── Career & Interview Prep ──────────────────────────────────────────────
  const renderCareerAndInterviewPrep = () => {
    if (!coreResult) return (
      <div className="flex items-center justify-center p-16 text-charcoal-muted italic text-sm">
        No analysis data. Upload a resume above to begin.
      </div>
    );
    const cog = coreResult?.cognitive_analysis || {};
    const rolesList = cog.best_fit_roles || [];
    const brutalQuestions = deepResult?.brutal_questions || [];
    const dsaBridges = deepResult?.dsa_bridges || [];

    return (
      <div className="flex flex-col gap-8 mb-12">
        {/* Career Constellation */}
        <div className="bg-white border border-[#242424]/8 rounded-[2rem] p-8 shadow-soft">
          <h3 className="text-lg font-black text-charcoal mb-5 flex items-center gap-2.5">
            <Compass className="w-5 h-5 text-teal-deep" />
            Career Constellation
          </h3>
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-4">
            {rolesList.map((r, i) => (
              <div key={i} className="bg-[#FAF8FD] border border-[#242424]/8 rounded-2xl p-4 hover:border-charcoal transition-all group/role cursor-pointer">
                <div className="flex justify-between items-center">
                  <span className="font-extrabold text-charcoal text-sm flex items-center gap-1.5">
                    {r.role}
                    <ChevronDown className="w-3.5 h-3.5 opacity-50 group-hover/role:rotate-180 transition-transform" />
                  </span>
                  <span className="text-teal-deep font-extrabold text-xs bg-[#DEECEC] border border-[#C3DFDF] px-2.5 py-0.5 rounded-full">{r.match_percentage}%</span>
                </div>
                <div className="max-h-0 overflow-hidden group-hover/role:max-h-[200px] group-hover/role:mt-3 transition-all duration-300">
                  <p className="text-xs text-charcoal-muted leading-relaxed border-t border-[#242424]/8 pt-2">{r.rationale}</p>
                </div>
              </div>
            ))}
          </div>
        </div>

        {/* Forensic Interview Preparation Engine */}
        <div className="bg-white border border-[#242424]/8 rounded-[2rem] p-8 shadow-soft">
          <h3 className="text-xl font-black text-charcoal mb-6 flex items-center gap-2.5">
            <Target className="w-6 h-6 text-charcoal" />
            Forensic Interview Preparation Engine
          </h3>

          <div className="grid grid-cols-1 xl:grid-cols-2 gap-8">
            {/* Column A: Deep Questions */}
            <div className="flex flex-col gap-4">
              <h4 className="text-xs font-bold uppercase tracking-widest text-charcoal flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-peach-dark" />
                Vulnerability Target Questions
              </h4>
              {isDeepLoading ? (
                <div className="text-charcoal-muted italic text-sm">Loading forensic questions...</div>
              ) : brutalQuestions.length > 0 ? brutalQuestions.map((item, index) => (
                <div key={index} className="bg-[#FAF8FD] border border-[#242424]/8 rounded-2xl overflow-hidden hover:border-[#242424]/20 transition-all">
                  <div className="p-4 border-b border-[#242424]/6">
                    <div className="flex items-start gap-2.5 mb-2">
                      <span className="shrink-0 w-5 h-5 rounded-full bg-[#242424] text-white flex items-center justify-center font-bold text-xs">{index + 1}</span>
                      <p className="text-charcoal text-sm leading-relaxed font-bold">{item.question}</p>
                    </div>
                    {item.target_vulnerability && (
                      <div className="ml-7">
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-lg bg-[#FDE4D3] text-peach-dark text-[11px] font-mono font-semibold">
                          <AlertCircle className="w-3 h-3" /> {item.target_vulnerability}
                        </span>
                      </div>
                    )}
                  </div>
                  {item.ideal_response_framework && (
                    <div className="px-4 py-3 bg-white">
                      <button
                        onClick={() => toggleAnswer(index)}
                        className="text-xs font-bold text-charcoal hover:underline flex items-center gap-1"
                      >
                        {revealedAnswers[index] ? '[-] Hide Ideal Response Framework' : '[+] Reveal Ideal Response Framework'}
                      </button>
                      {revealedAnswers[index] && (
                        <div className="mt-2.5 p-3.5 bg-[#FAF8FD] rounded-xl border-l-2 border-charcoal text-charcoal text-xs leading-relaxed font-mono animate-fade-up">
                          <span className="block text-[10px] text-charcoal-muted uppercase tracking-wider mb-1 font-bold">// ELITE RESPONSE BLUEPRINT:</span>
                          <p>{item.ideal_response_framework}</p>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )) : (
                <div className="text-charcoal-muted italic text-xs p-4 bg-[#FAF8FD] rounded-2xl border border-dashed border-[#242424]/10">
                  No forensic questions available. Run analysis to generate.
                </div>
              )}
            </div>

            {/* Column B: DSA Bridges */}
            <div className="flex flex-col gap-4">
              <h4 className="text-xs font-bold uppercase tracking-widest text-charcoal flex items-center gap-2">
                <span className="w-2 h-2 rounded-full bg-teal-deep" />
                Algorithmic Engineering Bridges
              </h4>
              {isDeepLoading ? (
                <div className="text-charcoal-muted italic text-sm">Building DSA bridges...</div>
              ) : dsaBridges.length > 0 ? dsaBridges.map((bridge, i) => (
                <div key={i} className="bg-[#FAF8FD] border border-[#242424]/8 rounded-2xl p-5 hover:border-[#242424]/20 transition-all">
                  <p className="text-charcoal text-sm font-bold leading-relaxed mb-3">{bridge.problem_statement}</p>
                  <div className="bg-white rounded-xl p-3.5 border border-[#242424]/6 mb-3">
                    <span className="block text-[10px] text-charcoal-muted uppercase tracking-widest mb-1 font-bold">Engineering Context</span>
                    <p className="text-xs text-charcoal-muted leading-relaxed">{bridge.engineering_context}</p>
                  </div>
                  {bridge.optimal_complexity && (
                    <div className="flex items-center gap-2">
                      <span className="text-[10px] text-charcoal-muted uppercase tracking-wider font-bold">Target Complexity:</span>
                      <span className="inline-flex items-center px-2 py-0.5 rounded-lg bg-[#E9E1F2] text-charcoal font-mono text-xs font-bold">
                        {bridge.optimal_complexity}
                      </span>
                    </div>
                  )}
                </div>
              )) : (
                <div className="text-charcoal-muted italic text-xs p-4 bg-[#FAF8FD] rounded-2xl border border-dashed border-[#242424]/10">
                  No DSA bridges available. Run analysis to generate.
                </div>
              )}
            </div>
          </div>
        </div>
      </div>
    );
  };

  // ── Advanced Analytics ───────────────────────────────────────────────────
  const renderAdvancedAnalytics = () => {
    if (!coreResult) return null;
    const km = coreResult?.keyword_metrics || {};
    const isRoleMode = coreResult?.analysis_mode === 'role' || analysisMode === 'role';
    const matchedCerts = coreResult?.matched_certifications || [];

    const firstCard = isRoleMode
      ? {
        name: "Matched Certs",
        value: `${matchedCerts.length}`,
        desc: matchedCerts.length > 0 ? matchedCerts.join(' · ') : "No certifications matched",
        bg: "bg-[#E9E1F2]",
      }
      : {
        name: "Semantic Similarity",
        value: `${(km.semantic_similarity * 100 || 0).toFixed(0)}%`,
        desc: "Cosine similarity between profile and JD",
        bg: "bg-[#DEECEC]",
      };

    const signals = [
      firstCard,
      { name: "TF-IDF Match", value: `${(km.tfidf_score * 100 || 0).toFixed(0)}%`, desc: "Keyword frequency alignment", bg: "bg-[#F8E9C8]" },
      { name: "Skill Alignment", value: `${Object.values(coreResult.contextual_skill_weights || {}).reduce((acc, w) => acc + (w > 1 ? 1 : 0), 0)}`, desc: "Skills verified in context", bg: "bg-[#EAF4EE]" },
      { name: "Action Verbs", value: `${coreResult.action_verbs_found?.length || 0}`, desc: "Impact-driven action verbs used", bg: "bg-[#FDE4D3]" },
      { name: "Soft Skills", value: `${coreResult.soft_skills_found?.length || 0}`, desc: "Interpersonal attributes identified", bg: "bg-[#F8E9C8]" },
      { name: "Keyword Match", value: `${(km.keyword_match || 0).toFixed(0)}%`, desc: "Stop-word filtered keyword match", bg: "bg-[#DEECEC]" },
    ];

    return (
      <div className="bg-white border border-[#242424]/8 rounded-[2rem] p-6 shadow-soft mb-12 animate-fade-up">
        <button
          onClick={() => setIsAdvancedOpen(!isAdvancedOpen)}
          className="w-full flex items-center justify-between py-2 px-3 hover:bg-[#FAF8FD] rounded-xl transition-colors text-left"
        >
          <span className="text-base font-extrabold text-charcoal flex items-center gap-2">
            <BrainCircuit className="w-5 h-5 text-charcoal" />
            Advanced Signal Analytics
          </span>
          <ChevronDown className={`w-5 h-5 text-charcoal transition-transform duration-200 ${isAdvancedOpen ? 'rotate-180' : ''}`} />
        </button>

        {isAdvancedOpen && (
          <div className="grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 gap-5 mt-6 animate-fade-up">
            {signals.map((sig, i) => (
              <div key={i} className={`p-6 rounded-2xl border border-[#242424]/8 ${sig.bg} shadow-soft-sm transition-all hover:-translate-y-0.5`}>
                <div className="text-[10px] font-bold text-charcoal-muted uppercase tracking-widest mb-1">{sig.name}</div>
                <div className="text-3xl font-black text-charcoal mb-2">{sig.value}</div>
                <div className="text-xs text-charcoal-muted leading-relaxed font-medium">{sig.desc}</div>
              </div>
            ))}
          </div>
        )}
      </div>
    );
  };

  // ── Results Header ───────────────────────────────────────────────────────
  const renderResultsHeader = () => (
    <div className="flex items-center justify-between mb-8">
      <button
        onClick={() => setAppState('idle')}
        className="flex items-center gap-2 text-xs font-bold text-charcoal hover:text-black bg-white border border-[#242424]/10 px-4 py-2 rounded-full shadow-soft-sm transition-all hover:-translate-x-0.5"
      >
        <ArrowLeft className="w-4 h-4" /> Back to Upload Screen
      </button>
      {coreResult && (
        <button
          onClick={generatePdfReport}
          className="flex items-center gap-2 px-5 py-2.5 rounded-full bg-charcoal hover:bg-black text-white text-xs font-bold transition-all shadow-button hover:shadow-button-hover active:scale-[0.99]"
        >
          <Download className="w-4 h-4" />
          Download Formal Report
        </button>
      )}
    </div>
  );

  const renderResultsHeatmap = () => (
    <div className="max-w-6xl mx-auto mt-8 px-6 sm:px-8 animate-fade-up pb-20">
      {renderResultsHeader()}
      {renderExecutiveSummary()}
      {renderSkillsAssessment()}
    </div>
  );

  const renderResultsDetailed = () => (
    <div className="max-w-6xl mx-auto mt-8 px-6 sm:px-8 animate-fade-up pb-20">
      {renderResultsHeader()}
      {renderExecutiveSummary()}
      {renderCareerAndInterviewPrep()}
      {renderAdvancedAnalytics()}
    </div>
  );

  return (
    <div className="min-h-screen text-charcoal font-sans">
      <div className="relative z-10">
        {renderNavbar()}

        {appState === 'idle' && (
          <div className="pb-24">
            {renderInputZone()}
            {renderActionButtons()}
            {renderRecentAnalyses()}
          </div>
        )}

        {appState === 'analyzing' && renderAnalyzingView()}
        {appState === 'results_heatmap' && renderResultsHeatmap()}
        {appState === 'results_detailed' && renderResultsDetailed()}
      </div>
    </div>
  );
}
