import React, { createContext, useState, useContext, useCallback, useEffect } from 'react';
import { useApp } from './AppContext';

const QuizContext = createContext();

function readScoreForKey(storageKey) {
  try {
    const stored = localStorage.getItem(storageKey);
    return stored ? parseFloat(stored) || 0 : 0;
  } catch {
    return 0;
  }
}

export const QuizProvider = ({ children }) => {
  const { user } = useApp();
  const userKey = user?.user_id || 'default_user';
  const storageKey = `placebuddy_q10_score_${userKey}`;

  // Q10 metric: raw score from the 10-MCQ assessment (0–100), scoped by user
  const [q10Score, setQ10ScoreRaw] = useState(() => readScoreForKey(storageKey));

  useEffect(() => {
    setQ10ScoreRaw(readScoreForKey(storageKey));
  }, [storageKey]);

  // Persist Q10 score to localStorage on every update
  const setQ10Score = useCallback((score) => {
    const clamped = Math.max(0, Math.min(100, score));
    setQ10ScoreRaw(clamped);
    try {
      localStorage.setItem(storageKey, String(clamped));
    } catch (_) {}
  }, [storageKey]);

  const prsScore = q10Score;

  const prsGrade =
    prsScore >= 90 ? 'Elite'
    : prsScore >= 70 ? 'Proficient'
    : prsScore >= 50 ? 'Developing'
    : prsScore > 0 ? 'Needs Work'
    : 'Not Assessed';

  const resetQ10 = useCallback(() => {
    setQ10ScoreRaw(0);
    try {
      localStorage.removeItem(storageKey);
      localStorage.removeItem('placebuddy_q10_score');
    } catch (_) {}
  }, [storageKey]);

  return (
    <QuizContext.Provider value={{ q10Score, setQ10Score, prsScore, prsGrade, resetQ10 }}>
      {children}
    </QuizContext.Provider>
  );
};

export const useQuiz = () => {
  const ctx = useContext(QuizContext);
  if (!ctx) throw new Error('useQuiz must be used inside <QuizProvider>');
  return ctx;
};
