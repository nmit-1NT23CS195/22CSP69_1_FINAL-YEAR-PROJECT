import React, { createContext, useState, useContext, useCallback, useEffect } from 'react';
import { API_BASE_URL } from '../config/api';

/**
 * AppContext — Global Auth & Student Profile State Vault
 * ─────────────────────────────────────────────────────────────────────────────
 * Hydrates signed auth session + profile from PostgreSQL (/api/auth/me) across
 * refreshes while keeping resume text, target role, and CGPA scoped cleanly.
 */

const AppContext = createContext(null);

function readStorage(key, fallback = '') {
  try {
    const val = localStorage.getItem(key);
    return val !== null ? val : fallback;
  } catch {
    return fallback;
  }
}

function writeStorage(key, val) {
  try {
    if (val === null || val === undefined || val === '') {
      localStorage.removeItem(key);
    } else {
      localStorage.setItem(key, String(val));
    }
  } catch {}
}

export const AppProvider = ({ children }) => {
  const [token, setToken] = useState(() => readStorage('placebuddy_token', ''));
  const [user, setUser] = useState(() => {
    try {
      const raw = readStorage('placebuddy_user', '');
      return raw ? JSON.parse(raw) : null;
    } catch {
      return null;
    }
  });
  const [authLoading, setAuthLoading] = useState(() => Boolean(readStorage('placebuddy_token', '')));
  const [hasProfile, setHasProfile] = useState(false);

  const [resumeFile, setResumeFile] = useState(null);
  const [extractedResumeText, setExtractedResumeText] = useState(() => readStorage('placebuddy_resume_text', ''));
  const [initialTargetRole, setInitialTargetRole] = useState(() => readStorage('placebuddy_target_role', ''));
  const [cgpa, setCgpaState] = useState(() => {
    const saved = readStorage('placebuddy_cgpa', '');
    if (saved !== '') {
      const parsed = parseFloat(saved);
      return Number.isFinite(parsed) ? parsed : null;
    }
    return null;
  });
  const [isOnboarded, setIsOnboarded] = useState(() => Boolean(readStorage('placebuddy_target_role', '')));

  const isAuthenticated = Boolean(token && user?.user_id);
  const userId = user?.user_id || 'default_user';

  const setCgpa = useCallback((val) => {
    const num = val === null || val === '' || val === undefined ? null : parseFloat(val);
    const valid = num !== null && Number.isFinite(num) ? Math.min(Math.max(num, 0), 10) : null;
    setCgpaState(valid);
    writeStorage('placebuddy_cgpa', valid !== null ? String(valid) : '');
  }, []);

  const logout = useCallback(() => {
    writeStorage('placebuddy_token', '');
    writeStorage('placebuddy_user', '');
    writeStorage('placebuddy_user_id', '');
    writeStorage('placebuddy_target_role', '');
    writeStorage('placebuddy_resume_text', '');
    writeStorage('placebuddy_cgpa', '');
    writeStorage('placebuddy_q10_score', '');
    setToken('');
    setUser(null);
    setHasProfile(false);
    setResumeFile(null);
    setExtractedResumeText('');
    setInitialTargetRole('');
    setCgpaState(null);
    setIsOnboarded(false);
    setAuthLoading(false);
  }, []);

  const refreshAuthProfile = useCallback(async (activeToken = token) => {
    if (!activeToken) {
      setAuthLoading(false);
      return null;
    }
    try {
      const res = await fetch(`${API_BASE_URL}/api/auth/me`, {
        headers: { Authorization: `Bearer ${activeToken}` },
      });
      if (res.status === 401) {
        logout();
        return null;
      }
      if (!res.ok) {
        setAuthLoading(false);
        return null;
      }
      const data = await res.json();
      if (data?.user) {
        setUser(data.user);
        writeStorage('placebuddy_user', JSON.stringify(data.user));
        writeStorage('placebuddy_user_id', data.user.user_id);
      }
      if (data?.target_role) {
        setInitialTargetRole(data.target_role);
        writeStorage('placebuddy_target_role', data.target_role);
      }
      if (data?.cgpa !== null && data?.cgpa !== undefined) {
        setCgpa(data.cgpa);
      }
      const profReady = Boolean(data?.has_profile || data?.target_role);
      setHasProfile(profReady);
      if (profReady) setIsOnboarded(true);
      return data;
    } catch {
      return null;
    } finally {
      setAuthLoading(false);
    }
  }, [token, logout, setCgpa]);

  useEffect(() => {
    if (token) {
      refreshAuthProfile(token);
    } else {
      setAuthLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const loginSuccess = useCallback(async (newToken, newUser) => {
    writeStorage('placebuddy_token', newToken);
    writeStorage('placebuddy_user', JSON.stringify(newUser));
    writeStorage('placebuddy_user_id', newUser?.user_id || 'default_user');
    setToken(newToken);
    setUser(newUser);
    setAuthLoading(false);
    return refreshAuthProfile(newToken);
  }, [refreshAuthProfile]);

  const completeOnboarding = useCallback((file, text, role, initialCgpa = null) => {
    setResumeFile(file);
    setExtractedResumeText(text || '');
    setInitialTargetRole(role || '');
    writeStorage('placebuddy_resume_text', text || '');
    writeStorage('placebuddy_target_role', role || '');
    if (initialCgpa !== null && initialCgpa !== '' && initialCgpa !== undefined) {
      setCgpa(initialCgpa);
    }
    setHasProfile(true);
    setIsOnboarded(true);
  }, [setCgpa]);

  const resetOnboarding = useCallback(() => {
    setIsOnboarded(false);
  }, []);

  return (
    <AppContext.Provider
      value={{
        token,
        user,
        authLoading,
        isAuthenticated,
        hasProfile,
        userId,
        resumeFile,
        setResumeFile,
        extractedResumeText,
        initialTargetRole,
        cgpa,
        setCgpa,
        isOnboarded,
        loginSuccess,
        logout,
        refreshAuthProfile,
        completeOnboarding,
        resetOnboarding,
      }}
    >
      {children}
    </AppContext.Provider>
  );
};

export const useApp = () => {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside <AppProvider>');
  return ctx;
};
